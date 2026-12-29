/* Offline analysis of the Pi's saved recording format. No network or FC commands. */
'use strict';
const PRESSURE = /^SCALED_PRESSURE[23]?$/;
const num = Number.isFinite;
const ns = Number.isSafeInteger;
const median = a => quantile(a,.5);
function quantile(values,p) {
  if (!values.length) return null;
  const sorted=[...values].sort((a,b)=>a-b), i=(sorted.length-1)*p, j=Math.floor(i);
  return sorted[j]+(sorted[Math.min(j+1,sorted.length-1)]-sorted[j])*(i-j);
}
function jsonl(text) {
  const rows=[], errors=[];
  text.replace(/^\uFEFF/,'').split(/\r?\n/).forEach((line,i)=>{
    if (!line.trim()) return;
    try {
      const row=JSON.parse(line);
      if (!row || typeof row!=='object' || Array.isArray(row)) throw Error('Expected an object');
      rows.push(row);
    } catch(e) { errors.push(`Line ${i+1}: ${e.message}`); }
  });
  return {rows,errors};
}
function references(text) {
  const rows=[];
  for (const [i,line] of text.trim().split(/\r?\n/).entries()) {
    if (!line.trim() || line.trim().startsWith('#') || /^start_s\s*,/i.test(line.trim())) continue;
    const cells=line.split(',');
    const [start,end,height]=cells.slice(0,3).map(x=>x.trim()===''?NaN:Number(x));
    if (!num(start)||!num(end)||!num(height)||start<0||end<=start) throw Error(`Measured steps line ${i+1}: expected start_s,end_s,delta_height_m`);
    rows.push({start,end,height});
  }
  return rows;
}
function rangeValue(f) {
  const d=f.current_distance,l=f.min_distance,h=f.max_distance,q=f.signal_quality;
  return [d,l,h].every(num)&&h>l&&d>0&&d>=l&&d<=h&&d!==65535&&
    (q==null||q===0||(Number.isInteger(q)&&q>=2&&q<=100)) ? d/100 : null;
}
function analyze(bundle, options={}) {
  const {session={}, summary={}, diagnostics={}, telemetry=[], frames=[]}=bundle;
  if (!ns(session.host_start_monotonic_ns)||session.host_start_monotonic_ns<0) throw Error('session.json has no usable host start timestamp');
  const origin=session.host_start_monotonic_ns, time=t=>(t-origin)/1e9;
  const raw=Object.create(null), streams=Object.create(null), warnings=[...(bundle.warnings||[])];
  let invalidTelemetry=0, badRanges=0, timeBacksteps=0;
  const lastBoot=Object.create(null);
  const add=(group,key,t,y)=>{ (group[key]??=[]).push({t,y}); };
  for (const row of telemetry) {
    const name=row.message,f=row.fields,t=row.received_monotonic_ns;
    if (typeof name!=='string'||!/^[A-Z][A-Z0-9_]*$/.test(name)||!f||typeof f!=='object'||!ns(t)||t<origin) {invalidTelemetry++;continue;}
    const count=(streams[name]??={count:0,first_s:time(t),last_s:time(t)});
    count.count++; count.last_s=Math.max(count.last_s,time(t)); count.first_s=Math.min(count.first_s,time(t));
    const rangeId=Number.isInteger(f.id)?f.id:'unknown';
    const key=name==='DISTANCE_SENSOR'?`${name}:${rangeId}`:name;
    if (num(f.time_boot_ms)) {
      if (num(lastBoot[key])&&f.time_boot_ms<lastBoot[key]-1000) timeBacksteps++;
      lastBoot[key]=f.time_boot_ms;
    }
    if (PRESSURE.test(name)&&num(f.press_abs)&&f.press_abs>0) add(raw,name,time(t),f.press_abs);
    if (name==='LOCAL_POSITION_NED'&&num(f.z)) add(raw,'FC local height up',time(t),-f.z);
    if (name==='GLOBAL_POSITION_INT'&&num(f.relative_alt)) add(raw,'FC relative altitude',time(t),f.relative_alt/1000);
    if (name==='DISTANCE_SENSOR') {
      const value=rangeValue(f);
      if (value===null) badRanges++;
      else add(raw,`Range ${rangeId} (${f.orientation===25?'downward':'other'} slant)`,time(t),value);
    }
  }
  for (const x of Object.values(streams)) x.observed_hz=x.last_s>x.first_s?(x.count-1)/(x.last_s-x.first_s):null;
  for (const data of Object.values(raw)) data.sort((a,b)=>a.t-b.t);
  const pressures={}, heights={}, baselineUsed={}, steps=[];
  const baseline=options.baseline||null;
  const reset=(summary.reboot_events||0)>0||timeBacksteps>0;
  for (const [name,data] of Object.entries(raw)) {
    if (!PRESSURE.test(name)) {heights[name]=data; continue;}
    pressures[name]=data;
    const baselineData=baseline?data.filter(p=>p.t>=baseline.start&&p.t<=baseline.end):[];
    const p0=baseline?(baselineData.length>=5?median(baselineData.map(p=>p.y)):null):diagnostics.pressure_reference_hpa?.[name];
    if (!reset&&num(p0)&&p0>0) {
      baselineUsed[name]=p0;
      heights[`${name} relative height`]=data.map(p=>({t:p.t,y:44330*(1-(p.y/p0)**.190295)}));
    }
  }
  const frameStats={rows:frames.length,missing_images:0,invalid_host_time:0,missing_sensor_timestamp:0,
    sensor_timestamp_backsteps:0,host_timestamp_backsteps:0,sensor_gaps_over_1_5_period:0,
    fresh_attitude:0,fresh_local_position:0,future_attached_samples:0,attached_age_ms_p95:null};
  let lastSensor=null,lastHost=null;
  const ages=[], intervals=[];
  const maxAge=num(session.arguments?.max_age_ms)?session.arguments.max_age_ms:300;
  const requestedFps=session.arguments?.fps;
  for (const f of frames) {
    if (bundle.imageExists&&!bundle.imageExists(f.image)) frameStats.missing_images++;
    const host=f.host_received_monotonic_ns;
    if (!ns(host)||host<origin) frameStats.invalid_host_time++;
    else {
      if (lastHost!==null&&host<=lastHost) frameStats.host_timestamp_backsteps++;
      lastHost=host;
    }
    const stamp=f.sensor_timestamp_ns;
    if (!ns(stamp)||stamp<=0) frameStats.missing_sensor_timestamp++;
    else {
      if (lastSensor!==null) {
        const d=(stamp-lastSensor)/1e6;
        if (d<=0) frameStats.sensor_timestamp_backsteps++;
        else intervals.push(d);
        if (num(requestedFps)&&requestedFps>0&&d>1500/requestedFps) frameStats.sensor_gaps_over_1_5_period++;
      }
      lastSensor=stamp;
    }
    const messages=f.telemetry||{};
    for (const m of Object.values(messages)) if (ns(m?.received_monotonic_ns)&&ns(host)&&m.received_monotonic_ns>host) frameStats.future_attached_samples++;
    const ageOf=m=>ns(host)&&ns(m?.received_monotonic_ns)?(host-m.received_monotonic_ns)/1e6:NaN;
    const fresh=m=>m?.stale===false&&ageOf(m)>=0&&ageOf(m)<=maxAge;
    const e=messages.ATTITUDE,q=messages.ATTITUDE_QUATERNION,p=messages.LOCAL_POSITION_NED;
    if (fresh(e)&&['roll','pitch','yaw'].every(k=>num(e.fields?.[k]))) {frameStats.fresh_attitude++;ages.push(ageOf(e));}
    else if (fresh(q)&&['q1','q2','q3','q4'].every(k=>num(q.fields?.[k]))&&Math.hypot(q.fields.q1,q.fields.q2,q.fields.q3,q.fields.q4)>1e-6) {
      frameStats.fresh_attitude++;ages.push(ageOf(q));
    }
    if (fresh(p)&&['x','y','z'].every(k=>num(p.fields?.[k]))) frameStats.fresh_local_position++;
  }
  frameStats.attached_age_ms_p95=quantile(ages,.95);
  frameStats.sensor_interval_ms_median=median(intervals);
  frameStats.sensor_interval_ms_p95=quantile(intervals,.95);
  if (invalidTelemetry) warnings.push(`${invalidTelemetry} telemetry rows had invalid names, fields or host timestamps.`);
  if (Object.keys(pressures).length&&!Object.keys(baselineUsed).length) warnings.push('Pressure is present, but no pressure-height estimate is available. Choose an uninterrupted stationary baseline with at least five samples per stream.');
  if (!raw['FC local height up']&&!raw['FC relative altitude']) warnings.push('No FC altitude field was recorded. Pressure alone does not establish FC altitude or ground clearance.');
  if (reset) warnings.push('Possible FC time reset: pressure-height conversion and reference comparisons disabled for this session.');
  if (frameStats.future_attached_samples) warnings.push('Some attached telemetry was received after its frame; these are not valid preceding samples.');
  if (frameStats.missing_images) warnings.push('Some image files referenced by frames.jsonl are missing.');
  if (summary.completed===false) warnings.push(`Recorder did not complete: ${summary.error||'see recorder summary'}`);
  if (!frames.length) warnings.push('No camera frames in this session (normal for an FC-only run).');
  if (!telemetry.length) warnings.push('No FC messages in this session (normal for a camera-only run).');
  if (baseline&&!reset) {
    for (const ref of options.steps||[]) {
      for (const [name,data] of Object.entries(heights)) {
        if (name.startsWith('Range ')&&!name.endsWith('(downward slant)')) continue;
        const before=data.filter(p=>p.t>=baseline.start&&p.t<=baseline.end).map(p=>p.y);
        const during=data.filter(p=>p.t>=ref.start&&p.t<=ref.end).map(p=>p.y);
        const estimate=before.length>=5&&during.length>=5?median(during)-median(before):null;
        steps.push({stream:name,start_s:ref.start,end_s:ref.end,measured_delta_m:ref.height,
          estimated_delta_m:estimate,error_m:estimate===null?null:estimate-ref.height,
          baseline_samples:before.length,step_samples:during.length});
      }
    }
  }
  return {summary:{schema:1,source:bundle.name||'Selected session',warnings,
    recorded_messages:telemetry.length,invalid_telemetry_rows:invalidTelemetry,invalid_range_readings:badRanges,
    possible_time_reset:reset,streams,frames:frameStats,pressure_baselines_hpa:baselineUsed,
    chosen_baseline_s:baseline,bench_step_comparisons:steps,gnss_denied_verified:false,
    measured_agl_verified:false,exposure_alignment_verified:false,
    interpretation:'Host receipt timing; pressure-relative and FC heights have different origins. Step comparisons are for level measured bench motions.'},pressures,heights};
}
if (typeof module!=='undefined') module.exports={analyze,jsonl,references,rangeValue};
