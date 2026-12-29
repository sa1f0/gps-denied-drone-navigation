const test = require('node:test');
const assert = require('node:assert/strict');
const {analyze,jsonl,references,rangeValue} = require('../tools/field/lab_review_engine');
const t0=1e9;
const sample=(message,seconds,fields)=>({message,received_monotonic_ns:t0+seconds*1e9,fields});
const pressure=h=>910*(1-h/44330)**(1/.190295);

test('pressure-only recording needs a baseline and never produces FC altitude',()=>{
  const b={session:{host_start_monotonic_ns:t0},telemetry:[sample('SCALED_PRESSURE',1,{press_abs:910})]};
  const r=analyze(b);
  assert.equal(r.pressures.SCALED_PRESSURE[0].y,910);
  assert.equal(Object.keys(r.heights).length,0);
  assert.ok(r.summary.warnings.some(x=>x.includes('No FC altitude field')));
  assert.equal(r.summary.measured_agl_verified,false);
});

test('measured bench comparisons remove each stream zero and compare matching intervals',()=>{
  const b={session:{host_start_monotonic_ns:t0},telemetry:[]};
  for(let i=0;i<20;i++){
    const h=i<10?0:1;
    b.telemetry.push(sample('SCALED_PRESSURE',i,{press_abs:pressure(h)}));
    b.telemetry.push(sample('LOCAL_POSITION_NED',i,{z:-3-h}));
    b.telemetry.push(sample('GLOBAL_POSITION_INT',i,{relative_alt:1000*(5+h)}));
  }
  const r=analyze(b,{baseline:{start:0,end:9},steps:references('10,19,1')});
  assert.equal(r.summary.bench_step_comparisons.length,3);
  assert.ok(r.summary.bench_step_comparisons.every(x=>Math.abs(x.error_m)<1e-8));
  assert.equal(r.heights['FC local height up'][0].y,3);
});

test('possible reboot blocks pressure conversion across different baselines',()=>{
  const b={session:{host_start_monotonic_ns:t0},diagnostics:{pressure_reference_hpa:{SCALED_PRESSURE:910}},
    telemetry:[sample('SCALED_PRESSURE',1,{press_abs:910,time_boot_ms:10000}),sample('SCALED_PRESSURE',2,{press_abs:909,time_boot_ms:2})]};
  assert.equal(analyze(b).summary.possible_time_reset,true);
  assert.equal(Object.keys(analyze(b).heights).length,0);
});

test('invalid range quality, out-of-range readings and slant units',()=>{
  const f={current_distance:135,min_distance:10,max_distance:200,signal_quality:0};
  assert.equal(rangeValue(f),1.35);
  assert.equal(rangeValue({...f,signal_quality:1}),null);
  assert.equal(rangeValue({...f,current_distance:201}),null);
});

test('future and stale attachments do not count as usable frame pose',()=>{
  const stamp=t0+1e9, f={roll:0,pitch:0,yaw:0};
  const r=analyze({session:{host_start_monotonic_ns:t0,arguments:{fps:20}},frames:[
    {image:'frames/a.jpg',host_received_monotonic_ns:stamp,sensor_timestamp_ns:1e8,
      telemetry:{ATTITUDE:{stale:false,fields:f,received_monotonic_ns:stamp+1}}},
    {image:'frames/b.jpg',host_received_monotonic_ns:stamp+1e8,sensor_timestamp_ns:2e8,
      telemetry:{ATTITUDE:{stale:true,fields:f,received_monotonic_ns:stamp}}},
    {image:'frames/c.jpg',host_received_monotonic_ns:stamp+2e8,sensor_timestamp_ns:25e7,
      telemetry:{ATTITUDE:{stale:false,fields:f,received_monotonic_ns:stamp+17e7}}}
  ],imageExists:n=>!n.endsWith('b.jpg')});
  assert.equal(r.summary.frames.fresh_attitude,1);
  assert.equal(r.summary.frames.future_attached_samples,1);
  assert.equal(r.summary.frames.attached_age_ms_p95,30);
  assert.equal(r.summary.frames.missing_images,1);
  assert.equal(r.summary.frames.sensor_gaps_over_1_5_period,1);
});

test('partial or damaged JSONL preserves valid records and reports errors',()=>{
  const r=jsonl('\uFEFF{"a":1}\r\n{"a":');
  assert.equal(r.rows.length,1);
  assert.equal(r.errors.length,1);
  assert.throws(()=>references('3,2,1'));
});
