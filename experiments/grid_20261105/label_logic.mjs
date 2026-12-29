export function selectReference(row,id){
  const values=new Set(row.positive_reference_ids||[]);
  if(values.has(id))values.delete(id);else values.add(id);
  row.positive_reference_ids=[...values];row.negative=false;row.eligible=values.size>0;
  row.review_status=row.eligible?'reviewed':'unreviewed';
}
export function chooseAndAdvance(data,index,ids,step=1){
  const row=data.rows[index];
  row.positive_reference_ids=[...new Set(ids)];row.negative=false;row.eligible=ids.length>0;
  row.review_status=row.eligible?'reviewed':'unreviewed';
  return Math.min(data.rows.length-1,index+Math.max(1,step));
}
export function markNone(row){row.positive_reference_ids=[];row.negative=true;row.eligible=true;row.review_status='reviewed';}
export function markUnsure(row){row.positive_reference_ids=[];row.negative=false;row.eligible=false;row.review_status='unsure';}
export function progress(data){return {reviewed:data.rows.filter(r=>r.eligible).length,unsure:data.rows.filter(r=>r.review_status==='unsure').length,total:data.rows.length};}
export function statusOf(row){return row.review_status==='unsure'?'Unsure / skipped':row.eligible?(row.negative?'No reference assigned':'Intended reference selected'):'Unreviewed';}
export function addGroundHint(row,{u,v,x,y,uncertainty=1,note=''}){
  if(![u,v,x,y,uncertainty].every(Number.isFinite)||u<0||v<0||x<0||x>8||y<0||y>8||uncertainty<=0)throw Error('Use XY within 0–8 m and a positive uncertainty estimate.');
  const landmark_id=`xy_${Number(x.toFixed(3))}_${Number(y.toFixed(3))}`;
  const value={landmark_id,u,v,x_m:x,y_m:y,z_m:0,uncertainty_m:uncertainty,
    uncertainty_kind:'subjective_radius_not_calibrated',source:'manual_visual_estimate',
    role:'development_hint',metric_truth_eligible:false,note:String(note)};
  row.ground_hints=(row.ground_hints||[]).filter(g=>g.landmark_id!==landmark_id);
  row.ground_hints.push(value);return value;
}
export function groundHintsFrom(data){
  return {role:'approximate_ground_point_hints',frames_manifest_sha256:data.frames_manifest_sha256,
    coordinate_frame:'Local ground XY meters; origin lower left, X right, Y up; not aircraft coordinates',
    metric_truth_eligible:false,images:data.rows.filter(r=>(r.ground_hints||[]).length)
      .map(r=>({sample_id:r.sample_id,image:r.image,timestamp_s:r.timestamp_s,ground_hints:r.ground_hints}))};
}
export function addPass(data,{id,start,end,purpose='development',note=''}){
  if(!/^[A-Za-z0-9_-]{1,64}$/.test(id))throw Error('Pass name: use letters, digits, underscore or hyphen.');
  if(!Number.isInteger(start)||!Number.isInteger(end)||start<0||end<start||end>=data.rows.length)throw Error('Mark a valid start and end frame.');
  if(!['development','orientation_check'].includes(purpose))throw Error('Unknown pass purpose.');
  const previous=data.mission_passes||[];
  if(previous.some(p=>p.id!==id&&start<=p.end_index&&end>=p.start_index))throw Error('Pass ranges must not overlap.');
  const pass={id,start_index:start,end_index:end,start_sample_id:data.rows[start].sample_id,
    end_sample_id:data.rows[end].sample_id,start_time_s:data.rows[start].timestamp_s,
    end_time_s:data.rows[end].timestamp_s,purpose,source:'human_marked_video_pass',
    independent_session:false,note:String(note)};
  data.mission_passes=previous.filter(p=>p.id!==id).concat(pass).sort((a,b)=>a.start_index-b.start_index);
  return pass;
}
export function controlsFrom(data){
  return {reviewed:false,metric_truth_eligible:false,
    source:'Original human pixel clicks; reference choices take precedence. Physical identities and coordinate accuracy still require review.',points:data.points.map(p=>{
    const found=data.rows.flatMap(r=>(r.gcps||[]).filter(g=>g.point_id===p.id).map(g=>({image:r.image,u:g.u,v:g.v,role:g.role||'fit'})));
    const roles=new Set(found.map(o=>o.role));if(roles.size>1)throw Error('Use the same fit or check role for every observation of '+p.id);
    return {point_id:p.id,role:found[0]?.role||'fit',observations:found.map(({role,...value})=>value)};
  }).filter(p=>p.observations.length)};
}
