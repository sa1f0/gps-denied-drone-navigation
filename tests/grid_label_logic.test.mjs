import test from 'node:test';
import assert from 'node:assert/strict';
import {selectReference,chooseAndAdvance,markNone,markUnsure,progress,controlsFrom,addGroundHint,groundHintsFrom,addPass} from '../experiments/grid_20261105/label_logic.mjs';
const blank=()=>({eligible:false,negative:false,positive_reference_ids:[],gcps:[]});
test('one click replaces an old label and advances exactly one frame by default',()=>{
  const data={rows:[blank(),blank()]};selectReference(data.rows[0],'p00');
  const next=chooseAndAdvance(data,0,['p88']);assert.equal(next,1);
  assert.deepEqual(data.rows[0].positive_reference_ids,['p88']);assert.equal(data.rows[1].eligible,false);
  assert.equal(chooseAndAdvance(data,1,['p04']),1);
});
test('selecting references clears a negative and supports multiple visible patches',()=>{
  const row=blank();markNone(row);selectReference(row,'p44');selectReference(row,'p88');
  assert.equal(row.negative,false);assert.equal(row.eligible,true);
  assert.deepEqual(row.positive_reference_ids,['p44','p88']);
  selectReference(row,'p44');selectReference(row,'p88');assert.equal(row.eligible,false);
});
test('unsure is retained but not scored as a wrong-map negative',()=>{
  const row=blank();selectReference(row,'p00');markUnsure(row);
  assert.equal(row.eligible,false);assert.equal(row.negative,false);assert.equal(row.review_status,'unsure');
  assert.deepEqual(progress({rows:[row,blank()]}),{reviewed:0,unsure:1,total:2});
});
test('No reference clears positive labels and remains a reviewed negative',()=>{
  const row=blank();selectReference(row,'p00');markNone(row);
  assert.deepEqual(row.positive_reference_ids,[]);assert.equal(row.eligible,true);assert.equal(row.negative,true);
});
test('a control cannot silently become both fitting and held-out evidence',()=>{
  const data={points:[{id:'p00'}],rows:[{image:'one.jpg',gcps:[{point_id:'p00',u:1,v:2,role:'fit'}]},
    {image:'two.jpg',gcps:[{point_id:'p00',u:2,v:2,role:'check'}]}]};
  assert.throws(()=>controlsFrom(data),/same fit or check role/);
  data.rows[1].gcps[0].role='fit';assert.equal(controlsFrom(data).points[0].observations.length,2);
});
test('an XY click preserves reference choices and stays approximate in its export',()=>{
  const row=blank();selectReference(row,'p44');
  addGroundHint(row,{u:100,v:200,x:6,y:6,uncertainty:.75});
  assert.deepEqual(row.positive_reference_ids,['p44']);assert.equal(row.ground_hints[0].metric_truth_eligible,false);
  addGroundHint(row,{u:110,v:220,x:6,y:6,uncertainty:1});assert.equal(row.ground_hints.length,1);
  const exported=groundHintsFrom({rows:[row],frames_manifest_sha256:'test'});
  assert.equal(exported.role,'approximate_ground_point_hints');assert.equal(exported.metric_truth_eligible,false);
  assert.equal(exported.images[0].ground_hints[0].u,110);
  assert.throws(()=>addGroundHint(row,{u:0,v:0,x:9,y:6}),/0–8/);
});
test('pass labels cannot overlap or be mistaken for separate recording sessions',()=>{
  const data={rows:Array.from({length:6},(_,i)=>({sample_id:i,timestamp_s:i*.5}))};
  addPass(data,{id:'first',start:0,end:2});
  assert.throws(()=>addPass(data,{id:'second',start:2,end:4}),/overlap/);
  const p=addPass(data,{id:'second',start:3,end:5,purpose:'orientation_check'});
  assert.equal(p.independent_session,false);assert.equal(p.start_time_s,1.5);
  assert.throws(()=>addPass(data,{id:'third',start:null,end:4}),/valid/);
});
