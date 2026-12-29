import {selectReference,chooseAndAdvance,markNone,markUnsure,progress,statusOf,controlsFrom,addGroundHint,groundHintsFrom,addPass} from './label_logic.mjs';
const $=id=>document.getElementById(id),canvas=$('canvas'),ctx=canvas.getContext('2d');
let data,revision,session,idx=0,currentImage=null,currentURL='',frameReady=false;
let dirty=false,saving=false,conflict=false,generation=0,timer,compared,recoveredDraft;
let loadedReferences=new Set(),loadRecorded=false;
let passStart=null,passEnd=null;
const clone=v=>JSON.parse(JSON.stringify(v));
const draftKey=()=>`grid-labels:${data.frames_manifest_sha256}`;
function message(text,error=false){$('saveStatus').textContent=text;$('saveStatus').classList.toggle('error',error);}
function notice(text){$('notice').textContent=text;$('notice').hidden=!text;}
function row(){return data?.rows[idx];}
function limits(){return $('segmentOnly').checked?[364,451]:[0,data.rows.length-1];}
function bounded(value){const [lo,hi]=limits();return Math.max(lo,Math.min(hi,value));}
function cache(){try{localStorage.setItem(draftKey(),JSON.stringify({data,revision,dirty,updated:Date.now()}));}catch(e){notice('Browser backup is unavailable. Keep the local server running and use Download backup.');}}
function changed(){generation++;dirty=true;data._ui={...(data._ui||{}),cursor_index:idx};cache();message('Saving…');clearTimeout(timer);timer=setTimeout(save,500);updateSummary();}
function recordLoaded(){
  if(loadRecorded||!frameReady||loadedReferences.size!==session.references.length)return;
  loadRecorded=true;
  data._ui={...(data._ui||{}),assets_loaded:{at_utc:new Date().toISOString(),sample_id:row().sample_id,reference_count:loadedReferences.size,frame_count:data.rows.length}};
  changed(); // Save startup/cursor metadata without marking any frame reviewed.
}
async function save(){
  if(!data||!dirty||saving||conflict)return;
  const sent=generation;saving=true;
  try{
    const response=await fetch('/api/grid-labeler/labels',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({data:clone(data),revision})});
    const result=await response.json();if(!response.ok){if(response.status===409)conflict=true;throw Error(result.error||'Save failed');}
    revision=result.revision;if(sent===generation)dirty=false;cache();
    message(dirty?'Saving latest changes…':`Saved on this computer · ${new Date(result.saved_utc).toLocaleTimeString()}`);
  }catch(e){message('Not saved to disk — '+e.message,true);notice('Your browser draft is retained. Use Download backup if you need to close this page.');}
  finally{saving=false;if(dirty&&!conflict&&sent!==generation)timer=setTimeout(save,200);}
}
function draw(){
  ctx.clearRect(0,0,canvas.width,canvas.height);if(!currentImage)return;ctx.drawImage(currentImage,0,0);
  if($('markerMode').checked)for(const g of row().gcps||[]){ctx.strokeStyle=g.role==='check'?'#ffd148':'#00e68a';ctx.lineWidth=3;ctx.beginPath();ctx.arc(g.u,g.v,10,0,Math.PI*2);ctx.stroke();ctx.fillStyle=ctx.strokeStyle;ctx.font='22px Arial';ctx.fillText(g.point_id,g.u+13,g.v-9);}
  for(const g of row().ground_hints||[]){ctx.strokeStyle='#087bda';ctx.lineWidth=4;ctx.beginPath();ctx.arc(g.u,g.v,14,0,Math.PI*2);ctx.stroke();ctx.font='22px Arial';const label=`approx (${g.x_m},${g.y_m}) m`;
    const x=Math.min(g.u+18,canvas.width-280),y=Math.max(30,g.v-10);ctx.fillStyle='#153048';ctx.fillRect(x-4,y-25,276,33);ctx.fillStyle='#8bd8ff';ctx.fillText(label,x,y);}
}
function updateSummary(){
  if(!data)return;const [lo,hi]=limits(),p=progress({rows:data.rows.slice(lo,hi+1)});$('progress').textContent=`${p.reviewed} reviewed · ${p.unsure} unsure · ${p.total} frames`;
  $('frameStatus').textContent=statusOf(row());$('none').classList.toggle('selected',!!row().negative);$('unsure').classList.toggle('selected',row().review_status==='unsure');
  for(const tile of document.querySelectorAll('.tile')){const selected=(row().positive_reference_ids||[]).includes(tile.dataset.id);tile.classList.toggle('chosen',selected);tile.querySelector('.pick').setAttribute('aria-pressed',String(selected));}
  $('markerSummary').textContent=(row().gcps||[]).map(g=>`${g.point_id} ${g.role}`).join(', ');
  $('groundSummary').textContent=(row().ground_hints||[]).map(g=>`(${g.x_m},${g.y_m}) m · estimated uncertainty ${g.uncertainty_m} m`).join(' | ')||'No XY hint saved on this frame.';
  $('passList').textContent=(data.mission_passes||[]).map(p=>`${p.id}: frames ${p.start_index+1}–${p.end_index+1} (${p.purpose})`).join(' | ')||'No pass boundaries saved yet.';
}
function setAnnotationEnabled(enabled){for(const b of document.querySelectorAll('.pick,#none,#unsure'))b.disabled=!enabled||$('groundMode').checked;for(const b of document.querySelectorAll('.compare,#skipGround'))b.disabled=!enabled;}
function taskStatus(){return $('groundMode').checked?'XY mode: set one physical ground feature’s estimated coordinates, then click that feature in the image. Each click saves and advances.':'Reference mode: choose the intended reference location. It can be inferred from scenery even when tape is absent. One click saves and advances.';}
function show(){
  if(!data)return;const r=row(),[lo,hi]=limits();$('index').value=idx+1;$('index').min=lo+1;$('index').max=hi+1;
  $('frameTitle').textContent=`Frame ${idx+1} of ${data.rows.length} · ${r.timestamp_s.toFixed(2)} s`;
  frameReady=false;currentImage=null;setAnnotationEnabled(false);draw();updateSummary();
  const positives=r.positive_reference_ids||[];
  if(positives.length===1)$('point').value=positives[0];
  const expected=r.image,image=new Image();currentURL=session.frame_base_url+encodeURIComponent(expected);
  image.onload=()=>{if(row().image!==expected)return;currentImage=image;canvas.width=image.naturalWidth;canvas.height=image.naturalHeight;frameReady=true;setAnnotationEnabled(true);draw();$('status').textContent=taskStatus();recordLoaded();};
  image.onerror=()=>{$('status').textContent='This frame could not load. Use Next to continue; the server log and inventory identify missing files.';};
  image.src=currentURL;
}
function move(delta){if(!data)return;idx=bounded(idx+delta);changed();show();}
function step(){return Math.max(1,Number($('step').value)||1);}
function pick(id){if(!frameReady)return;if($('multiMode').checked){selectReference(row(),id);changed();updateSummary();}else{idx=bounded(chooseAndAdvance(data,idx,[id],step()));changed();show();}}
function buildReferences(){
  $('references').replaceChildren();const refs=[...session.references].sort((a,b)=>b.xyz_m[1]-a.xyz_m[1]||a.xyz_m[0]-b.xyz_m[0]);
  for(const ref of refs){
    const tile=document.createElement('div');tile.className='tile';tile.dataset.id=ref.id;
    const button=document.createElement('button');button.className='pick';button.setAttribute('aria-label',`Reference (${ref.xyz_m[0]},${ref.xyz_m[1]})`);button.setAttribute('aria-pressed','false');
    const image=document.createElement('img');image.onload=()=>{loadedReferences.add(ref.id);recordLoaded();};image.src=ref.url;image.alt=`Reference (${ref.xyz_m[0]},${ref.xyz_m[1]})`;image.onerror=()=>{if(image.src!==new URL(ref.original_url,location.href).href)image.src=ref.original_url;else notice('A reference photo is unavailable: '+ref.id);};
    const label=document.createElement('span');label.textContent=`(${ref.xyz_m[0]}, ${ref.xyz_m[1]})`;button.append(image,label);button.onclick=()=>pick(ref.id);
    const compare=document.createElement('button');compare.className='compare';compare.textContent='Compare';compare.onclick=()=>{compared=ref;$('compareTitle').textContent=`Compare reference (${ref.xyz_m[0]}, ${ref.xyz_m[1]})`;$('compareQuery').src=currentURL;$('compareReference').src=ref.original_url;$('compareDialog').showModal();};
    tile.append(button,compare);$('references').append(tile);
  }
}
async function boot(){
  if(location.protocol==='file:'){notice('Double-click “Label Drone Flight.cmd” on your Desktop, or “Open Grid Labeler.cmd” in the project folder. It starts this page with all files loaded.');message('Use the launcher to open the automatic labeler.',true);return;}
  try{
    const response=await fetch('/api/grid-labeler/state',{cache:'no-store'});
    if(response.status===404){
      try{const descriptor=await (await fetch('label_server.json',{cache:'no-store'})).json();const target=new URL(descriptor.url);if(target.protocol==='http:'&&target.hostname==='127.0.0.1'&&Number(target.port)>=8766&&Number(target.port)<=8775&&target.pathname==='/label'&&target.origin!==location.origin){location.replace(target.href);return;}}catch(e){/* The launcher provides a fresh local address. */}
      throw Error('This is an older review server. Double-click Label Drone Flight.cmd to open the current labeler.');
    }
    session=await response.json();if(!response.ok)throw Error(session.error||'Could not load the experiment');
    if(session.inventory?.version<3){const descriptor=await(await fetch('label_server.json',{cache:'no-store'})).json();const target=new URL(descriptor.url);if(target.protocol==='http:'&&target.hostname==='127.0.0.1'&&Number(target.port)>=8766&&Number(target.port)<=8775&&target.pathname==='/label'&&target.origin!==location.origin){location.replace(target.href);return;}throw Error('Open Label Drone Flight.cmd to start the updated annotation server.');}
    data=session.data;revision=session.revision;conflict=false;dirty=false;loadedReferences=new Set();loadRecorded=false;
    try{const draft=JSON.parse(localStorage.getItem(draftKey())||'null');if(draft?.dirty){if(draft.revision===revision){data=draft.data;dirty=true;notice('Recovered your unsaved browser draft. Saving it to this computer.');}else{recoveredDraft=draft.data;$('draftControls').hidden=false;notice('A browser draft from an older save was found. It is available as a backup; newer disk labels were kept.');}}}catch(e){/* Disk save remains authoritative. */}
    idx=Math.max(0,Math.min(data.rows.length-1,data._ui?.cursor_index??0));
    if($('segmentOnly').checked&&(idx<364||idx>451))idx=364;
    const requestedFrame=Number(new URLSearchParams(location.search).get('frame'));
    if(Number.isInteger(requestedFrame)&&requestedFrame>=1&&requestedFrame<=data.rows.length)idx=bounded(requestedFrame-1);
    $('point').replaceChildren();for(const p of data.points){const o=document.createElement('option');o.value=p.id;o.textContent=`(${p.xyz_m[0]}, ${p.xyz_m[1]})`;$('point').append(o);}
    buildReferences();show();const inv=session.inventory;
    $('inventory').textContent=`${inv.frame_count-inv.missing_frames.length}/${inv.frame_count} frames and ${inv.reference_count-inv.missing_references.length}/${inv.reference_count} reference photos available`;
    $('savedPath').textContent='Automatic save file: '+session.saved_path;
    message(dirty?'Recovered draft — saving…':session.resumed?'Saved work restored.':'Ready. Your changes will save automatically.');if(dirty)save();
  }catch(e){message('Could not load the experiment.',true);notice(e.message+' Reopen using “Label Drone Flight.cmd” on the Desktop.');}
}
$('previous').onclick=()=>move(-step());$('next').onclick=()=>move(step());
$('go').onclick=()=>{if(data){idx=bounded((Number($('index').value)||1)-1);changed();show();}};
$('segmentOnly').onchange=()=>{if(data){idx=bounded(idx);changed();show();}};
$('none').onclick=()=>{if(frameReady){markNone(row());move(step());}};
$('unsure').onclick=()=>{if(frameReady){markUnsure(row());changed();move(step());}};
$('saveNow').onclick=save;
$('reload').onclick=()=>{if(dirty)cache();boot();};
$('closeCompare').onclick=()=>$('compareDialog').close();$('selectCompared').onclick=()=>{pick(compared.id);$('compareDialog').close();};
$('markerMode').onchange=()=>{if($('markerMode').checked)$('groundMode').checked=false;canvas.classList.toggle('markers',$('markerMode').checked);setAnnotationEnabled(frameReady);$('status').textContent=taskStatus();draw();};
$('groundMode').onchange=()=>{if($('groundMode').checked)$('markerMode').checked=false;canvas.classList.toggle('markers',$('groundMode').checked);setAnnotationEnabled(frameReady);$('status').textContent=taskStatus();draw();};
canvas.onclick=e=>{if(!frameReady)return;const rect=canvas.getBoundingClientRect(),u=Math.max(0,Math.min(canvas.width-1,(e.clientX-rect.left)*canvas.width/rect.width)),v=Math.max(0,Math.min(canvas.height-1,(e.clientY-rect.top)*canvas.height/rect.height));
  if($('groundMode').checked){try{if(['groundX','groundY','groundUncertainty'].some(id=>!$(id).value.trim()))throw Error('Enter X, Y and uncertainty before clicking.');addGroundHint(row(),{u,v,x:Number($('groundX').value),y:Number($('groundY').value),uncertainty:Number($('groundUncertainty').value),note:$('groundNote').value});move(step());}catch(error){notice(error.message);}return;}
  if(!$('markerMode').checked)return;const id=$('point').value;row().gcps=(row().gcps||[]).filter(g=>g.point_id!==id);row().gcps.push({point_id:id,u,v,role:$('role').value});if($('markerAdvance').checked)move(step());else{changed();draw();}};
$('skipGround').onclick=()=>{if(frameReady)move(step());};
$('clearGround').onclick=()=>{if(data){row().ground_hints=[];changed();draw();}};
$('exportGround').onclick=()=>{if(data)download('approximate_ground_points.json',groundHintsFrom(data));};
$('markPassStart').onclick=()=>{if(data){passStart=idx;$('passBoundary').textContent=`Start ${passStart+1}; end ${passEnd===null?'not set':passEnd+1}`;}};
$('markPassEnd').onclick=()=>{if(data){passEnd=idx;$('passBoundary').textContent=`Start ${passStart===null?'not set':passStart+1}; end ${passEnd+1}`;}};
$('savePass').onclick=()=>{if(data)try{const id=$('passName').value.trim();if((data.mission_passes||[]).some(p=>p.id===id))throw Error('That pass name is already saved. Choose a new name to preserve the existing range.');addPass(data,{id,start:passStart,end:passEnd,purpose:$('passPurpose').value,note:$('passNote').value});changed();const match=/^pass_(\d+)$/.exec(id);if(match)$('passName').value='pass_'+String(Number(match[1])+1).padStart(2,'0');passStart=null;passEnd=null;$('passBoundary').textContent='Ready to mark the next pass.';notice('Pass boundaries saved. Each pass stays within its marked range.');}catch(error){notice(error.message);}};
$('exportPasses').onclick=()=>{if(data)download('mission_passes.json',{role:'same_recording_pass_manifest',frames_manifest_sha256:data.frames_manifest_sha256,independent_sessions:false,passes:data.mission_passes||[]});};
$('clearMarkers').onclick=()=>{if(data){row().gcps=[];changed();draw();}};
function download(name,value){const a=document.createElement('a'),url=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:'application/json'}));a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),5000);}
$('download').onclick=()=>{if(data)download('labels.json',data);};$('downloadDraft').onclick=()=>{if(recoveredDraft)download('labels_recovered_draft.json',recoveredDraft);};
$('exportMarkers').onclick=()=>{if(data)download('query_marker_annotations.json',{role:'query_truth',images:data.rows.filter(r=>(r.gcps||[]).length).map(r=>({image:r.image,gcps:r.gcps}))});};
$('exportControls').onclick=()=>{if(data)try{download('sfm_controls.json',controlsFrom(data));}catch(e){notice(e.message);}};
$('import').onchange=async e=>{try{const value=JSON.parse(await e.target.files[0].text());if(value.role!=='retrieval_labels'||value.frames_manifest_sha256!==data.frames_manifest_sha256||value.rows?.length!==data.rows.length)throw Error('These labels do not match this recording.');data=value;idx=bounded(data._ui?.cursor_index??idx);changed();show();notice('Imported labels. Previous disk saves are kept in labels_history.');}catch(e){notice(e.message);}};
window.addEventListener('beforeunload',e=>{if(dirty||saving){e.preventDefault();e.returnValue='';}});
document.addEventListener('keydown',e=>{if(!data||/INPUT|SELECT|TEXTAREA/.test(e.target.tagName)||$('compareDialog').open)return;if(e.key==='ArrowRight'){e.preventDefault();move(step());}if(e.key==='ArrowLeft'){e.preventDefault();move(-step());}});
if(new URLSearchParams(location.search).get('task')==='xy'){$('groundMode').checked=true;canvas.classList.add('markers');}
boot();
