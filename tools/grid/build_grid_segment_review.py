"""Build the honest 2D grid/sighting viewer for the selected video interval."""
from pathlib import Path
import sys
import json
import html
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from localnav.grid_validation import read_json,write_json
from PIL import Image,ImageDraw,ImageFont,ImageOps

WORK=ROOT/'output/grid_20261105'
OUT=WORK/'segment_365_452'


def draw_grid(points):
    image=Image.new('RGB',(1250,1330),'#f2f5f7');draw=ImageDraw.Draw(image)
    font_path='C:/Windows/Fonts/segoeui.ttf'
    font=lambda n:ImageFont.truetype(font_path,n)
    draw.text((55,35),'Your measured 8 × 8 m reference grid',font=font(37),fill='#193246')
    draw.text((55,92),'Independent photo patches at ground-marker coordinates; not an orthomosaic.',font=font(22),fill='#486174')
    def xy(x,y):return (200+x*106.25,1120-y*106.25)
    for n in (0,4,8):
        x,y=xy(n,n);draw.line([xy(n,0),xy(n,8)],fill='#bccbd5',width=3);draw.line([xy(0,n),xy(8,n)],fill='#bccbd5',width=3)
    for p in points:
        x,y=xy(*p['xyz_m'][:2]);photo=Image.open(WORK/f"gallery_sat/images/{p['id']}.png").convert('RGB')
        thumb=ImageOps.contain(photo,(236,188));draw.rounded_rectangle((x-128,y-106,x+128,y+148),radius=13,fill='white',outline='#acbdc9',width=2)
        image.paste(thumb,(int(x-thumb.width/2),int(y-98)))
        draw.text((x-91,y+101),f"({p['xyz_m'][0]}, {p['xyz_m'][1]}) m",font=font(26),fill='#193246')
    draw.text((55,1275),'Origin: lower left    •    X →    •    Y ↑    •    No camera trajectory inferred',font=font(24),fill='#486174')
    image.save(OUT/'reference_grid.png')


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    score=read_json(WORK/'label_assessment_20261106/segment_score.json')
    labels=read_json(WORK/'label_assessment_20261106/autosave_labels_snapshot.json')
    points=labels['points'];draw_grid(points)
    marks={r['image']:r['gcps'] for r in read_json(WORK/'label_assessment_20261106/submitted_marker_annotations.json')['images']}
    baseline={r['sample_id']:r for r in map(json.loads,(WORK/'runs/paired_checked/predictions.jsonl').read_text().splitlines())}
    ablation=read_json(WORK/'label_assessment_20261106/same_branch_predictions.json')
    conflicts={r['image'] for r in score['annotation_inconsistencies']['autosave_labels_snapshot.json']}
    frames=[]
    for r in labels['rows'][364:452]:
        frames.append(dict(ui_frame=r['sample_id']+1,image=r['image'],time=r['timestamp_s'],
            markers=[g for g in marks.get(r['image'],[]) if g['point_id'] in r['positive_reference_ids']],positive_ids=r['positive_reference_ids'],
            eligible=r.get('eligible',False),negative=r.get('negative',False),conflict=r['image'] in conflicts,
            paired=baseline[r['sample_id']]['candidates'],same=ablation[str(r['sample_id'])]['candidates'],
            verified=baseline[r['sample_id']].get('verified_reference_match',{}).get('reference_id')))
    write_json(OUT/'viewer_data.json',dict(points=points,frames=frames))
    data=json.dumps(dict(points=points,frames=frames),allow_nan=False).replace('</','<\\/')
    base=score['paired_baseline']['autosave_labels_snapshot.json'];trial=score['drone_gallery_ablation']['autosave_labels_snapshot.json']
    sfm=read_json(WORK/'sfm/high_quality_365_452/result.json');mapping=read_json(WORK/'map2d/high_quality_365_452/result.json')
    page='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Selected flight: clear 2D grid review</title>
<style>:root{font:16px Arial,sans-serif;color:#1b3448;background:#edf2f5}*{box-sizing:border-box}body{margin:0 auto;padding:24px;max-width:1580px}h1{font-size:28px;margin:0 0 10px}h2{font-size:20px;margin:0 0 10px}p{line-height:1.5;margin:8px 0}.muted{color:#526b7c;font-size:14px}.card{background:white;border:1px solid #c9d6df;border-radius:12px;padding:18px;margin:14px 0}.columns{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.15fr);gap:18px}.notice{border-left:5px solid #e1ac40;background:#fff4df;padding:12px 15px}.good{border-left:5px solid #16a683;padding:12px 15px;background:#e6f7f1}.toolbar{display:flex;gap:12px;align-items:center;flex-wrap:wrap}button,select{font:inherit;padding:9px 13px;border:1px solid #9ab1c1;border-radius:6px;background:white;cursor:pointer}button.primary{background:#145e86;color:white}button:disabled{opacity:.4}input[type=range]{width:100%;margin:18px 0}canvas{display:block;width:100%;height:auto;background:#f4f7f9;border-radius:7px}#grid{aspect-ratio:1}#frame{aspect-ratio:16/9}a{color:#145e86}table{border-collapse:collapse;width:100%;font-size:15px}td,th{padding:10px;text-align:left;border-bottom:1px solid #dce5eb}details{margin-top:16px}summary{cursor:pointer;font-weight:bold}.legend{display:flex;gap:18px;font-size:14px;margin:8px 0;flex-wrap:wrap}.blue{color:#007ca8}.orange{color:#b86105}.stat{font-size:20px;font-weight:bold}.links{display:flex;gap:18px;flex-wrap:wrap}.error{color:#a12925}#frameInfo{min-height:96px}#rank{font-family:monospace;font-size:14px}@media(max-width:1000px){.columns{grid-template-columns:1fr}body{padding:12px}h1{font-size:24px}}
</style></head><body>
<h1>Selected flight: a clear 2D grid review</h1><p>Frames <b>365–452</b> only · <b>182.02–225.51 seconds</b> of the original recording · 88 sampled frames</p>
<div class="good"><b>Your labels are saved.</b> No further labeling is needed now. Play or scrub this interval below. The normal labeler now saves and advances after one click.</div>
<div class="notice"><b>This is a reference-grid diagram.</b> Blue highlights a ground marker you clicked; orange outlines the model's top reference. Neither is the aircraft's measured position. We have not established a reliable metric flight path.</div>
<div class="card"><div class="toolbar"><button id="play" class="primary">Play selected segment</button><button id="previous">← Previous</button><button id="next">Next →</button><label>Model <select id="model"><option value="paired">Original paired encoders</option><option value="same">Drone encoder for both views — trial</option></select></label><label><input id="showAI" type="checkbox" checked> Show AI reference</label><label><input id="photos" type="checkbox"> Show reference thumbnails</label><span id="time"></span></div>
<input id="scrub" type="range" min="0" max="87" value="0" aria-label="Selected video frame">
<div class="columns"><div><h2>Measured ground markers</h2><div class="legend"><span class="blue">● Clicked ground marker</span><span class="orange">□ AI top reference</span></div><canvas id="grid" width="900" height="900"></canvas><p class="muted">X right, Y up; (0,0) at lower left. No compass orientation or aircraft altitude assumed. No path is drawn between marker sightings.</p></div><div><h2 id="frameTitle">Actual video frame</h2><canvas id="frame" width="1280" height="720"></canvas><div id="frameInfo"></div><p id="rank"></p><p class="muted">A missing click means no marker annotation is available for that frame. It does not establish that no marker was physically visible.</p></div></div></div>
<div class="card"><h2>What your labels tell us</h2><p class="stat">Top-one reference agreement: __BASE__ → __TRIAL__</p><p>The first value uses the original satellite/drone pairing. The second uses the drone encoder for both the phone-photo gallery and video. Same frozen model weights; no fine-tuning. This comparison is exploratory, and the trial remains unsuitable for reliable navigation.</p>
<table><tr><th>Latest saved labels in this interval</th><th>Count</th></tr><tr><td>Positive reference queries</td><td>38</td></tr><tr><td>No-reference labels</td><td>47</td></tr><tr><td>Unreviewed frames</td><td>3</td></tr><tr><td>Pixel-click observations</td><td>41</td></tr></table><p class="muted">Six click/recognition-label disagreements are flagged at the affected frames. Original exports and the newer autosave are preserved separately. The downloadable score reports both versions.</p></div>
<div class="card"><h2>Mapping tools: practical choice</h2><p><b>Use the 2D diagram now.</b> For the next mapping capture, use OpenDroneMap/WebODM with overlapping images and ground controls. Keep COLMAP as the classical geometry baseline. MASt3R-SLAM and VGGT-Ω are optional GPU research comparisons; ORB-SLAM3 is a future tracking candidate once camera calibration and timing are available.</p><div class="links"><a href="../../../docs/results/grid_mapping_method_review.md" target="_blank">Detailed method review and next capture steps</a><a href="https://docs.opendronemap.org/flying/" target="_blank">OpenDroneMap capture guidance</a><a href="https://colmap.github.io/tutorial.html" target="_blank">COLMAP guidance</a><a href="../label_assessment_20261106/segment_score.json" target="_blank">Exact scores and label audit</a></div>
<details><summary>Why the earlier reconstruction looked confusing</summary><p>COLMAP connects __SFM__ of 88 frames in its largest component, with three separate components. Small reprojection errors do not prove a complete or correctly scaled reconstruction.</p><p>Our separate planar stitch connects all sampled frames but fails unused marker checks: RMSE __RMSE__ m, maximum __MAX__ m. It also reaches the optimizer's iteration limit. Fitted corners alone conceal that error, so the distorted mosaic is excluded from the main display.</p><div class="links"><a href="../sfm/high_quality_365_452/viewer.html" target="_blank">Partial 3D — arbitrary scale</a><a href="../map2d/high_quality_365_452/diagnostic_failed_map.jpg" target="_blank">Failed mosaic — diagnostic only</a><a href="../map2d/high_quality_365_452/result.json" target="_blank">Withheld marker errors</a></div></details></div>
<p class="muted">Local offline review. The map was not used to control a drone. Camera trajectory accuracy, barometer performance and GPS-denied flight are not verified by this viewer.</p>
<script>const DATA=__DATA__;
const $=id=>document.getElementById(id),g=$('grid'),gc=g.getContext('2d'),f=$('frame'),fc=f.getContext('2d');
let index=0,playing=false,timer=null,loadedFrame=null,loadingKey='',loadedImages=0;
const thumbs={};for(const p of DATA.points){let im=new Image();im.onload=()=>{loadedImages++;drawGrid()};im.src=`../gallery_sat/images/${p.id}.png`;thumbs[p.id]=im;}
const xy=(x,y)=>[120+x*82.5,780-y*82.5];
function current(){return DATA.frames[index]}
function predicted(){return current()[$('model').value]}
function drawGrid(){let r=current();gc.fillStyle='#f4f7f9';gc.fillRect(0,0,900,900);gc.strokeStyle='#c4d2dc';gc.lineWidth=2;gc.font='22px Arial';gc.fillStyle='#547082';
for(let n of [0,4,8]){gc.beginPath();gc.moveTo(...xy(n,0));gc.lineTo(...xy(n,8));gc.moveTo(...xy(0,n));gc.lineTo(...xy(8,n));gc.stroke()}
for(let p of DATA.points){let [x,y]=xy(...p.xyz_m),clicked=r.markers.some(m=>m.point_id===p.id),ai=$('showAI').checked&&predicted()[0].id===p.id;
if($('photos').checked){let im=thumbs[p.id];if(im.complete&&im.naturalWidth){let scale=Math.min(130/im.naturalWidth,100/im.naturalHeight);gc.drawImage(im,x-65,y-117,im.naturalWidth*scale,im.naturalHeight*scale)}}
gc.fillStyle=clicked?'#007fa9':'white';gc.strokeStyle=clicked?'#007fa9':'#547082';gc.lineWidth=clicked?5:2;gc.beginPath();gc.arc(x,y,clicked?17:10,0,7);gc.fill();gc.stroke();if(ai){gc.strokeStyle='#d57611';gc.lineWidth=5;gc.strokeRect(x-28,y-28,56,56)}gc.fillStyle='#193246';gc.font='24px Arial';gc.textAlign='center';gc.fillText(`(${p.xyz_m[0]},${p.xyz_m[1]})`,x,y+56)}
gc.textAlign='left';gc.font='22px Arial';gc.fillStyle='#547082';gc.fillText('Y ↑',32,45);gc.fillText('X →',796,859);gc.fillText('Local meters • ground references',232,865);
}
function drawFrame(){fc.fillStyle='#e5edf2';fc.fillRect(0,0,1280,720);if(!loadedFrame)return;fc.drawImage(loadedFrame,0,0,1280,720);fc.lineWidth=4;fc.font='23px Arial';for(const m of current().markers){fc.strokeStyle='#00daff';fc.beginPath();fc.arc(m.u,m.v,18,0,7);fc.stroke();fc.fillStyle='#102a3b';let label=m.point_id;let x=Math.min(1150,m.u+24),y=Math.max(34,m.v-12);fc.fillRect(x-4,y-27,104,34);fc.fillStyle='#62efff';fc.fillText(label,x,y)}}
function show(){let r=current();$('scrub').value=index;$('time').textContent=`Frame ${r.ui_frame} · ${r.time.toFixed(2)} s`;$('frameTitle').textContent=`Actual video · frame ${r.ui_frame}`;
let status=r.eligible?(r.negative?'Recognition label: no reference patch.':`Recognition label: ${r.positive_ids.join(', ')}.`):'Recognition label: unreviewed.';
let marks=r.markers.length?`Clicked marker: ${r.markers.map(m=>m.point_id).join(', ')}.`:'No marker click recorded.';
$('frameInfo').replaceChildren();let p=document.createElement('p');p.textContent=marks+' '+status;$('frameInfo').append(p);if(r.conflict){let warning=document.createElement('p');warning.className='error';warning.textContent='Click and recognition labels disagree here. Original annotations retained.';$('frameInfo').append(warning)}
let v=document.createElement('p');v.className='muted';v.textContent=r.verified?`Original SIFT geometry verified reference ${r.verified}; this is still not a camera position.`:'Original SIFT stage did not verify a reference here.';$('frameInfo').append(v);
$('rank').textContent='Candidate ranking: '+predicted().map(c=>c.id).join(' → ');drawGrid();loadedFrame=null;drawFrame();let im=new Image(),key=r.image;loadingKey=key;im.onload=()=>{if(loadingKey!==key)return;loadedFrame=im;drawFrame();document.documentElement.dataset.frameLoaded=String(current().ui_frame)};im.onerror=()=>{$('frameInfo').append(document.createTextNode(' Frame failed to load. Reopen with the launcher.'))};im.src='../frames/'+encodeURIComponent(r.image);
$('previous').disabled=index===0;$('next').disabled=index===DATA.frames.length-1;
}
function pause(){playing=false;clearTimeout(timer);$('play').textContent='Play selected segment'}
function tick(){if(!playing)return;if(index===DATA.frames.length-1){pause();return}let delay=(DATA.frames[index+1].time-current().time)*1000;timer=setTimeout(()=>{index++;show();tick()},delay)}
$('play').onclick=()=>{if(playing){pause();return}if(index===87)index=0;playing=true;$('play').textContent='Pause';show();tick()};
$('previous').onclick=()=>{pause();index=Math.max(0,index-1);show()};$('next').onclick=()=>{pause();index=Math.min(87,index+1);show()};$('scrub').oninput=()=>{pause();index=Number($('scrub').value);show()};$('model').onchange=show;$('photos').onchange=drawGrid;$('showAI').onchange=drawGrid;
document.addEventListener('keydown',e=>{if(/SELECT|INPUT/.test(e.target.tagName))return;if(e.key==='ArrowRight')$('next').click();if(e.key==='ArrowLeft')$('previous').click()});show();
</script></body></html>'''
    page=page.replace('<option value="same">Drone encoder for both views — trial</option>','<option value="same" selected>Current: drone encoder for both views</option>')
    page=page.replace('No further labeling is needed now.', 'Optional XY hints and pass boundaries can now be added in the updated labeler.')
    page=page.replace('Blue highlights a ground marker you clicked;', 'Blue highlights a recorded click consistent with your reference choice;')
    page=page.replace('No-reference labels','No crosshair / reference unassigned')
    page=page.replace('Six click/recognition-label disagreements are flagged at the affected frames. Original exports and the newer autosave are preserved separately. The downloadable score reports both versions.', 'Your reference choices take precedence over conflicting legacy point IDs. Conflicting clicks are hidden here; raw exports remain preserved. Unassigned flight frames are inside the area with no visible crosshair, not outside-map negatives. Scores describe agreement with your intended labels.')
    page=page.replace('Click and recognition labels disagree here. Original annotations retained.', 'Your reference choice is authoritative. A conflicting or unassigned legacy pixel click is excluded from the map display.')
    page=page.replace('Recognition label: no reference patch.', 'No crosshair/reference assignment; user reports the flight is within the grid.')
    page=page.replace('The first value uses the original satellite/drone pairing.', 'These are reference-label agreement scores, not metric camera-position accuracy. The first value uses the original satellite/drone pairing.')
    page=page.replace('<div class="card"><h2>Mapping tools: practical choice</h2>', '<div class="card"><h2>Labels</h2><p><a href="../../../experiments/grid_20261105/labeler.html" target="_blank">Open the updated XY and pass labeler</a></p></div><div class="card"><h2>Mapping tools: practical choice</h2>')
    page=page.replace('Our separate planar stitch connects all sampled frames but fails unused marker checks:', 'The earlier planar stitch used legacy marker identities that are now under review; its historical check results were:')
    page=page.replace('The second uses the drone encoder for both the phone-photo gallery and video.', 'The second uses the drone encoder for both the phone-photo gallery and video, which is now our primary exploratory method.')
    replacements={'__DATA__':data,'__BASE__':f"5/38 ({base['recall']['1']:.1%})",'__TRIAL__':f"16/38 ({trial['recall']['1']:.1%})",'__SFM__':str(sfm['registered_images']),
        '__RMSE__':f"{mapping['check']['rmse_m']:.2f}",'__MAX__':f"{mapping['check']['max_m']:.2f}"}
    for key,value in replacements.items():page=page.replace(key,value)
    (OUT/'index.html').write_text(page,encoding='utf-8')
    # A warning remains embedded even when the failed image is opened on its own.
    failed=Image.open(WORK/'map2d/high_quality_365_452/map_overview.jpg').convert('RGB')
    d=ImageDraw.Draw(failed);d.rectangle((0,0,1800,115),fill='#7f201f')
    d.text((25,12),'FAILED CONTROL CHECK — DIAGNOSTIC ONLY',font=ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf',39),fill='white')
    d.text((25,65),'Withheld marker error up to 4.46 m. Do not use as a surveyed map.',font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',28),fill='white')
    failed.save(WORK/'map2d/high_quality_365_452/diagnostic_failed_map.jpg')
    print(OUT/'index.html')


if __name__=='__main__':main()
