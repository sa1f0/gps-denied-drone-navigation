"""CPU COLMAP sparse 3D reconstruction, camera path and a self-contained viewer.

This is an offline, noncausal mapping experiment, not flight odometry. No GPS,
telemetry or altitude guesses are supplied. Metric scale needs surveyed controls.
"""
import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"output/offline_dependencies"))
import numpy as np
from localnav.grid_validation import read_json,write_json,sha256,similarity
from tools.grid.verify_grid_video import project,fresh,DEFAULT_PROJECT


def viewer(path, points, colors, cameras, units):
    # Canvas projection keeps the viewer usable offline, without a CDN/server.
    rng=np.random.default_rng(3)
    if len(points)>12000:
        ids=rng.choice(len(points),12000,replace=False);points=points[ids];colors=colors[ids]
    data=json.dumps(dict(points=np.round(points,5).tolist(),colors=colors.tolist(),
        cameras=cameras,units=units),allow_nan=False).replace("</","<\\/")
    html="""<!doctype html><meta charset="utf-8"><title>Recorded flight sparse reconstruction</title>
<style>html,body{height:100%;overflow:hidden}body{display:flex;flex-direction:column;margin:0;background:#101923;color:#e7eef5;font:16px Arial}header{padding:18px 24px;max-width:1100px}h1{font-size:23px;margin:0 0 10px}p{margin:6px 0;line-height:1.4}canvas{display:block;width:100%;flex:1;min-height:220px;touch-action:none}button{padding:8px 14px;background:#e7eef5;border:0;border-radius:5px;margin:5px}#info{color:#ffd184}</style>
<header><h1>Recorded flight sparse reconstruction</h1><p id="info"></p><p>Drag to orbit · wheel to zoom · blue points and line show registered camera centers. The original color points reconstruct the observed surfaces.</p><p>Offline COLMAP mapping uses later frames to refine earlier poses. This viewer does not demonstrate an onboard real-time estimator or independent position accuracy.</p><button onclick="yaw=0;pitch=Math.PI/2;zoom=3;draw()">XY view</button><button onclick="yaw=.4;pitch=.5;zoom=3;draw()">Perspective</button><label><input id="path" type="checkbox" checked onchange="draw()">Camera path</label></header><canvas id="c"></canvas>
<script>const D=__DATA__; const c=document.getElementById('c'),ctx=c.getContext('2d');
let yaw=.4,pitch=.5,zoom=3,drag=false,last=[0,0];let pts=D.points, cams=D.cameras;
let all=pts.concat(cams.map(x=>x.xyz));let center=[0,1,2].map(i=>all.reduce((s,p)=>s+p[i],0)/Math.max(1,all.length));
let radius=Math.max(.01,...all.map(p=>Math.hypot(...p.map((v,i)=>v-center[i]))));
document.getElementById('info').textContent=`${pts.length} displayed points · ${cams.length} registered cameras · ${D.units}`;
function proj(p){let x=(p[0]-center[0])/radius,y=(p[1]-center[1])/radius,z=(p[2]-center[2])/radius;let a=x*Math.cos(yaw)-y*Math.sin(yaw),b=x*Math.sin(yaw)+y*Math.cos(yaw);let v=z*Math.cos(pitch)-b*Math.sin(pitch),d=zoom+b*Math.cos(pitch)+z*Math.sin(pitch);return [c.width/2+a*c.height/d,c.height/2-v*c.height/d,d]}
function draw(){c.width=c.clientWidth*devicePixelRatio;c.height=c.clientHeight*devicePixelRatio;ctx.fillStyle='#101923';ctx.fillRect(0,0,c.width,c.height);for(let i=0;i<pts.length;i++){let p=proj(pts[i]);if(p[2]<=.05)continue;let col=D.colors[i];ctx.fillStyle=`rgb(${col[0]},${col[1]},${col[2]})`;ctx.fillRect(p[0],p[1],2*devicePixelRatio,2*devicePixelRatio)}if(document.getElementById('path').checked){ctx.strokeStyle='#55bfff';ctx.lineWidth=1.5*devicePixelRatio;ctx.beginPath();cams.forEach((p,i)=>{let q=proj(p.xyz);if(i===0||p.break_before)ctx.moveTo(q[0],q[1]);else ctx.lineTo(q[0],q[1])});ctx.stroke();cams.forEach((p,i)=>{let q=proj(p.xyz);ctx.fillStyle=i===0?'#8affb4':'#55bfff';ctx.beginPath();ctx.arc(q[0],q[1],3*devicePixelRatio,0,7);ctx.fill()})}}
c.onpointerdown=e=>{drag=true;last=[e.clientX,e.clientY];c.setPointerCapture(e.pointerId)};c.onpointerup=()=>drag=false;c.onpointermove=e=>{if(drag){yaw+=(e.clientX-last[0])*.006;pitch+=(e.clientY-last[1])*.006;last=[e.clientX,e.clientY];draw()}};c.onwheel=e=>{e.preventDefault();zoom=Math.max(1.3,Math.min(15,zoom*Math.exp(e.deltaY*.001)));draw()};window.onresize=draw;draw();</script>""".replace("__DATA__",data)
    path.write_text(html,encoding="utf-8")


def reconstruct(a,p):
    import pycolmap
    frames_dir=p["work"]/a.frames
    manifest=read_json(frames_dir/"manifest.json")
    selected=[f for f in manifest["frames"] if a.start<=f["timestamp_s"] and
        (a.end is None or f["timestamp_s"]<=a.end) and f["sharpness"]>=a.min_sharpness]
    if len(selected)>a.max_images:
        ids=np.unique(np.linspace(0,len(selected)-1,a.max_images).round().astype(int))
        selected=[selected[i] for i in ids]
    if len(selected)<3:raise ValueError("At least three usable sampled frames are required")
    directory=fresh(p["work"]/"sfm"/a.name)
    image_dir=directory/"images";image_dir.mkdir()
    for f in selected:
        try:(image_dir/f["image"]).hardlink_to(frames_dir/f["image"])
        except OSError:shutil.copy2(frames_dir/f["image"],image_dir/f["image"])
    attempt=dict(pycolmap_version=pycolmap.__version__,input_manifest_sha256=sha256(frames_dir/"manifest.json"),
        selected_frames=selected,source_video=manifest["video"],camera_model=a.camera_model,
        focal_length_initial_factor=a.focal_factor,calibration="Estimated from images; not a measured camera calibration",
        gps_used=False,imu_used=False,assumed_altitude_used=False,causal=False,scale="arbitrary until surveyed controls are applied")
    write_json(directory/"attempt.json",attempt)
    start=time.perf_counter();db=directory/"database.db"
    reader=pycolmap.ImageReaderOptions();reader.camera_model=a.camera_model;reader.default_focal_length_factor=a.focal_factor
    ext=pycolmap.FeatureExtractionOptions();ext.num_threads=a.threads;ext.max_image_size=1280;ext.sift.max_num_features=3000
    pycolmap.extract_features(db,image_dir,camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader,extraction_options=ext,device=pycolmap.Device.cpu)
    matching=pycolmap.FeatureMatchingOptions();matching.num_threads=a.threads;matching.use_gpu=False
    seq=pycolmap.SequentialPairingOptions();seq.overlap=a.overlap;seq.quadratic_overlap=True;seq.num_threads=a.threads
    pycolmap.match_sequential(db,matching_options=matching,pairing_options=seq,device=pycolmap.Device.cpu)
    options=pycolmap.IncrementalPipelineOptions();options.num_threads=a.threads;options.random_seed=7
    options.min_model_size=3;options.max_num_models=10
    if a.max_runtime>0:options.max_runtime_seconds=a.max_runtime
    sparse=directory/"sparse";sparse.mkdir()
    models=pycolmap.incremental_mapping(db,image_dir,sparse,options=options)
    if not models:
        write_json(directory/"result.json",dict(status="NO_RECONSTRUCTION",elapsed_s=time.perf_counter()-start,
            selected_images=len(selected),reason="Insufficient connected texture/parallax or unsuitable camera model. No path was invented."))
        print(f"No reconstruction. Diagnostics preserved: {directory}")
        return 2
    best_id=max(models,key=lambda k:models[k].num_reg_images())
    model=models[best_id]
    (directory/"model").mkdir()
    model.write(directory/"model");model.export_PLY(directory/"sparse.ply")
    times={f["image"]:f["timestamp_s"] for f in selected}
    cameras=[]
    for im in model.images.values():
        if not im.has_pose:continue
        cameras.append(dict(image=im.name,timestamp_s=times[im.name],xyz=im.projection_center().tolist()))
    cameras.sort(key=lambda r:r["timestamp_s"])
    step=float(np.median(np.diff([r["timestamp_s"] for r in selected]))) if len(selected)>1 else 1.
    for i,row in enumerate(cameras):row["break_before"]=i==0 or row["timestamp_s"]-cameras[i-1]["timestamp_s"]>step*2.5
    points=np.array([pt.xyz for pt in model.points3D.values()]);colors=np.array([pt.color for pt in model.points3D.values()])
    write_json(directory/"scene.json",dict(points=points.tolist(),colors=colors.tolist(),cameras=cameras,units="arbitrary monocular scale"))
    with (directory/"camera_path.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["image","timestamp_s","x_arbitrary","y_arbitrary","z_arbitrary","break_before"])
        for c in cameras:w.writerow([c["image"],c["timestamp_s"],*c["xyz"],c["break_before"]])
    viewer(directory/"viewer.html",points,colors,cameras,"Arbitrary monocular units; not meters")
    result=dict(status="SPARSE_RECONSTRUCTION",elapsed_s=time.perf_counter()-start,selected_images=len(selected),
        registered_images=len(cameras),registered_fraction=len(cameras)/len(selected),points3D=model.num_points3D(),
        mean_reprojection_px=model.compute_mean_reprojection_error(),components=len(models),largest_component_id=best_id,
        complete_flight_trajectory=False,metric_scale=False,independent_ground_truth=False,
        method="CPU incremental COLMAP; offline sparse point cloud and camera trajectory, not a dense mesh or real-time SLAM",
        limitations="Unregistered frames remain gaps; disconnected components are not stitched by assumed flight motion")
    write_json(directory/"result.json",result);print(json.dumps(result,indent=2));print(directory/"viewer.html")
    return 0


def align(a,p):
    import pycolmap
    directory=p["work"]/"sfm"/a.name
    controls=read_json(p["resolve"](a.controls))
    if not controls.get("reviewed",False):raise ValueError("Review the actual marker observations and set reviewed=true before metric alignment")
    model=pycolmap.Reconstruction(directory/"model")
    by_name={im.name:im for im in model.images.values() if im.has_pose}
    attempted,src,dst,check_src,check_dst=[],[],[],[],[]
    for control in controls["points"]:
        rays=[]
        for obs in control["observations"]:
            if obs["image"] not in by_name:continue
            im=by_name[obs["image"]];cam=model.cameras[im.camera_id]
            # User annotation uses OpenCV integer-centered pixels; COLMAP uses +0.5.
            xy=cam.cam_from_img(np.array([obs["u"]+.5,obs["v"]+.5]))
            if xy is None:continue
            R=im.cam_from_world().rotation.matrix();direction=R.T@np.array([xy[0],xy[1],1.])
            direction/=np.linalg.norm(direction)
            rays.append((im.projection_center(),direction))
        if len(rays)<2:continue
        A=sum(np.eye(3)-np.outer(d,d) for c,d in rays)
        if np.linalg.cond(A)>1e6:continue
        b=sum((np.eye(3)-np.outer(d,d))@c for c,d in rays)
        xyz=np.linalg.solve(A,b)
        if any(np.dot(xyz-c,d)<=0 for c,d in rays):continue
        item=dict(point_id=control["point_id"],triangulated_xyz=xyz.tolist(),views=len(rays),role=control.get("role","fit"))
        attempted.append(item)
        target=p["grid"][control["point_id"]]
        if control.get("role","fit")=="check":check_src.append(xyz);check_dst.append(target)
        else:src.append(xyz);dst.append(target)
    scale,R,t=similarity(src,dst)
    scene=read_json(directory/"scene.json")
    pts=scale*np.asarray(scene["points"])@R.T+t
    cameras=[]
    for c in scene["cameras"]:cameras.append(dict(c,xyz=(scale*R@np.array(c["xyz"])+t).tolist()))
    checks=np.linalg.norm(scale*np.asarray(check_src)@R.T+t-np.asarray(check_dst),axis=1).tolist() if check_src else []
    result=dict(scale=scale,rotation=R.tolist(),translation=t.tolist(),fit_controls=len(src),check_controls=len(check_src),
        check_errors_m=checks,fit_rmse_m=float(np.sqrt(np.mean(np.sum((scale*np.asarray(src)@R.T+t-np.asarray(dst))**2,axis=1)))),
        triangulated_controls=attempted,scope="Surveyed grid alignment of an image-derived reconstruction; not independent flight accuracy")
    write_json(directory/"alignment.json",result)
    write_json(directory/"scene_metric.json",dict(points=pts.tolist(),colors=scene["colors"],cameras=cameras,units="grid meters Z up"))
    viewer(directory/"viewer_metric.html",pts,np.array(scene["colors"]),cameras,"Grid meters Z up; inspect held-out control errors")
    print(json.dumps(result,indent=2));return 0


def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--project",type=Path,default=DEFAULT_PROJECT)
    sub=q.add_subparsers(dest="command",required=True)
    r=sub.add_parser("reconstruct");r.add_argument("--name",default="pilot");r.add_argument("--frames",default="frames")
    r.add_argument("--start",type=float,default=0);r.add_argument("--end",type=float)
    r.add_argument("--min-sharpness",type=float,default=0);r.add_argument("--max-images",type=int,default=220)
    r.add_argument("--camera-model",default="SIMPLE_RADIAL");r.add_argument("--focal-factor",type=float,default=.7)
    r.add_argument("--overlap",type=int,default=8);r.add_argument("--threads",type=int,default=4)
    r.add_argument("--max-runtime",type=int,default=600)
    r=sub.add_parser("align");r.add_argument("--name",default="pilot");r.add_argument("--controls",required=True)
    a=q.parse_args()
    try:return {"reconstruct":reconstruct,"align":align}[a.command](a,project(a.project))
    except (ValueError,FileNotFoundError,ImportError,RuntimeError) as e:print(f"STOP: {e}",file=sys.stderr);return 2


if __name__=="__main__":raise SystemExit(main())
