"""Build one local review page from measured offline experiment outputs."""
import argparse
from collections import Counter
import html
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from localnav.grid_validation import read_json,write_json


def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--run",default="paired_checked")
    a=q.parse_args();root=Path(__file__).resolve().parents[2];work=root/"output/grid_20261105"
    run=read_json(work/"runs"/a.run/"run.json")
    import json
    rows=[json.loads(x) for x in (work/"runs"/a.run/"predictions.jsonl").read_text().splitlines()]
    counts=Counter(r["status"] for r in rows)
    motion=read_json(work/"motion/motion/summary.json");sfm=read_json(work/"sfm/pilot/result.json")
    tracked=motion["tracked_frames"]/motion["processed_frames"]
    data=dict(run=a.run,model_samples=run["samples"],statuses=dict(counts),metric_camera_fixes=run["metric_camera_fixes"],
        motion_frames=motion["processed_frames"],motion_tracked_updates=motion["tracked_frames"],
        motion_accepted_update_fraction=tracked,motion_resets=motion["segments"]-1,
        sfm_registered=sfm["registered_images"],sfm_selected=sfm["selected_images"],sfm_points=sfm["points3D"],
        metric_position_accuracy_verified=False,continuous_metric_navigation_verified=False)
    write_json(work/"review_summary.json",data)
    report=f"""# Recorded grid flight diagnostic results

The valid drive E recording was decoded and analyzed. This is an offline verification baseline on the supplied footage and nine iPhone reference photos. A continuous metric camera trajectory has not been validated.

## What was measured

- Video: HEVC, 3840 by 2160, approximately 59.94 fps and 240.98 seconds. See media_audit.json for the original checksum and container checks.
- Full model pass: {run['samples']} sampled frames at 2 Hz over the complete recording. Status counts: {dict(counts)}.
- {counts.get('REFERENCE_MATCH',0)} frames passed the reference-image geometric checks. This is an acceptance count, not a count of independently confirmed correct locations.
- Metric camera-center fixes: {run['metric_camera_fixes']}. The input has one labeled ground marker per independent reference photo and no measured query-camera calibration. Grid labels do not supply the missing image-to-ground transform or camera pose.
- Causal motion: {motion['processed_frames']} processed frames at 10 Hz, {motion['tracked_frames']} accepted motion updates ({tracked:.1%} of processed updates), and {motion['segments']-1} resets. Stationary/near-ground portions contribute to that percentage. It is not a position-accuracy score or an uninterrupted-flight success rate.
- Motion tracker-only p95: {motion['tracker_ms_p95']:.1f} ms on this Windows host. Complete decoding/rendering took {motion['elapsed_s']:.1f} s while other diagnostics also ran. This is not a Pi benchmark or a real-time pipeline claim.
- Sparse 3D attempt: {sfm['selected_images']} selected views after 55 s, {sfm['components']} components, largest component {sfm['registered_images']} registered views and {sfm['points3D']:,} scene points. Mean reprojection error {sfm['mean_reprojection_px']:.3f} px describes image consistency, not error in meters. The output is unscaled and incomplete.

## How to interpret this

The existing network was actually executed on this recording; the replay's orange marker shows its retrieved reference label. SIFT/RANSAC can verify an image association, but repeated pavement can still create incorrect associations. Independent labels are needed to determine retrieval recall and wrong accepted matches. No camera XY accuracy number is reported without reference measurements.

Your concern about gaps between reference patches is supported by the motion resets and disconnected reconstruction. The first tracker does not yet provide reliable continuous metric odometry. A future onboard estimator needs scale, camera geometry/IMU constraints, drift control, measured uncertainty, reset handling and fresh timing. A smooth-looking replay alone is insufficient.

The nine photos cover separate local patches, not every part of the 8 by 8 m area. Improve map coverage using an independent overlapping capture, and retain distinct query footage for testing. Using this video's reconstruction as both the map and its own accuracy reference would not provide an independent test.

## One task to do now

Open the review page and label ten clear frames in the annotation tool. Select visible reference patches; do not assign camera positions from marker IDs. Labels save automatically in the experiment folder. Score them later with:

```powershell
python tools/grid/verify_grid_video.py score-retrieval --name {a.run} --labels labels.json
```

Then expand labels across temporal blocks and add out-of-coverage examples. The next metric step is either measured camera/ground geometry or reviewed marker observations for a surveyed alignment of the reconstruction. The exact action-camera model and stabilization mode are still unconfirmed; the reference camera is an iPhone 14 Pro Max at 1x.

## Evidence files

- runs/{a.run}/predictions.jsonl and run.json preserve the full model results and decisions.
- runs/{a.run}/comparison.mp4 is the model replay, with no smoothing through failures.
- motion/motion/motion.jsonl and summary.json preserve motion updates and resets.
- sfm/pilot/model and sparse.ply preserve the COLMAP reconstruction; camera_path.csv records registered poses.
- sfm/pilot/attempt.json and result.json preserve selection and reconstruction scope.
- experiments/grid_20261105/labels.template.json starts a separate human labeling process.

The earlier runs/paired directory is retained as a development diagnostic. The delivered {a.run} pass uses the corrected empty-inlier rejection and preserves all frames. No flight-controller software, parameters or aircraft controls were changed for this work.
"""
    (work/"RESULTS.md").write_text(report,encoding="utf-8")
    page="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Your grid flight verification</title>
<style>:root{font-family:Arial,sans-serif;color:#203445;background:#eef3f6}body{max-width:1180px;margin:auto;padding:25px}h1{font-size:32px;margin:10px 0}h2{font-size:23px}p,li{line-height:1.55}.card{background:#fff;border:1px solid #cdd8e0;border-radius:12px;padding:22px;margin:20px 0}.note{background:#fff0d7;border-left:5px solid #d18b1b;padding:15px}.stats{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}.stat{min-width:0;background:#e4edf3;border-radius:8px;padding:17px}.stat b{display:block;font-size:28px;margin-bottom:6px}video{width:100%;max-height:620px;background:#141d26}iframe{width:100%;height:850px;border:0;background:#101923}.tabs{display:flex;gap:10px;flex-wrap:wrap;margin:20px 0}.tabs button,a.button,button.example{font:inherit;background:#1b6187;color:white;border:0;border-radius:6px;padding:12px 16px;text-decoration:none;cursor:pointer}.tabs button[aria-selected=true]{background:#10394f;outline:3px solid #c2d4e1}section[hidden]{display:none}.small{font-size:14px;color:#506a7d}code{background:#e9eef2;padding:3px 5px}ol li{margin:10px 0}img{max-width:100%;max-height:1000px;object-fit:contain}.key{padding:5px 9px;border-radius:5px;background:#e7eef4;display:inline-block;margin:3px}</style>
<div class="banner"><b>Current review: frames 365–452.</b> <a href="segment_365_452/index.html">Open the selected-segment 2D grid viewer and model comparison</a>. Full-video results below are retained baselines.</div>
<h1>Your grid flight verification</h1><p>One recording, nine reference photos, and a staged route to testing the existing X500. Start with the selected-segment viewer above.</p>
<div class="note"><b>The first diagnostic pass is complete. Position accuracy is still unscored.</b><br>The AI ran on the real recording. Its retrieved ground-marker label is not the drone's measured camera position. Motion continuity and metric scale remain separate problems to verify.</div>
<div class="stats"><div class="stat"><b>__SAMPLES__</b>sampled model queries</div><div class="stat"><b>__MATCHES__</b>geometric reference-image acceptances<br><span class="small">not verified accuracy</span></div><div class="stat"><b>__REGISTERED__ / __SELECTED__</b>views in the largest 3D component</div></div>
<nav class="tabs" aria-label="Review sections"><button data-tab="model" aria-selected="true">1 AI matching</button><button data-tab="motion" aria-selected="false">2 Motion through gaps</button><button data-tab="scene" aria-selected="false">3 Partial 3D reconstruction</button><button data-tab="next" aria-selected="false">4 Your next steps</button></nav>
<section id="model" class="card"><h2>What the model retrieved</h2><p><span class="key">Orange circle: AI reference label</span><span class="key">Purple diamond: SIFT-verified reference</span></p><p><button class="example" onclick="let v=document.querySelector('#model video');v.currentTime=95;v.pause();v.scrollIntoView({block:'center'})">Show the 95 second example</button></p><video controls preload="metadata" src="runs/__RUN__/comparison.mp4" poster="runs/__RUN__/preview.jpg"></video><p>This is 1x recording time with images/predictions sampled at 2 Hz. Skipping to about 70 seconds reaches the moving portion. Even a correct retrieved label identifies a ground patch; camera location additionally needs calibrated geometry.</p><details><summary>See the nine independent reference photos</summary><img src="audit/reference_atlas.jpg" alt="Nine reference photographs placed in their grid order, not an orthomosaic"></details></section>
<section id="motion" class="card" hidden><h2>Motion when a reference is absent</h2><video controls preload="metadata" src="motion/motion/motion_replay.mp4" poster="motion/motion/preview.jpg"></video><p>Green dots show tracked features. The blue path is relative planar image motion within a segment, with unknown scale. It is not an 8 by 8 m camera trajectory. Loss resets the segment rather than joining the gap.</p><p>__TRACKED__ accepted updates among __MOTION_FRAMES__ processed frames; __RESETS__ resets. Stationary footage is included. These counts do not prove continuous navigation.</p></section>
<section id="scene" class="card" hidden><h2>A real but incomplete sparse reconstruction</h2><p>__POINTS__ triangulated points in the largest component. Drag to orbit and scroll to zoom. Coordinates have arbitrary monocular scale; no 1.5 m height was assumed. Disconnected sections are not joined.</p><p><a href="sfm/pilot/viewer.html" target="_blank">Open the 3D viewer in its own tab</a></p><iframe title="Interactive sparse reconstruction" data-src="sfm/pilot/viewer.html"></iframe><p>To express this in grid meters, review marker observations across overlapping registered frames, fit at least three noncollinear surveyed controls and check other markers. A reconstruction made from this video is not independent ground truth for testing the same video's localization.</p></section>
<section id="next" class="card" hidden><h2>Do one small test next</h2><ol><li>Open the automatic labeling page. All frames and reference photos load for you. Label ten clear frames; use Unsure when you cannot identify the patch.</li><li>Labels save automatically in the experiment folder. Wait for the Saved message; no file moving is needed.</li><li>After that workflow is clear, expand the labels. Then address calibration, map coverage and scale before interpreting a moving dot as the drone's physical position.</li></ol><p><a class="button" href="../../experiments/grid_20261105/labeler.html" target="_blank">Open the labeling page</a></p><details><summary>Later X500 stages</summary><ol><li>Identify controller/firmware and keep a normal pilot-controlled baseline.</li><li>Verify Pi power, camera calibration, timing and barometer response.</li><li>Record synchronized X500 imagery/IMU/FC logs and evaluate the estimator in shadow mode.</li><li>Verify external navigation reception/fusion and loss behavior on the bench and in SITL.</li><li>Progress to a bounded supervised hover and a short waypoint sequence.</li></ol><p>The detailed numbered guide is in <code>docs/results/grid_video_verification.md</code>. It includes commands, data requirements and acceptance evidence for each stage.</p></details></section>
<p class="small">Recorded experiment outputs are preserved under output/grid_20261105. All computation and this viewer are local. No aircraft commands are sent.</p>
<script>for(let b of document.querySelectorAll('button[data-tab]'))b.onclick=()=>{for(let s of document.querySelectorAll('section'))s.hidden=s.id!==b.dataset.tab;for(let x of document.querySelectorAll('button[data-tab]'))x.setAttribute('aria-selected',String(x===b));for(let v of document.querySelectorAll('video'))v.pause();if(b.dataset.tab==='scene'){let f=document.querySelector('iframe');if(!f.src)f.src=f.dataset.src}};</script></html>"""
    values={"SAMPLES":run["samples"],"MATCHES":counts.get("REFERENCE_MATCH",0),"REGISTERED":sfm["registered_images"],
        "SELECTED":sfm["selected_images"],"RUN":a.run,"TRACKED":motion["tracked_frames"],"MOTION_FRAMES":motion["processed_frames"],
        "RESETS":motion["segments"]-1,"POINTS":f"{sfm['points3D']:,}"}
    for key,value in values.items():page=page.replace("__"+key+"__",html.escape(str(value)))
    (work/"index.html").write_text(page,encoding="utf-8")
    print(work/"index.html")


if __name__=="__main__":main()
