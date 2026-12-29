"""Causal feature motion through the complete video, including map-match gaps.

Outputs relative planar image coordinates until calibrated metric anchors exist.
These coordinates are not camera XY in meters and are never sent to a vehicle.
"""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"output/offline_dependencies"))
import cv2
import numpy as np
from localnav.grid_validation import transform,write_json,sha256
from tools.grid.verify_grid_video import project,fresh,DEFAULT_PROJECT,av_module,put


class ImageMotion:
    def __init__(self):
        self.previous=None;self.points=None;self.segment=-1;self.H=np.eye(3)

    def update(self,image):
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        result=dict(tracked=False,reason="initialization",inliers=0,coverage=0.)
        if self.previous is not None and self.points is not None and len(self.points)>=25:
            nxt,status,_=cv2.calcOpticalFlowPyrLK(self.previous,gray,self.points,None,winSize=(25,25),maxLevel=4)
            if nxt is not None:
                back,bs,_=cv2.calcOpticalFlowPyrLK(gray,self.previous,nxt,None,winSize=(25,25),maxLevel=4)
                if back is not None:
                    good=(status.ravel()!=0)&(bs.ravel()!=0)&(np.linalg.norm(back-self.points,axis=2).ravel()<1.)
                    if good.sum()>=25:
                        old,new=self.points[good],nxt[good]
                        H,mask=cv2.findHomography(old,new,cv2.RANSAC,2.,maxIters=1500,confidence=.995)
                        if H is not None and mask is not None:
                            keep=mask.ravel().astype(bool)
                            n,ratio=int(keep.sum()),float(keep.mean())
                            coverage=cv2.contourArea(cv2.convexHull(old[keep]))/(gray.shape[0]*gray.shape[1]) if n>=3 else 0.
                            result.update(inliers=n,coverage=float(coverage),inlier_ratio=ratio)
                            if n>=25 and ratio>=.65 and coverage>=.10 and np.isfinite(H).all() and np.linalg.cond(H)<1e7:
                                candidate=self.H@np.linalg.inv(H)
                                center=transform([[(gray.shape[1]-1)/2,(gray.shape[0]-1)/2]],candidate)[0]
                                if np.isfinite(center).all() and np.linalg.norm(center)<1e7:
                                    self.H=candidate
                                    result.update(tracked=True,reason="feature_motion",points=new[keep].reshape(-1,2)[:100].tolist(),
                                        incremental_homography=H.tolist())
                    if not result["tracked"]:result["reason"]="insufficient_distributed_consistent_tracks"
        if not result["tracked"]:
            self.segment+=1;self.H=np.eye(3)
        self.previous=gray
        self.points=cv2.goodFeaturesToTrack(gray,450,.01,7)
        result.update(segment=self.segment,relative_plane_uv=transform([[(gray.shape[1]-1)/2,(gray.shape[0]-1)/2]],self.H)[0].tolist())
        return result


def main():
    q=argparse.ArgumentParser(description=__doc__)
    q.add_argument("--project",type=Path,default=DEFAULT_PROJECT);q.add_argument("--name",default="motion")
    q.add_argument("--fps",type=float,default=10);q.add_argument("--max-edge",type=int,default=640)
    q.add_argument("--start",type=float,default=0);q.add_argument("--end",type=float)
    a=q.parse_args()
    if a.fps<=0 or a.max_edge<320 or a.start<0:q.error("Positive fps and max edge >=320 required")
    p=project(a.project);video=p["resolve"](p["video"]);av=av_module()
    import imageio_ffmpeg
    container=av.open(str(video));stream=container.streams.video[0]
    stream.thread_type="AUTO";stream.codec_context.thread_count=4
    directory=fresh(p["work"]/"motion"/a.name)
    writer=imageio_ffmpeg.write_frames(str(directory/"motion_replay.mp4"),(1280,720),fps=a.fps,
        codec="libx264",pix_fmt_in="rgb24",pix_fmt_out="yuv420p",quality=7,
        ffmpeg_log_level="error",output_params=["-movflags","+faststart"])
    writer.send(None);tracker=ImageMotion();rows=[];path=[];offset=None;target=a.start
    start=time.perf_counter();decode_error=None
    try:
        with (directory/"motion.jsonl").open("w",encoding="utf-8") as log:
            for i,frame in enumerate(container.decode(stream)):
                if frame.pts is None:raise ValueError("Missing video PTS")
                absolute=float(frame.pts*frame.time_base)
                if offset is None:offset=absolute
                ts=absolute-offset
                if a.end is not None and ts>=a.end:break
                if ts+1e-7<target:continue
                target=a.start+(int(np.floor((ts-a.start)*a.fps+1e-6))+1)/a.fps
                image=frame.to_ndarray(format="bgr24")
                h,w=image.shape[:2];scale=min(1.,a.max_edge/max(w,h))
                image=cv2.resize(image,(round(w*scale),round(h*scale)))
                tick=time.perf_counter();result=tracker.update(image);ms=(time.perf_counter()-tick)*1000
                row=dict(timestamp_s=ts,source_frame=i,pts=int(frame.pts),tracking_ms=ms,**result)
                log.write(json.dumps(row,allow_nan=False)+"\n")
                rows.append({k:v for k,v in row.items() if k not in ("points","incremental_homography")})
                if not result["tracked"]:path=[]
                path.append(np.array(result["relative_plane_uv"]))
                canvas=np.full((720,1280,3),(23,26,30),np.uint8)
                put(canvas,"CAUSAL VISUAL MOTION    |    NO GPS / NO IMU",20,32,size=.7)
                put(canvas,f"Video t={ts:.2f}s  segment {result['segment']}  " + ("TRACKING" if result["tracked"] else "RESET / UNINITIALIZED"),20,67)
                vis=image.copy()
                for xy in result.get("points",[]):cv2.circle(vis,tuple(np.round(xy).astype(int)),2,(80,255,80),-1)
                factor=min(780/vis.shape[1],520/vis.shape[0]);vis=cv2.resize(vis,(round(vis.shape[1]*factor),round(vis.shape[0]*factor)))
                xx=10+(780-vis.shape[1])//2;yy=100+(520-vis.shape[0])//2
                canvas[yy:yy+vis.shape[0],xx:xx+vis.shape[1]]=vis
                put(canvas,f"{result['inliers']} inliers  coverage {result['coverage']:.2f}  tracker {ms:.1f} ms",20,652)
                put(canvas,"Reinitialization begins a separate segment; gaps are not joined",20,680,size=.5)
                put(canvas,"Relative ground-plane image motion",820,105,size=.56)
                put(canvas,"Scale and metric camera pose unknown",820,135,(0,190,255),.49)
                points=np.array(path);lo=points.min(0);hi=points.max(0);span=max(120.,float((hi-lo).max()))
                mid=(hi+lo)/2
                def screen(x):return tuple(np.round((x-mid)*320/span+[1040,360]).astype(int))
                for aa,bb in zip(points,points[1:]):cv2.line(canvas,screen(aa),screen(bb),(255,170,40),2)
                cv2.circle(canvas,screen(points[-1]),6,(255,170,40),-1)
                cv2.drawMarker(canvas,screen(points[0]),(80,230,100),cv2.MARKER_CROSS,15,2)
                put(canvas,"Blue: tracked image-center projection",820,575,(255,170,40),.46)
                put(canvas,"This is not an 8 x 8 m position estimate",820,604,(0,190,255),.46)
                put(canvas,"Tilt and changing height affect this path",820,635,size=.46)
                writer.send(np.ascontiguousarray(canvas[:,:,::-1]))
                if len(rows)==1:cv2.imwrite(str(directory/"preview.jpg"),canvas)
                if len(rows)%200==0:print(f"Motion t={ts:.1f}s, {len(rows)} frames, segment {tracker.segment}",flush=True)
    except Exception as e:
        decode_error=str(e)
    finally:container.close();writer.close()
    counts={}
    for r in rows:counts[str(r["segment"])]=counts.get(str(r["segment"]),0)+1
    summary=dict(processed_frames=len(rows),tracked_frames=sum(r["tracked"] for r in rows),
        segments=tracker.segment+1,segment_frame_counts=counts,video_sha256=sha256(video),
        selected_fps=a.fps,last_timestamp_s=rows[-1]["timestamp_s"] if rows else None,
        tracker_ms_p95=float(np.percentile([r["tracking_ms"] for r in rows],95)) if rows else None,
        elapsed_s=time.perf_counter()-start,decode_error=decode_error,metric_position=False,
        units="Local planar image pixels separately for each segment; not camera meters",
        causal=True,gps_used=False,imu_used=False,truth_used=False,
        limitation="Monocular projective tracking can drift and cannot separate translation, height and attitude without geometry/inertial constraints")
    write_json(directory/"summary.json",summary);print(json.dumps(summary,indent=2))
    return 0 if rows and decode_error is None else 2


if __name__=="__main__":raise SystemExit(main())
