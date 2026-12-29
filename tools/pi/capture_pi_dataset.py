"""Camera-only Pi recording with image-linked sensor metadata and host times.

No flight-controller connection or navigation commands. Hardware behavior must
be verified on the Pi; timestamp logging alone does not synchronize an IMU.
"""
import argparse
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import time


def json_safe(value):
    if isinstance(value,dict):return {str(k):json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_safe(v) for v in value]
    if value is None or isinstance(value,(str,int,float,bool)):return value
    if hasattr(value,'tolist'):return json_safe(value.tolist())
    if hasattr(value,'item'):return json_safe(value.item())
    return str(value)


def timing_summary(rows,fps,save_every=1):
    stamps=[r.get('sensor_timestamp_ns') for r in rows]
    valid=[v for v in stamps if type(v) in (int,float)]
    intervals=[(b-a)/1e9 for a,b in zip(stamps,stamps[1:]) if type(a) in (int,float) and type(b) in (int,float)]
    positive=sorted(v for v in intervals if v>0)
    return dict(saved_frames=len(rows),sensor_timestamp_frames=len(valid),missing_sensor_timestamp_frames=len(rows)-len(valid),
        non_monotonic_sensor_intervals=sum(v<=0 for v in intervals),
        sensor_interval_median_s=positive[len(positive)//2] if positive else None,
        sensor_interval_max_s=max(positive) if positive else None,
        intervals_above_1_5_requested_period=sum(v>1.5*save_every/fps for v in intervals),
        requested_saved_period_s=save_every/fps,imu_clock_alignment_verified=False,
        interpretation='Sensor intervals are diagnostics. Exposure timing, readout, clock offset/drift and IMU alignment still need validation.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seconds',type=float,default=30);p.add_argument('--width',type=int,default=1280)
    p.add_argument('--height',type=int,default=720);p.add_argument('--fps',type=float,default=20)
    p.add_argument('--lens-position',type=float,required=True,help='Fixed focus value selected and visually checked on this camera')
    p.add_argument('--save-every',type=int,default=1,help='Save every Nth captured request; useful for calibration collection')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if not all(math.isfinite(v) for v in (a.seconds,a.fps,a.lens_position)) or not 1<=a.seconds<=1800 or not 1<=a.fps<=60 or min(a.width,a.height)<64 or a.lens_position<0 or a.save_every<1:
        p.error('Invalid recording size, duration, rate, focus or save stride')
    try:
        from picamera2 import Picamera2
        from libcamera import controls
        import cv2
    except ImportError as error:p.exit(2,'Run this on the Pi with the supported Picamera2/libcamera stack: '+str(error)+'\n')
    if a.output.exists():p.error('Output already exists; use a new recording name to preserve prior data')
    camera=Picamera2();rows=[];error=None;requests=0
    settings=camera.create_video_configuration(main={'size':(a.width,a.height),'format':'RGB888'},
        controls={'FrameRate':a.fps,'AfMode':controls.AfModeEnum.Manual,'LensPosition':a.lens_position},queue=False)
    try:
        camera.configure(settings);a.output.mkdir(parents=True)
        config=dict(created_utc=datetime.now(timezone.utc).isoformat(),requested=vars(a)|{'output':str(a.output)},
            camera_configuration=json_safe(camera.camera_configuration()),camera_properties=json_safe(camera.camera_properties),
            metadata_time_basis='Raw SensorTimestamp supplied by libcamera; host times use monotonic_ns. Cross-clock alignment is not assumed.',
            array_order='Picamera2 RGB888 buffer interpreted as OpenCV BGR; inspect a color target on the actual camera',
            flight_controller_connected_by_this_tool=False,imu_recorded=False)
        (a.output/'configuration.json').write_text(json.dumps(config,indent=2))
        camera.start();start=time.monotonic()
        with (a.output/'frames.jsonl').open('w',encoding='utf-8') as log:
            while time.monotonic()-start<a.seconds:
                begin=time.monotonic_ns();request=camera.capture_request();received=time.monotonic_ns()
                try:
                    metadata=json_safe(request.get_metadata())
                    if requests%a.save_every==0:
                        image=request.make_array('main');name=f'frame_{len(rows):06d}.jpg'
                        if not cv2.imwrite(str(a.output/name),image,[cv2.IMWRITE_JPEG_QUALITY,95]):raise RuntimeError('Image write failed')
                        row=dict(image=name,capture_request_index=requests,host_request_begin_ns=begin,
                            host_request_received_ns=received,host_write_complete_ns=time.monotonic_ns(),
                            sensor_timestamp_ns=metadata.get('SensorTimestamp'),metadata=metadata)
                        log.write(json.dumps(row,allow_nan=False)+'\n');log.flush();rows.append(row)
                        if len(rows)%50==0:print(f'Saved {len(rows)} frames',flush=True)
                finally:request.release()
                requests+=1
    except KeyboardInterrupt:error='Operator interrupted recording'
    except Exception as exc:error=repr(exc)
    finally:
        try:camera.stop()
        except Exception:pass
        camera.close()
        if a.output.exists():
            summary=timing_summary(rows,a.fps,a.save_every)|dict(capture_requests=requests,error=error,
                completed=error is None and bool(rows),hardware_calibration_verified=False)
            (a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
    if error or not rows:p.exit(2,(error or 'No frames captured')+'\n')


if __name__=='__main__':main()
