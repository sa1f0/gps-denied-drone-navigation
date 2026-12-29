"""Import recorded Pi frames into the existing image-only grid replay format."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

import cv2


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(stream.read()).hexdigest()


def prepare(source, output, fps=2., start=0., end=None):
    source = source.resolve()
    output = output.resolve()
    if output == source or source in output.parents:
        raise ValueError('Use a separate output folder; keep the original recording intact')
    if not all(math.isfinite(x) for x in (fps,start)) or not 0 < fps <= 60 or start < 0 or (
        end is not None and (not math.isfinite(end) or end <= start)):
        raise ValueError('Invalid sampling rate or time range')
    if output.exists():
        raise ValueError('Output folder already exists')
    session_path, frames_path = source/'session.json', source/'frames.jsonl'
    session = json.loads(session_path.read_text(encoding='utf-8-sig'))
    zero = session.get('host_start_monotonic_ns')
    if type(zero) is not int or zero < 0:
        raise ValueError('The session lacks a valid host monotonic start time')
    selected, previous, bucket = [], None, None
    with frames_path.open(encoding='utf-8-sig') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                stamp = row['host_received_monotonic_ns']
                if type(stamp) is not int or stamp < zero or (previous is not None and stamp <= previous):
                    raise ValueError('Invalid or non-increasing frame receive time')
                previous = stamp
                when = (stamp-zero)/1e9
                if when < start or end is not None and when >= end:
                    continue
                current_bucket = math.floor((when-start)*fps+1e-8)
                if current_bucket == bucket:
                    continue
                image = (source / row['image']).resolve()
                if source not in image.parents or not image.is_file():
                    raise ValueError('Image is missing or outside the session folder')
                selected.append((row, image, when, line_number))
                bucket = current_bucket
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'frames.jsonl line {line_number}: {exc}') from exc
    if not selected:
        raise ValueError('No camera frames in the selected interval')
    output.mkdir(parents=True)
    records = []
    for row, image, when, line in selected:
        frame = cv2.imread(str(image))
        if frame is None:
            raise ValueError(f'Cannot decode selected image from frames.jsonl line {line}: {image.name}')
        name = f'frame_{len(records):08d}.jpg'
        if image.suffix.lower() not in ('.jpg','.jpeg'):
            raise ValueError('The Pi recorder is expected to save JPEG images')
        shutil.copy2(image, output/name)
        height,width = frame.shape[:2]
        records.append(dict(sample_id=len(records), source_frame=row.get('sequence',line-1),
            image=name, timestamp_s=when, raw_size=[width,height], saved_size=[width,height],
            sharpness=float(cv2.Laplacian(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),cv2.CV_64F).var()),
            sha256=sha256(image), source_image=row['image'], source_jsonl_line=line,
            host_received_monotonic_ns=row['host_received_monotonic_ns'],
            sensor_timestamp_ns=row.get('sensor_timestamp_ns')))
    session_hash = sha256(session_path)
    manifest = dict(query_session=f'pi_{source.name}_{session_hash[:12]}',
        source_type='pi_camera_recording', source_directory=str(source),
        session_sha256=session_hash, source_frames_jsonl_sha256=sha256(frames_path),
        time_basis='Pi host receipt time relative to session start; NOT calibrated exposure time',
        requested_fps=fps, requested_start_s=start, requested_end_s=end,
        stop_reason='selected_saved_frames', frames=records,
        blur_policy='No sharpness threshold used; all frames selected by time are retained',
        truth_used_by_estimator=False, telemetry_used_by_estimator=False,
        note='Use calibration for this exact Pi capture mode/focus if available; phone/action-camera calibration is not interchangeable')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding='utf-8')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('session',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--fps',type=float,default=2.)
    p.add_argument('--start',type=float,default=0.)
    p.add_argument('--end',type=float)
    a=p.parse_args()
    try:
        manifest=prepare(a.session,a.output,a.fps,a.start,a.end)
    except (ValueError,OSError) as exc:
        p.exit(2,str(exc)+'\n')
    print(f"Prepared {len(manifest['frames'])} images in {a.output.resolve()}")
    print('Next: python tools/grid/verify_grid_video.py predict --frames "'+str(a.output.resolve())+'" --branch drone --name UNIQUE_RUN_NAME')


if __name__=='__main__':
    main()
