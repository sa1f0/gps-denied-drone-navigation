"""Prepare camera-only sequences and independently score exported SLAM trajectories."""

import argparse
from bisect import bisect_left
import csv
from decimal import Decimal, InvalidOperation
import itertools
import json
from math import isfinite
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from localnav.geometry import similarity


def data_rows(path):
    with path.open(encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            data = line.strip()
            if data and not data.startswith('#'):
                yield number, data


def camera_rows(path):
    if path.suffix.lower() == '.json':
        manifest = json.loads(path.read_text(encoding='utf-8-sig'), parse_float=Decimal)
        return [(str(item['timestamp_s']), item['image']) for item in manifest['frames']]
    return [tuple(data.split(maxsplit=1)) for _, data in data_rows(path)]


def prepare(camera_input, output):
    import cv2

    rows = camera_rows(camera_input)
    if len(rows) < 2:
        raise ValueError('The camera sequence needs at least two frames.')
    source = camera_input.resolve().parent
    items = []
    for row in rows:
        if len(row) != 2:
            raise ValueError('Each camera record needs time in seconds and a relative image path.')
        stamp, name = row
        seconds = Decimal(stamp)
        nanos = int(round(seconds*Decimal(10**9)))
        if not 0 <= nanos < 2**64 or (items and nanos <= items[-1][0]):
            raise ValueError('Frame timestamps must be increasing, nonnegative, and distinct at nanosecond precision.')
        image = (source/name).resolve()
        if source not in image.parents or not image.is_file():
            raise ValueError(f'Image missing from the camera sequence: {name}')
        items.append((nanos,image))
    camera = output/'cam0'
    output.mkdir(parents=True, exist_ok=False)
    (camera/'data').mkdir(parents=True)
    resolution = None
    for nanos, source_image in items:
        image = cv2.imdecode(np.fromfile(source_image, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.dtype != np.uint8 or (image.ndim != 2 and image.shape[2] != 3):
            raise ValueError(f'Expected a readable 8-bit mono or colour frame: {source_image.name}')
        if resolution is None:
            resolution = image.shape
        if image.shape != resolution:
            raise ValueError('All frames must use the same dimensions and channel count.')
        destination = camera/'data'/f'{nanos}.png'
        if source_image.suffix.lower()=='.png':
            shutil.copyfile(source_image,destination)
        else:
            ok, encoded = cv2.imencode('.png',image)
            if not ok:
                raise ValueError(f'Failed to encode {source_image.name}')
            destination.write_bytes(encoded.tobytes())
    with (output/'frames.txt').open('w',encoding='utf-8') as index, (camera/'data.csv').open('w',encoding='utf-8') as table:
        table.write('#timestamp [ns],filename\n')
        for nanos, _ in items:
            filename = f'{nanos}.png'
            whole, fraction = divmod(nanos,10**9)
            index.write(f'{whole}.{fraction:09d} cam0/data/{filename}\n')
            table.write(f'{nanos},{filename}\n')
    result = dict(frames=len(items), resolution_px=[resolution[1],resolution[0]],
                  timestamp_basis='Original source timestamps in seconds, converted to integer nanoseconds',
                  source_index=str(camera_input.resolve()), tracking_input='Single camera stream')
    (output/'preparation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


def pose_rows(path):
    rows = []
    for number, data in data_rows(path):
        parts = data.split()
        if len(parts) != 8:
            raise ValueError(f'{path.name}:{number} needs TUM timestamp, XYZ and XYZW quaternion.')
        row = tuple(map(float,parts))
        if not all(map(isfinite,row)):
            raise ValueError(f'{path.name}:{number} contains a nonfinite value.')
        rows.append(row)
    values = np.asarray(rows,dtype=float).reshape(-1,8)
    if np.any(np.diff(values[:,0]) <= 0):
        raise ValueError(f'{path.name} must have strictly increasing timestamps in seconds.')
    return values


def associate(frames, estimate, tolerance):
    by_frame = {}
    for pose in estimate:
        t = pose[0]
        right = bisect_left(frames,t)
        candidates = range(max(0,right-1),min(len(frames),right+1))
        nearest = min(candidates,key=lambda index: abs(frames[index]-t))
        if abs(frames[nearest]-t) > tolerance:
            continue
        if nearest in by_frame:
            raise ValueError('Two estimated poses matched the same input frame. Check timestamp units and tolerance.')
        by_frame[nearest] = pose[1:4]
    return by_frame


def truth_at(t, times, positions, tolerance):
    right = bisect_left(times,t)
    if right<len(times) and times[right]==t:
        return positions[right]
    if right==0 or right==len(times):
        return None
    before, after = times[right-1:right+1]
    if max(t-before,after-t)>tolerance:
        return None
    fraction = (t-before)/(after-before)
    return (1-fraction)*positions[right-1]+fraction*positions[right]


def score(frames_input, estimated, ground_truth, output, fit_seconds, pose_tolerance, truth_tolerance, estimate_kind):
    frames = np.asarray([float(data.split(maxsplit=1)[0]) for _, data in data_rows(frames_input)])
    if len(frames)<2 or not np.isfinite(frames).all() or np.any(np.diff(frames)<=0):
        raise ValueError('Supply an increasing frame timeline in seconds.')
    truth = pose_rows(ground_truth)
    if len(truth)<2:
        raise ValueError('Supply at least two independent camera poses for truth.')
    exported = pose_rows(estimated)
    estimates = associate(frames,exported,pose_tolerance)
    locations = [truth_at(t,truth[:,0],truth[:,1:4],truth_tolerance) for t in frames]
    split = frames[0]+fit_seconds
    paired = [index for index in estimates if locations[index] is not None]
    fit = [index for index in paired if frames[index]<split]
    held_out = [index for index in paired if frames[index]>=split]
    received = [index in estimates for index in range(len(frames))]
    longest = max((sum(1 for _ in run) for valid, run in itertools.groupby(received) if not valid),default=0)
    observed_times = [frames[0], *(frames[index] for index in sorted(estimates)), frames[-1]]
    result = dict(status='unscorable', estimate_kind=estimate_kind, expected_input_frames=len(frames),
                  poses_matched_to_input=len(estimates), unmatched_estimated_poses=len(exported)-len(estimates),
                  pose_export_fraction=len(estimates)/len(frames), longest_run_without_exported_pose_frames=longest,
                  largest_interval_between_exports_s=float(np.diff(observed_times).max()),
                  first_export_s_from_start=float(frames[min(estimates)]-frames[0]) if estimates else None,
                  truth_available_frames=sum(location is not None for location in locations),
                  fit_frame_pairs=len(fit), held_out_frame_pairs=len(held_out), fit_seconds_from_start=fit_seconds,
                  pose_match_tolerance_s=pose_tolerance, truth_bracket_tolerance_s=truth_tolerance,
                  scope='Position error after one Sim(3) fit on an initial interval. '
                        'Original monocular coordinates have free scale. Keyframe-only exports do not measure full tracking coverage.')
    aligned, errors = {}, {}
    try:
        if not paired:
            raise ValueError('No exported poses match both frame times and camera truth. Check timestamps and tracking.')
        transform = similarity([estimates[index] for index in fit], [locations[index] for index in fit])
        if not held_out:
            raise ValueError('There are no matched camera poses with truth after the alignment interval.')
    except (ValueError, np.linalg.LinAlgError) as error:
        result['reason'] = str(error)
    else:
        scale, rotation, translation = transform
        aligned = {index: scale * rotation @ point + translation for index, point in estimates.items()}
        errors = {index: float(np.linalg.norm(aligned[index]-locations[index])) for index in held_out}
        values = np.asarray(list(errors.values()))
        truth_after_fit = sum(t>=split and location is not None for t,location in zip(frames,locations))
        result.update(status='scored', sim3_scale=scale, rotation=rotation.tolist(), translation_m=translation.tolist(),
                      held_out_fraction_of_frames_with_truth=len(held_out)/truth_after_fit,
                      held_out_position_rmse_m=float(np.sqrt(np.mean(values**2))),
                      held_out_position_p95_m=float(np.percentile(values,95)),
                      held_out_position_median_m=float(np.median(values)))
    output.mkdir(parents=True,exist_ok=False)
    with (output/'frames.csv').open('w',encoding='utf-8',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['timestamp_s','split','pose_exported','truth_x_m','truth_y_m','truth_z_m',
                         'aligned_x_m','aligned_y_m','aligned_z_m','held_out_error_m'])
        for index, t in enumerate(frames):
            location = locations[index] if locations[index] is not None else ('','','')
            writer.writerow([f'{t:.9f}','fit' if t<split else 'held_out',index in estimates,
                             *location,*aligned.get(index,('','','')),errors.get(index,'')])
    (output/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode',required=True)
    convert = sub.add_parser('prepare',help='Convert a TUM rgb.txt or existing Pi replay manifest to cam0 images and timestamps')
    convert.add_argument('camera_input',type=Path)
    measure = sub.add_parser('score',help='Score TUM camera positions and leave missing pose rows blank')
    measure.add_argument('--frames',dest='frames_input',required=True,type=Path)
    measure.add_argument('--estimated',required=True,type=Path)
    measure.add_argument('--truth',dest='ground_truth',required=True,type=Path)
    measure.add_argument('--estimate-kind',choices=['frame','keyframe'],default='frame')
    measure.add_argument('--fit-seconds',type=float,default=8.)
    measure.add_argument('--pose-tolerance',type=float,default=.005)
    measure.add_argument('--truth-tolerance',type=float,default=.05)
    for command in (convert,measure):
        command.add_argument('--output',required=True,type=Path)
    args = vars(parser.parse_args())
    mode = args.pop('mode')
    if mode=='score':
        for key in ('fit_seconds','pose_tolerance','truth_tolerance'):
            if not isfinite(args[key]) or args[key]<=0:
                parser.error('Set a positive finite alignment interval and timestamp tolerances.')
    try:
        result = (prepare if mode=='prepare' else score)(**args)
    except (ValueError, KeyError, InvalidOperation, OverflowError, OSError) as error:
        parser.exit(2,f'STOP: {error}\n')
    print(json.dumps(result,indent=2,allow_nan=False))
    return 2 if result.get('status')=='unscorable' else 0


if __name__=='__main__':
    raise SystemExit(main())
