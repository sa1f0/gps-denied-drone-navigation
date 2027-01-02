"""Make a map from a recorded flight, for the map matcher to use on later flights.

    python tools/mapping/build_ground_map.py SESSION --output output/my_map
    python tools/retrieval/build_local_index.py --map output/my_map/map.json --encoders weights/onnx_v2_small \
        --output output/my_map/index --tile-width-m 3

    python tools/mapping/build_ground_map.py flight.mp4 --start-s 182 --end-s 226 --marks marks.json --output output/my_map

SESSION is a recording with frames.jsonl and telemetry.jsonl. GPS is not used. Optical flow, height
and heading place the photos, then matches between photos correct them. Positions are in metres north
and east of the start of the flight. `centre_north_east_m` in map.json says where the map's middle is.

A plain video has no height or heading, so its map needs measured marks for its size and direction.
The lens is solved from the video, unless --known-lens says that --hfov-deg is right. marks.json has this form, with u and v in pixels of the video:

    {"north_east_m": {"a": [0, 0], "b": [0, 8], "c": [8, 0], "d": [4, 4]},
     "fit": ["a", "b", "c"],
     "seen": [{"seconds": 182.4, "id": "a", "u": 1910, "v": 1066}]}

Marks that are not in "fit" are only used to measure the error of the finished map.
"""
import argparse
import csv
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from localnav.dataset import camera_arm_timestamp
from localnav.field_replay import armed_frame, read_rows
from localnav.flow_pipeline import FlowPipeline, PipelineConfig, recorded_mounting
from localnav.ground_mapper import MapperConfig, View, build, mosaic, nadir, straighten


def sharpness(gray):
    return float(cv2.Laplacian(cv2.resize(gray, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), cv2.CV_32F).var())


def keyframes(session, options, start_s=0., end_s=math.inf, spacing=.2, min_height=.6, include_disarmed=False):
    """Replay the flow and keep the sharpest photo of each short stretch of flight."""
    from collections import Counter
    session, skipped = Path(session), Counter()
    zero = json.loads((session / "session.json").read_text(encoding="utf-8-sig"))["host_start_monotonic_ns"]
    telemetry = read_rows(session / "telemetry.jsonl", skipped)
    waiting, pipeline = next(telemetry, None), FlowPipeline(options)
    views, best, last, resets = [], None, None, 0
    for frame in read_rows(session / "frames.jsonl", skipped):
        if type(frame.get("host_received_monotonic_ns")) is not int:
            continue
        seconds = (camera_arm_timestamp(frame) - zero) / 1e9
        # The whole recording is on disk, so attitude just after the photo may be used as well.
        while waiting is not None:
            received = waiting.get("received_monotonic_ns")
            if type(received) is int:
                received = (received - zero) / 1e9
                if received > seconds + .15:
                    break
                if isinstance(waiting.get("fields"), dict):
                    pipeline.receive(waiting.get("message"), waiting["fields"], received)
            waiting = next(telemetry, None)
        if not start_s <= seconds <= end_s or not include_disarmed and not armed_frame(frame):
            continue
        image = cv2.imread(str(session / frame["image"]))
        if image is None:
            skipped["missing_images"] += 1
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        flat, pose = pipeline.rectify(gray), pipeline.orientation(seconds)
        estimate = pipeline.update(seconds, flat, pose)
        resets = estimate.reset_count
        if pose.rotation is None or pose.height is None or pose.height < min_height or estimate.quality < 0:
            skipped["frames_without_height_or_flow"] += 1
            continue
        place = np.array(estimate.position, float)
        heading = math.atan2(pose.rotation[1, 0], pose.rotation[0, 0])
        if last is not None and np.linalg.norm(place - last[0]) < spacing * pose.height \
                and abs(math.remainder(heading - last[1], 2 * math.pi)) < math.radians(15):
            continue
        # Once far enough from the last photo, take the sharpest of the next few.
        score = sharpness(flat)
        if best is None:
            best = dict(score=-1., left=4)
        if score > best["score"]:
            best |= dict(score=score, view=View(frame["image"], pipeline.lens(image), pose.rotation, pose.height, place),
                         place=place, heading=heading, seconds=seconds)
        best["left"] -= 1
        if best["left"] <= 0:
            best["view"].seconds = best["seconds"]
            views.append(best["view"])
            last, best = (best["place"], best["heading"]), None
    if pipeline.lens is None or len(views) < 3:
        raise SystemExit(f"Only {len(views)} usable photos. Height is needed in every one. Skipped: {dict(skipped)}")
    return views, pipeline.lens.full, dict(skipped=dict(skipped), flow_restarts=resets)


def video_frames(path, start_s, end_s, rate, extra=()):
    """The sharpest frame of each short stretch, plus the frames at the `extra` times. 1280 pixels wide."""
    video = cv2.VideoCapture(str(path))
    fps = video.get(cv2.CAP_PROP_FPS)
    if not video.isOpened() or not fps:
        raise SystemExit(f"Cannot read {path}")
    last = min(video.get(cv2.CAP_PROP_FRAME_COUNT) - 1, end_s * fps)
    first, extra = round(start_s * fps), {round(t * fps) for t in extra}
    video.set(cv2.CAP_PROP_POS_FRAMES, first)
    number, stretch, best, views, scale = first, round(fps / rate), None, [], 1.

    def keep(number, image):
        view = View(f"{number / fps:.3f}", image, nadir(), 2.)
        view.seconds = number / fps
        views.append(view)

    while number <= last and video.grab():
        wanted, place = number in extra, (number - first) % stretch
        if wanted or place % max(1, stretch // 5) == 0:
            image = video.retrieve()[1]
            scale = min(1., 1280 / image.shape[1])
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            score = sharpness(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            if wanted:
                keep(number, image)
            elif best is None or score > best[0]:
                best = score, number, image
        if place == stretch - 1 and best:
            keep(*best[1:])
            best = None
        number += 1
    if len(views) < 3:
        raise SystemExit("The video has too few frames between these times.")
    h, w = views[0].image.shape[:2]
    return sorted(views, key=lambda v: v.seconds), np.array([[.65 * w, 0, (w - 1) / 2], [0, .65 * w, (h - 1) / 2], [0, 0, 1.]]), scale


def fit_marks(solution, marks, scale):
    """Shift, turn and size from the `fit` marks, and the error of every mark."""
    true, found = {k: complex(*v) for k, v in marks["north_east_m"].items()}, []
    for seen in marks["seen"]:
        gap, i = min((abs(v.seconds - seen["seconds"]), i) for i, v in enumerate(solution.views))
        if gap < .05 and solution.used[i]:
            pixel = [(seen["u"] + .5) * scale - .5, (seen["v"] + .5) * scale - .5]
            found.append((seen["id"], complex(*solution.ground(i, [pixel])[0])))
    fit = [(k, z) for k, z in found if k in marks["fit"]]
    if len({k for k, _ in fit}) < 2:
        raise SystemExit("At least two fit marks must be visible in the photos used.")
    weight = np.array([1 / sum(k == other for other, _ in fit) for k, _ in fit])
    weight /= weight.sum()
    z, goal = np.array([z for _, z in fit]), np.array([true[k] for k, _ in fit])
    a, b = (weight * z).sum(), (weight * goal).sum()
    turn = (weight * np.conj(z - a) * (goal - b)).sum() / (weight * abs(z - a) ** 2).sum()
    move = b - turn * a
    errors = {}
    for k, z in found:
        errors.setdefault(k, []).append(abs(turn * z + move - true[k]))
    checked = [e for k, v in errors.items() if k not in marks["fit"] for e in v]
    report = dict(mark_errors_m={k: round(float(np.mean(v)), 3) for k, v in errors.items()}, metres_per_unit=abs(turn))
    if checked:
        report |= dict(check_sightings=len(checked), check_rms_m=float(np.sqrt(np.mean(np.square(checked)))),
                       check_largest_m=float(max(checked)))
    return np.array([[turn.real, -turn.imag, move.real], [turn.imag, turn.real, move.imag]]), report


def save(solution, report, output, metres_per_pixel, to_map=None):
    picture, centre, metres, seen = mosaic(solution, metres_per_pixel, to_map=to_map)
    height, width = seen.shape
    cv2.imwrite(str(output / "map.png"), picture)
    spec = dict(image=(output / "map.png").resolve().as_posix(), geometry=dict(width_px=width, height_px=height,
                width_m=width * metres, height_m=height * metres, origin="center"), centre_north_east_m=centre.tolist())
    (output / "map.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    report |= dict(covered_m2=float(seen.sum() * metres ** 2), metres_per_pixel=metres)
    (output / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    with (output / "positions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["photo", "seconds", "north_m", "east_m", "height_m", "flow_north_m", "flow_east_m"])
        for i in np.flatnonzero(solution.used):
            v = solution.views[i]
            writer.writerow([v.name, getattr(v, "seconds", ""), *np.round(solution.poses[i, :2], 4),
                             round(solution.height(i), 4), *(np.round(v.position, 4) if v.position is not None else ("", ""))])
    return report


def save_photos(solution, output, to_map=None, size=(640, 360)):
    """Each photo and the matrix from its pixels to pixels of map.png, for tools/retrieval/train_on_ground.py."""
    solution = straighten(solution)
    spec = json.loads((output / "map.json").read_text(encoding="utf-8"))
    g, (north, east) = spec["geometry"], spec["centre_north_east_m"]
    step, (w, h) = g["width_m"] / g["width_px"], size
    index = np.flatnonzero(solution.used)
    tall, wide = solution.views[index[0]].image.shape[:2]
    corners = np.float64([[0, 0], [wide - 1, 0], [wide - 1, tall - 1], [0, tall - 1]])
    images, matrices = [], []
    for i in index:
        ne = solution.ground(i, corners)
        if to_map is not None:
            ne = ne @ to_map[:, :2].T + to_map[:, 2]
        spots = np.column_stack([(ne[:, 1] - east + g["width_m"] / 2) / step, (north + g["height_m"] / 2 - ne[:, 0]) / step]) - .5
        images.append(cv2.resize(solution.views[i].image, size, interpolation=cv2.INTER_AREA))
        matrices.append(cv2.getPerspectiveTransform(np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]), np.float32(spots)))
    np.savez(output / "photos.npz", image=np.stack(images), H=np.stack(matrices),
             seconds=np.array([getattr(solution.views[i], "seconds", np.nan) for i in index]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", type=Path, help="recording folder, or a video file")
    p.add_argument("--output", type=Path, required=True, help="new folder")
    p.add_argument("--calibration", type=Path)
    p.add_argument("--hfov-deg", type=float, default=66.)
    p.add_argument("--camera-yaw-deg", type=float, help="how far the camera is turned clockwise; 180 if it was mounted backwards. "
                   "This and the next ones are taken from the recording if the app stored them")
    p.add_argument("--stabilised", action=argparse.BooleanOptionalAction, help="the gimbal keeps the camera level")
    p.add_argument("--max-range-m", type=float, default=2.)
    p.add_argument("--camera-frd", type=float, nargs=3, metavar=("F", "R", "D"),
                   help="camera position from the Pixhawk in metres: forward, right, down. An error in the height "
                        "difference between camera and range sensor gives the map the wrong size")
    p.add_argument("--range-frd", type=float, nargs=3, metavar=("F", "R", "D"))
    p.add_argument("--start-s", type=float, default=0.)
    p.add_argument("--end-s", type=float, default=math.inf)
    p.add_argument("--spacing", type=float, default=.2, help="distance between photos, as a share of the height")
    p.add_argument("--metres-per-pixel", type=float, default=.004)
    p.add_argument("--solve-lens", action="store_true", help="also solve the lens, for an uncalibrated camera")
    p.add_argument("--known-lens", action="store_true", help="for a video: trust --hfov-deg instead of solving the lens")
    p.add_argument("--marks", type=Path, help="measured marks, for a video")
    p.add_argument("--photos-per-s", type=float, default=4., help="for a video")
    p.add_argument("--include-disarmed", action="store_true")
    p.add_argument("--save-photos", action="store_true", help="also save the placed photos, to train the network on this ground")
    a = p.parse_args()
    a.output.mkdir(parents=True)
    began = time.perf_counter()
    say, to_map = lambda x: print(x, flush=True), None
    if a.session.is_file():
        marks = json.loads(a.marks.read_text(encoding="utf-8")) if a.marks else None
        views, camera, scale = video_frames(a.session, a.start_s, a.end_s, a.photos_per_s,
                                            [m["seconds"] for m in marks["seen"]] if marks else ())
        config = MapperConfig(points=2500, min_ratio=.35, kept_points=30, tilt_sigma=math.radians(15), yaw_sigma=20.,
                              height_sigma=.7, solve_lens=True)
        if a.known_lens:
            camera[[0, 1], [0, 1]] = views[0].image.shape[1] / 2 / math.tan(math.radians(a.hfov_deg / 2))
            config = replace(config, min_ratio=.3, min_inliers=15, tilt_sigma=math.radians(8), solve_lens=False)
        solution, _, report = build(views, camera, config, known_pose=False, say=say)
        if not .5 < report["focal_change"] < 2:
            raise SystemExit("The lens could not be solved from this video, so the map would be wrong. Give the camera's "
                             "horizontal angle of view with --hfov-deg and add --known-lens.")
        if marks:
            to_map, errors = fit_marks(solution, marks, scale)
            report |= errors
        else:
            report["warning_size"] = "No marks were given: the shape is right, but lengths are not in metres."
    else:
        mounting = recorded_mounting(a.session) | {k: v for k in ("camera_yaw_deg", "stabilised", "camera_frd", "range_frd")
                                                   if (v := getattr(a, k)) is not None}
        print("Camera mounting:", mounting or "not recorded, so taken as facing forward and fixed", flush=True)
        options = PipelineConfig(a.calibration, a.hfov_deg, max_range_m=a.max_range_m,
                                 **{k: tuple(v) if isinstance(v, list) else v for k, v in mounting.items()})
        views, camera, replayed = keyframes(a.session, options, a.start_s, a.end_s, a.spacing,
                                            include_disarmed=a.include_disarmed)
        solution, _, report = build(views, camera, MapperConfig(solve_lens=a.solve_lens), say=say)
        report |= replayed
    report |= dict(source=a.session.name, seconds=time.perf_counter() - began)
    save(solution, report, a.output, a.metres_per_pixel, to_map)
    if a.save_photos:
        save_photos(solution, a.output, to_map)
    print({k: report[k] for k in ("mark_errors_m", "check_rms_m", "check_largest_m") if k in report})
    print("Saved", a.output.resolve(), f"{report['covered_m2']:.1f} m2 in {report['seconds']:.0f} s")


if __name__ == "__main__":
    main()
