"""Replay a recorded session through the mapless motion estimator and score it.

Only images, attitude, rangefinder and raw pressure reach the estimator. Printed
targets are used for scoring and are hidden from it.
"""
import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from localnav.dataset import camera_arm_timestamp
from localnav.field_replay import armed_frame, read_rows
from localnav.flow_odometry import LOST, WAITING
from localnav.flow_pipeline import FlowPipeline, PipelineConfig, recorded_mounting
from localnav.ground_targets import camera_pose, load_layout, target_mask

LIMIT_M, MIN_PATH_M, MIN_TRACKED, ALIGN_S = .5, 7.5, .95, 1.


@dataclass(frozen=True)
class Options:
    calibration: Path | None = None
    layout: Path | None = None
    hfov_deg: float = 66.
    camera_yaw_deg: float = 0.
    stabilised: bool = False
    constant_height_m: float | None = None
    max_range_m: float = 2.
    use_pressure: bool = False
    attitude_delay_ms: float = 0.
    wait_ms: float = 100.
    start_s: float = 0.
    end_s: float = math.inf
    include_disarmed: bool = False
    show_targets: bool = False
    camera_frd: tuple = (0., 0., 0.)
    range_frd: tuple = (0., 0., 0.)


def yaw_of(rotation):
    """Heading of the top of the image."""
    return math.atan2(-rotation[1, 1], -rotation[0, 1])


def replay(session, options):
    session = Path(session).resolve()
    zero = json.loads((session / "session.json").read_text(encoding="utf-8-sig"))["host_start_monotonic_ns"]
    layout = load_layout(options.layout) if options.layout else None
    skipped = Counter()
    telemetry = read_rows(session / "telemetry.jsonl", skipped)
    waiting = next(telemetry, None)
    pipeline = FlowPipeline(PipelineConfig(options.calibration, options.hfov_deg, options.camera_yaw_deg,
        options.stabilised, options.max_range_m, options.constant_height_m, options.attitude_delay_ms,
        options.camera_frd, options.range_frd, use_pressure=options.use_pressure))
    lens = None
    rows = []

    def receive(message):
        if isinstance(message.get("fields"), dict):
            pipeline.receive(message.get("message"), message["fields"], (message["received_monotonic_ns"] - zero) / 1e9)

    for frame in read_rows(session / "frames.jsonl", skipped):
        if type(frame.get("host_received_monotonic_ns")) is not int:
            skipped["frames_without_time"] += 1
            continue
        stamp = camera_arm_timestamp(frame | {"sensor_timestamp_ns": frame.get("sensor_timestamp_ns")})
        seconds = (stamp - zero) / 1e9
        # As in a live run: everything up to the image's arrival, then wait briefly for attitude.
        arrived = (frame["host_received_monotonic_ns"] - zero) / 1e9
        while waiting is not None:
            received = waiting.get("received_monotonic_ns")
            if type(received) is int:
                received = (received - zero) / 1e9
                if received > arrived and (pipeline.ready(seconds) or received > arrived + options.wait_ms / 1000):
                    break
                receive(waiting)
            waiting = next(telemetry, None)
        if not options.start_s <= seconds <= options.end_s or not options.include_disarmed and not armed_frame(frame):
            continue
        path = (session / frame.get("image", "")).resolve()
        image = None
        if session in path.parents and path.is_file():
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            skipped["missing_images"] += 1
            continue
        image = pipeline.rectify(image)
        lens = pipeline.lens
        pose = pipeline.orientation(seconds)
        rotation, height = pose.rotation, pose.height
        truth = camera_pose(image, layout, lens.full, rotation) if layout and rotation is not None else None
        mask = None
        if truth and not options.show_targets:
            mask = cv2.resize(target_mask(lens.size, truth, layout, lens.full), lens.small_size,
                              interpolation=cv2.INTER_NEAREST)
        begun = perf_counter()
        estimate = pipeline.update(seconds, image, pose, mask)
        rows.append(dict(seconds=seconds, sequence=frame.get("sequence"), state=estimate.state, quality=estimate.quality,
            reason=estimate.reason, north_m=float(estimate.position[0]), east_m=float(estimate.position[1]),
            north_m_s=float(estimate.velocity[0]), east_m_s=float(estimate.velocity[1]), sigma_m=estimate.sigma_m,
            resets=estimate.reset_count, keyframe=estimate.keyframe, height_m=height,
            camera_yaw=yaw_of(rotation) if rotation is not None else None, processing_ms=(perf_counter() - begun) * 1000,
            truth_forward_m=float(truth["position"][0]) if truth else None,
            truth_right_m=float(truth["position"][1]) if truth else None,
            truth_height_m=truth["height"] if truth else None, truth_yaw=yaw_of(truth["rotation"]) if truth else None,
            truth_targets=truth["targets"] if truth else 0))
    if not rows:
        raise ValueError("No usable frames in this interval. Try --include-disarmed for a bench recording.")
    return rows, dict(skipped)


def score(rows):
    """Compare with the targets, lining the two up using only the first second."""
    begun = next((i for i, r in enumerate(rows) if r["quality"] >= 0), None)
    if begun is None:
        return None
    rows = rows[begun:]
    seen = [r for r in rows if r["truth_forward_m"] is not None]
    usable = [r for r in seen if r["quality"] >= 0]
    if not usable:
        return None
    first = [r for r in usable if r["seconds"] <= usable[0]["seconds"] + ALIGN_S]
    turn = [r["camera_yaw"] - r["truth_yaw"] for r in first]
    bearing = math.atan2(np.mean(np.sin(turn)), np.mean(np.cos(turn)))
    c, s = math.cos(bearing), math.sin(bearing)
    estimated = np.array([[r["north_m"], r["east_m"]] for r in usable]) @ np.array([[c, -s], [s, c]])
    truth = np.array([[r["truth_forward_m"], r["truth_right_m"]] for r in usable])
    estimated += (truth[:len(first)] - estimated[:len(first)]).mean(axis=0)
    errors = np.linalg.norm(estimated - truth, axis=1)
    length = float(np.ptp(truth[:, 0]))
    tracked = float(np.mean([r["quality"] >= 0 for r in rows]))
    result = dict(sightings=len(seen), sightings_without_estimate=len(seen) - len(usable), path_length_m=length,
        max_error_m=float(errors.max()), p95_error_m=float(np.percentile(errors, 95)),
        final_error_m=float(errors[-1]), tracked_share=tracked, path_bearing_deg=math.degrees(bearing) % 360)
    pairs = [(r["height_m"], r["truth_height_m"]) for r in usable if r.get("truth_height_m") and r.get("height_m")]
    if pairs:
        result["median_height_ratio"] = float(np.median([a / b for a, b in pairs]))
    result["passed"] = bool(errors.max() <= LIMIT_M and tracked >= MIN_TRACKED and length >= MIN_PATH_M)
    return result


def coverage(rows):
    longest = 0.
    begun = None
    for row in rows:
        if row["quality"] >= 0:
            begun = row["seconds"] if begun is None else begun
            longest = max(longest, row["seconds"] - begun)
        else:
            begun = None
    ready = [r for r in rows if r["height_m"] is not None and r["height_m"] >= .25]
    return dict(frames=len(rows), frames_with_height=len(ready), measured=sum(r["quality"] >= 0 for r in rows),
        measured_share_with_height=float(np.mean([r["quality"] >= 0 for r in ready])) if ready else 0.,
        longest_measured_s=longest, resets=rows[-1]["resets"], lost_frames=sum(r["state"] == LOST for r in rows),
        waiting_frames=sum(r["state"] == WAITING for r in rows), reasons=dict(Counter(r["reason"] for r in rows)),
        processing_ms_p50=float(np.percentile([r["processing_ms"] for r in rows], 50)),
        processing_ms_p95=float(np.percentile([r["processing_ms"] for r in rows], 95)))


def run(session, options, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows, skipped = replay(session, options)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(options).items() if v != math.inf}
    summary = dict(session=str(Path(session).resolve()), settings=settings, skipped=skipped, coverage=coverage(rows),
        score=score(rows), limits=dict(max_error_m=LIMIT_M, min_path_m=MIN_PATH_M, min_tracked_share=MIN_TRACKED),
        notes=["Heading and start are aligned on the first second of sightings. Later drift counts as error.",
               "Target positions use the recorded tilt. A tilt error of 1 degree is about 2.6 cm at 1.5 m.",
               "Processing times are for this computer, not the Pi."])
    with (output / "trajectory.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--layout", type=Path, help="layout.json with the measured target positions")
    parser.add_argument("--hfov-deg", type=float, default=66.)
    parser.add_argument("--camera-yaw-deg", type=float, help="This and the next ones are taken from the recording if the app stored them")
    parser.add_argument("--stabilised", action=argparse.BooleanOptionalAction, help="The gimbal keeps the camera level")
    parser.add_argument("--constant-height-m", type=float)
    parser.add_argument("--max-range-m", type=float, default=2.)
    parser.add_argument("--use-pressure", action="store_true", help="height from air pressure and the rangefinder together")
    parser.add_argument("--attitude-delay-ms", type=float, default=0.)
    parser.add_argument("--wait-ms", type=float, default=100.)
    parser.add_argument("--start-s", type=float, default=0.)
    parser.add_argument("--end-s", type=float, default=math.inf)
    parser.add_argument("--include-disarmed", action="store_true")
    parser.add_argument("--camera-frd", type=float, nargs=3, metavar=("F", "R", "D"),
                        help="Camera position from the Pixhawk in metres: forward, right, down")
    parser.add_argument("--range-frd", type=float, nargs=3, metavar=("F", "R", "D"))
    parser.add_argument("--show-targets", action="store_true", help="Let the estimator see the targets")
    args = vars(parser.parse_args())
    session, output = args.pop("session"), args.pop("output")
    output = output or Path("output") / f"flow_bench_{datetime.now():%Y%m%d_%H%M%S}"
    args = recorded_mounting(session) | {k: v for k, v in args.items() if v is not None}
    summary = run(session, Options(**args), output)
    print(json.dumps(dict(coverage=summary["coverage"], score=summary["score"]), indent=2))
    print("Saved", output.resolve())


if __name__ == "__main__":
    main()
