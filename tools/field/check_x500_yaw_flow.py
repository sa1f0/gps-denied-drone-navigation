"""Compare frame-to-frame image rotation with recorded Pixhawk yaw offline."""

import argparse
from collections import Counter
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import statistics
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from localnav.dataset import finite
from localnav.grid_validation import transform
from localnav.yaw_capture import IMU_STREAMS, IMU_FIELDS
from tools.grid.track_grid_motion import ImageMotion


FIELDS = ("seconds", "sequence", "mode", "armed", "status", "host_interval_ms", "sensor_interval_ms",
          "yaw_deg", "yaw_age_ms", "yaw_delta_deg", "body_z_rate_deg_s", "imu_stream", "imu_zgyro_raw",
          "image_rotation_deg", "yaw_comparison_error_deg", "image_shift_x_px", "image_shift_y_px",
          "inliers", "coverage")


def fresh_sample(telemetry, name):
    sample = telemetry.get(name, {})
    age = sample.get("age_ms")
    return sample if finite(age) and 0 <= age <= 250 and not sample.get("stale") else {}


def wrap_degrees(angle):
    return (angle + 180) % 360 - 180


def warp_motion(homography, width, height):
    center = np.array([(width - 1) / 2, (height - 1) / 2])
    # Sample the local warp around image center to separate rotation from image translation.
    probes = center + np.array([[0, 0], [1, 0], [0, 1]])
    warped = transform(probes, np.asarray(homography))
    dx, dy = warped[1:] - warped[0]
    jacobian = np.column_stack((dx, dy))
    if not np.isfinite(warped).all() or np.linalg.det(jacobian) <= 0:
        raise ValueError("Invalid image-center warp")
    angle = math.degrees(math.atan2(dx[1] - dy[0], dx[0] + dy[1]))
    return angle, warped[0] - center


def review(session, output, start, end, fps):
    session, output = session.resolve(), output.resolve()
    if output == session or session in output.parents:
        raise ValueError("Choose an output folder outside the source recording.")
    meta = json.loads((session / "session.json").read_text(encoding="utf-8-sig"))
    zero = meta["host_start_monotonic_ns"]
    if type(zero) is not int:
        raise ValueError("The session has no Pi monotonic start time.")
    cv2.setNumThreads(2)
    cv2.setRNGSeed(781)
    output.mkdir(parents=True, exist_ok=False)
    stats = Counter()
    motion, previous = ImageMotion(), None
    last_bucket = None
    turn_errors = []
    with (session / "frames.jsonl").open(encoding="utf-8-sig") as frames, \
            (output / "yaw_flow.csv").open("w", newline="", encoding="utf-8") as results:
        writer = csv.DictWriter(results, fieldnames=FIELDS)
        writer.writeheader()
        for line in frames:
            try:
                frame = json.loads(line)
                received = frame["host_received_monotonic_ns"]
                seconds = (received - zero) / 1e9
            except (KeyError, TypeError, ValueError):
                stats["invalid_metadata_lines"] += 1
                motion.previous = previous = None
                continue
            if seconds < start or end is not None and seconds >= end:
                continue
            bucket = math.floor((seconds - start) * fps + 1e-8)
            if bucket == last_bucket:
                continue
            last_bucket = bucket
            image_path = (session / frame["image"]).resolve()
            image = cv2.imread(str(image_path)) if session in image_path.parents and image_path.is_file() else None
            telemetry = frame.get("telemetry", {})
            attitude = fresh_sample(telemetry, "ATTITUDE")
            angles = attitude.get("fields", {})
            yaw = math.degrees(angles["yaw"]) if finite(angles.get("yaw")) else None
            body_rate = math.degrees(angles["yawspeed"]) if finite(angles.get("yawspeed")) else None
            level = all(finite(angles.get(axis)) and abs(math.degrees(angles[axis])) <= 12
                        for axis in ("roll", "pitch"))
            imu_stream, imu_z = None, None
            for name in IMU_STREAMS:
                fields = fresh_sample(telemetry, name).get("fields", {})
                if all(finite(fields.get(key)) for key in IMU_FIELDS):
                    imu_stream, imu_z = name, fields["zgyro"]
                    break
            heartbeat = telemetry.get("HEARTBEAT", {})
            mode = heartbeat.get("fields", {}).get("custom_mode") if not heartbeat.get("stale") else None
            armed = frame.get("armed_at_capture")
            if "armed_at_capture" not in frame and mode is not None:
                armed = bool(heartbeat["fields"].get("base_mode", 0) & 128)
            sensor = frame.get("sensor_timestamp_ns")
            row = dict(seconds=seconds, sequence=frame.get("sequence"), mode=mode, armed=armed, status="start",
                       yaw_deg=yaw, yaw_age_ms=attitude.get("age_ms"), body_z_rate_deg_s=body_rate,
                       imu_stream=imu_stream, imu_zgyro_raw=imu_z)
            stats["selected_frames"] += 1
            stats["frames_with_yaw"] += yaw is not None
            stats["frames_with_imu"] += imu_stream is not None
            stats["frames_with_sensor_timestamp"] += type(sensor) is int
            if image is None:
                stats["missing_images"] += 1
                motion.previous = previous = None
                writer.writerow(row | {"status": "missing_image"})
                continue
            aspect = image.shape[1] / image.shape[0]
            image = cv2.resize(image, (640, round(640 / aspect)), interpolation=cv2.INTER_AREA)
            sample_stamp = attitude.get("received_monotonic_ns")
            if previous:
                host_dt = (received - previous["received"]) / 1e6
                sensor_dt = ((sensor - previous["sensor"]) / 1e6
                             if type(sensor) is int and type(previous["sensor"]) is int else None)
                row.update(host_interval_ms=host_dt, sensor_interval_ms=sensor_dt)
                max_gap = max(250, 2500 / fps)
                if not 0 < host_dt <= max_gap or sensor_dt is not None and not 0 < sensor_dt <= max_gap:
                    motion.previous = previous = None
                    row["status"] = "time_gap"
                    stats["time_gaps"] += 1
                elif image.shape != previous["shape"] or (mode, armed) != previous["state"]:
                    motion.previous = previous = None
                    row["status"] = "state_change"
            measured = motion.update(image)
            if previous:
                stats["pairs_attempted"] += 1
                row.update(status="tracking_rejected", inliers=measured["inliers"], coverage=measured["coverage"])
                if yaw is not None and previous["yaw"] is not None and type(sample_stamp) is int and (
                        type(previous["yaw_stamp"]) is int and sample_stamp > previous["yaw_stamp"]):
                    row["yaw_delta_deg"] = wrap_degrees(yaw - previous["yaw"])
                if measured["tracked"]:
                    try:
                        rotation, shift = warp_motion(measured["incremental_homography"], image.shape[1], image.shape[0])
                    except ValueError:
                        row["status"] = "invalid_center_warp"
                    else:
                        stats["pairs_tracked"] += 1
                        row.update(status="tracked", image_rotation_deg=rotation,
                                   image_shift_x_px=shift[0], image_shift_y_px=shift[1])
                        delta = row.get("yaw_delta_deg")
                        if delta is not None and level and previous["level"]:
                            # For a rigid downward camera, positive body yaw rotates the ground image in the opposite direction.
                            error = wrap_degrees(rotation + delta)
                            row["yaw_comparison_error_deg"] = error
                            stats["near_level_yaw_pairs"] += 1
                            if abs(delta) >= .5:
                                turn_errors.append(abs(error))
            writer.writerow(row)
            previous = dict(received=received, sensor=sensor, yaw=yaw, yaw_stamp=sample_stamp, level=level,
                            shape=image.shape, state=(mode, armed))
    summary = dict(stats) | dict(session=str(session), interval_start_s=start, interval_end_s=end, sampled_fps=fps,
        yaw_pairs_with_turn=len(turn_errors), median_abs_turn_disagreement_deg=statistics.median(turn_errors) if turn_errors else None,
        time_basis="Pi camera and FC receipt times. Camera sensor timestamps retained for interval checks.",
        comparison="Opposite-sign image rotation and estimated body yaw under a rigid downward-camera assumption.",
        time_alignment_verified=False, ground_truth_verified=False)
    (output / "yaw_flow_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--start-s", type=float, default=0)
    parser.add_argument("--end-s", type=float)
    parser.add_argument("--fps", type=float, default=10)
    args = parser.parse_args()
    if not (finite(args.fps) and 1 <= args.fps <= 30 and finite(args.start_s) and args.start_s >= 0
            and (args.end_s is None or finite(args.end_s) and args.end_s > args.start_s)):
        parser.error("Use 1–30 fps and a positive interval on the recorder clock.")
    output = args.output or ROOT / "output/x500_yaw_review" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    try:
        summary = review(args.session, output, args.start_s, args.end_s, args.fps)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(2, f"Yaw review failed. {error}\n")
    print(f"Saved {output.resolve()}")
    print(f"Sampled frames {summary.get('selected_frames', 0)}. Fresh yaw {summary.get('frames_with_yaw', 0)}. "
          f"Fresh IMU {summary.get('frames_with_imu', 0)}.")
    print(f"Tracked pairs {summary.get('pairs_tracked', 0)}/{summary.get('pairs_attempted', 0)}. "
          f"Comparable turn pairs {summary['yaw_pairs_with_turn']}.")


if __name__ == "__main__":
    main()
