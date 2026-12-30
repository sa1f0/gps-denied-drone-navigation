"""Replay a recorded flight through flow alone and flow with SLAM, exactly as the live program would run it.

SLAM's answers are handed over `--delay` seconds late. With truth.jsonl beside the session (simulated flights),
both are scored against it. Nothing is sent anywhere.

    python tools/flow/slam_replay.py output/flow_hold_.../clean_1/session
"""
import argparse
from collections import Counter
from concurrent.futures import Future
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np

from localnav.dataset import camera_arm_timestamp
from localnav.field_replay import read_rows
from localnav.flow_pipeline import PipelineConfig
from localnav.slam_runtime import FlightMapper, PhotoFeeder, SlamPipeline


def replay(session, *, delay=.15, every=.2, seconds=None, range_scale=1., wrong_every=0, config=None, max_range=3.):
    """Rows of time, flow position, corrected position, valid, and a count of what was done with SLAM's answers."""
    session = Path(session)
    details = (json.loads((session / "session.json").read_text(encoding="utf-8")).get("settings") or {}).get("vision") or {}
    config = config or PipelineConfig(hfov_deg=66., max_range_m=details.get("max_range_m") or max_range,
        camera_frd=tuple(details.get("camera_frd") or (0, 0, .08)), range_frd=tuple(details.get("range_frd") or (0, 0, .195)))
    pipeline, mapper = SlamPipeline(config), FlightMapper(config)

    def submit(*photo):
        future = Future()
        future.set_result(mapper.add(*photo))
        return future

    feeder, job, rows, actions, slam_s = PhotoFeeder(submit, every), None, [], Counter(), []
    telemetry, rng = read_rows(session / "telemetry.jsonl", Counter()), np.random.default_rng(3)
    waiting, begun = next(telemetry, None), None
    for frame in read_rows(session / "frames.jsonl", Counter()):
        stamp = camera_arm_timestamp(frame) / 1e9
        begun = stamp if begun is None else begun
        if seconds and stamp - begun > seconds:
            break
        known_by = frame["host_received_monotonic_ns"] / 1e9 + .06
        while waiting and waiting["received_monotonic_ns"] / 1e9 <= known_by:
            fields = waiting["fields"]
            if waiting["message"] == "DISTANCE_SENSOR":
                fields = fields | dict(current_distance=round(fields["current_distance"] * range_scale))
            pipeline.receive(waiting["message"], fields, waiting["received_monotonic_ns"] / 1e9)
            waiting = next(telemetry, None)
        jpeg = (session / frame["image"]).read_bytes()
        gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        pose = pipeline.orientation(stamp)
        if job and stamp >= job[0] + delay:
            row = job[1].result()
            slam_s.append(row["slam_s"])
            place = np.array([row["north"], row["east"]])
            if wrong_every and len(slam_s) % wrong_every == 0:     # A made-up wrong place, up to 3 m off.
                place += rng.uniform(-3, 3, 2)
            actions[pipeline.corrector.place(job[0], place, row["piece"], row["sigma_m"]) if row["recognised"] else "not_recognised"] += 1
            job = None
        estimate = pipeline.update(stamp, pipeline.rectify(gray), pose)
        rows.append((stamp, *pipeline.raw.position, *estimate.position, estimate.quality >= 0, estimate.sigma_m, pose.height or np.nan))
        if job is None:
            future = feeder.offer(stamp, jpeg, pose, pipeline.raw)
            job = (stamp, future) if future else None
    return np.array(rows, float), dict(actions), mapper, slam_s


def score(rows, truth):
    """Largest, 95% and typical error of flow alone and of flow with SLAM, in metres from the first valid photo."""
    rows = rows[(rows[:, 5] > 0) & (rows[:, 0] <= truth[-1, 0])]
    true = np.column_stack([np.interp(rows[:, 0], truth[:, 0], truth[:, k]) for k in (1, 2)])
    result = {}
    for name, k in (("flow", 1), ("flow and SLAM", 3)):
        error = np.linalg.norm((rows[:, k:k + 2] - rows[0, k:k + 2]) - (true - true[0]), axis=1)
        result[name] = dict(typical=float(np.median(error)), p95=float(np.percentile(error, 95)), largest=float(error.max()),
                            end=float(np.median(error[-20:])))
    return result | dict(path_m=float(np.linalg.norm(np.diff(true[::10], axis=0), axis=1).sum()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", type=Path)
    p.add_argument("--delay", type=float, default=.15, help="seconds before SLAM's answer can be used")
    p.add_argument("--every", type=float, default=.2, help="seconds between SLAM photos")
    p.add_argument("--seconds", type=float)
    p.add_argument("--range-scale", type=float, default=1., help="1.1 makes the height read 10%% high")
    p.add_argument("--wrong-every", type=int, default=0, help="replace every n-th SLAM answer by a wrong place")
    p.add_argument("--map", type=Path, help="folder for the drawn map")
    a = p.parse_args()
    cv2.setNumThreads(2)
    rows, actions, mapper, slam_s = replay(a.session, delay=a.delay, every=a.every, seconds=a.seconds, range_scale=a.range_scale,
                                           wrong_every=a.wrong_every)
    result = dict(session=a.session.as_posix(), photos=len(rows), no_answer=float(1 - rows[:, 5].mean()), slam_answers=actions,
                  slam_ms=float(np.median(slam_s) * 1000) if slam_s else None, keyframes=len(mapper.map.keyframes),
                  pieces=len(np.unique(mapper.map.piece)), map=mapper.map.counts)
    truth = a.session.parent / "truth.jsonl"
    if truth.exists():
        points = np.array([(r["t"], r["n"], r["e"]) for r in map(json.loads, truth.read_text().splitlines())])
        result["error_m"] = score(rows, points)
    if a.map:
        a.map.mkdir(parents=True, exist_ok=True)
        mapper.save(a.map)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
