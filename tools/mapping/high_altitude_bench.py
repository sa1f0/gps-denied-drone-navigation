"""What changes when the drone flies at 30, 60 or 100 m? Drawn pictures with exact truth, not a flight.

The ground is made of aerial pictures laid side by side, with flat-roofed buildings standing on it. The drone flies a
200 m square at 10 m/s, twice, tilting as it speeds up, brakes and turns. Flow and SLAM are the ones used in flight.

    python tools/mapping/high_altitude_bench.py --ground FOLDER_OF_AERIAL_PICTURES --output output/high_altitude
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np

from localnav.field_replay import NADIR_TO_BODY
from localnav.flow_pipeline import PipelineConfig, Pose
from localnav.geometry import body_to_ned
from localnav.slam_map import SlamConfig
from localnav.slam_runtime import CorrectionConfig, FlightMapper, SlamPipeline

SIZE = 640, 360
FOCAL = SIZE[0] / 2 / math.tan(math.radians(33))
CAMERA = np.array([[FOCAL, 0, (SIZE[0] - 1) / 2], [0, FOCAL, (SIZE[1] - 1) / 2], [0, 0, 1.]])
M_PER_PIXEL, SIDE_M, SPEED, RATE = .15, 200., 10., 10

CASES = {
    "perfect sensors, flat ground": dict(),
    "height 5% wrong": dict(height=1.05),
    "tilt 1 degree wrong": dict(tilt=1.),
    "heading 3 degrees wrong": dict(heading=3.),
    "buildings, 5 to 20 m high": dict(buildings=.2),
    "all of them": dict(height=1.05, tilt=1., heading=3., buildings=.2),
}


def make_ground(folder, seed=1):
    rng = np.random.default_rng(seed)
    paths = sorted(Path(folder).rglob("*.jpg"))
    piece, across = 512, 6
    rows = []
    for _ in range(across):
        rows.append(np.hstack([cv2.resize(cv2.imread(str(paths[i]), 0), (piece, piece)) for i in rng.choice(len(paths), across, replace=False)]))
    return np.vstack(rows)


def view(layers, position, height, rotation):
    """`layers`: (picture, mask, height above ground). Higher roofs are drawn over lower ones."""
    half = layers[0][0].shape[0] / 2
    image = None
    for ground, mask, up in layers:
        to_ned = np.array([[0, -M_PER_PIXEL, half * M_PER_PIXEL - position[0]], [M_PER_PIXEL, 0, -half * M_PER_PIXEL - position[1]], [0, 0, height - up]])
        H = CAMERA @ rotation.T @ to_ned
        drawn = cv2.warpPerspective(ground, H, SIZE, flags=cv2.INTER_LINEAR)
        if image is None:
            image = drawn
        else:
            image = np.where(cv2.warpPerspective(mask, H, SIZE, flags=cv2.INTER_NEAREST) > 0, drawn, image)
    return image


def route(seconds):
    """Position, course and tilt on a square with rounded speed changes. The drone faces the way it flies."""
    corners = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], float) * SIDE_M - SIDE_M / 2
    leg = SIDE_M / SPEED + 2                      # Half a cosine to speed up and to brake, 2 s each.
    turn = 3.
    n, t = divmod(seconds, leg + turn)
    a, b = corners[int(n) % 4], corners[(int(n) + 1) % 4]
    course = [0, math.pi / 2, math.pi, -math.pi / 2]
    if t >= leg:
        x = (t - leg) / turn
        return b, course[int(n) % 4] + math.pi / 2 * (x - math.sin(2 * math.pi * x) / (2 * math.pi)), 0.
    if t < 2:
        way, push = SPEED * (t / 2 - math.sin(math.pi * t / 2) / math.pi), math.sin(math.pi * t / 2)
    elif t > leg - 2:
        r = leg - t
        way, push = SIDE_M - SPEED * (r / 2 - math.sin(math.pi * r / 2) / math.pi), -math.sin(math.pi * r / 2)
    else:
        way, push = SPEED * (t - 1), 0.
    pitch = -math.radians(6) * (1 if 1 < t < leg - 1 else .5) - push * math.atan(SPEED / 2 * math.pi / 2 / 9.81) * .8
    return a + (b - a) * way / SIDE_M, course[int(n) % 4], pitch


def fly(job):
    folder, height, name, tuned, laps, slam = job
    cv2.setNumThreads(1)
    case, rng = CASES[name], np.random.default_rng(7)
    ground = make_ground(folder)
    layers = [(ground, None, 0.)]
    if case.get("buildings"):
        n, count = ground.shape[0], 0
        masks = [np.zeros_like(ground) for _ in range(4)]
        while count < case["buildings"] * n * n:
            w, d = rng.integers(60, 200, 2)
            x, y = rng.integers(0, n - 200, 2)
            masks[rng.integers(4)][y:y + d, x:x + w] = 1
            count += w * d
        layers += [(ground, m, up) for m, up in zip(masks, (5., 10., 15., 20.))]
    config = PipelineConfig(hfov_deg=66., constant_height_m=height)
    correction = CorrectionConfig(slew_m_s=2., small_m=.03 * height, repeat_m=.03 * height, plausible_m=.05 * height) if tuned else None
    pipeline, mapper = SlamPipeline(config, correction), FlightMapper(config, slam)
    total = laps * 4 * (SIDE_M / SPEED + 5)
    rows, answers, waiting, moved_from = [], dict(recognised=0, asked=0), None, None
    for i in range(int(total * RATE)):
        t = i / RATE
        position, course, pitch = route(t)
        rotation = body_to_ned(0, pitch, course) @ NADIR_TO_BODY
        noisy = view(layers, position, height, rotation).astype(np.int16) + rng.normal(0, 2.5, SIZE[::-1]).astype(np.int16)
        photo = np.uint8(np.clip(noisy, 0, 255))
        off = math.radians(case.get("tilt", 0))
        pose = Pose(np.array([0, pitch, course]), body_to_ned(off, pitch + off, course + math.radians(case.get("heading", 0))) @ NADIR_TO_BODY,
                    height * case.get("height", 1.))
        gray = pipeline.rectify(photo)
        if tuned:
            pipeline.flow.config = replace(pipeline.flow.config, max_speed_m_s=30.)
        if waiting and t >= waiting[0] + .2:
            when, row = waiting
            answers["asked"] += 1
            if row["recognised"]:
                answers["recognised"] += 1
                pipeline.corrector.place(when, [row["north"], row["east"]], row["piece"], row["sigma_m"])
            waiting = None
        estimate = pipeline.update(t, gray, pose)
        raw = pipeline.raw
        rows.append((t, *position, *raw.position, *estimate.position, raw.quality >= 0))
        if waiting is None and i % 4 == 0 and raw.quality >= 0:
            step = None if moved_from is None else raw.position - moved_from
            waiting = t, mapper.add(t, cv2.imencode(".jpg", photo)[1].tobytes(), pose.height, pose.rotation, step)
            moved_from = raw.position.copy()
    rows = np.array(rows, float)
    first = int(np.argmax(rows[:, 7]))
    true = rows[:, 1:3] - rows[first, 1:3]
    result = dict(height_m=height, case=name, tuned=tuned, answered=float(rows[:, 7].mean()), path_m=4 * laps * SIDE_M,
                  **answers, corrections=dict(pipeline.corrector.counts), map=dict(mapper.map.counts), pieces=int(len(np.unique(mapper.map.piece))))
    for label, k in (("flow", 3), ("slam", 5)):
        error = np.linalg.norm(rows[:, k:k + 2] - rows[first, k:k + 2] - true, axis=1)[first:]
        result[label] = dict(typical=float(np.median(error)), largest=float(error.max()), end=float(error[-1]))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ground", type=Path, required=True, help="folder with aerial pictures (.jpg)")
    p.add_argument("--heights", type=float, nargs="+", default=[30., 60., 100.])
    p.add_argument("--cases", type=int, nargs="+", default=list(range(len(CASES))), help="numbers of the cases, from 0")
    p.add_argument("--laps", type=int, default=2)
    p.add_argument("--as-flown-low", action="store_true", help="keep the limits meant for flying at 1 to 2 m")
    p.add_argument("--heading-sigma", type=float, help="degrees; how far SLAM trusts the Pixhawk's heading")
    p.add_argument("--height-sigma", type=float, help="share; how far SLAM trusts the height")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    slam = SlamConfig(**{k: v for k, v in (('heading_sigma', a.heading_sigma and math.radians(a.heading_sigma)), ("height_sigma", a.height_sigma)) if v})
    jobs = [(a.ground, h, list(CASES)[c], not a.as_flown_low, a.laps, slam) for c in a.cases for h in a.heights]
    results = []
    with ProcessPoolExecutor(a.jobs) as pool:
        for r in pool.map(fly, jobs):
            results.append(r)
            print(f"{r['height_m']:4.0f} m  {r['case']:30s} flow {r['flow']['typical']:6.2f} {r['flow']['largest']:6.2f} {r['flow']['end']:6.2f}   "
                  f"with SLAM {r['slam']['typical']:6.2f} {r['slam']['largest']:6.2f} {r['slam']['end']:6.2f}   answered {r['answered']:.0%}, "
                  f"recognised {r['recognised']}/{r['asked']}, pieces {r['pieces']}, {r['corrections']}", flush=True)
            (a.output / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
