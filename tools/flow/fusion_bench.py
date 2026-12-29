"""Rendered flight: optical flow alone against flow joined with late map matches.

The camera views are rendered from a sharp ground. The map is a blurred, relit, noisy copy of it.
The real flow, network, SIFT and RANSAC code runs. Matches are handed over `--delay` seconds late,
one at a time, as on the Pi. This is a synthetic check, not a flight result.

    python tools/flow/fusion_bench.py output/fusion_test --encoders weights/onnx_v2_small
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np

from localnav.field_replay import NADIR_TO_BODY
from localnav.flow_pipeline import FlowPipeline, PipelineConfig, Pose
from localnav.flow_fusion import FlowMapFilter
from localnav.fused_runtime import MapMatcher
from localnav.geometry import body_to_ned

METRES, PIXELS, MAP_PIXELS, SIZE = 12., 4096, 1500, (960, 540)


def make_ground(seed):
    """Asphalt-like: broad patches, fine grain and scattered stones."""
    rng = np.random.default_rng(seed)
    image = np.full((PIXELS, PIXELS), 115, np.float32)
    for cells, strength in ((24, 16), (160, 12), (1000, 12), (PIXELS, 10)):
        image += cv2.resize(rng.normal(0, strength, (cells, cells)).astype(np.float32), (PIXELS, PIXELS),
                            interpolation=cv2.INTER_CUBIC)
    for _ in range(int(METRES ** 2 * 120)):
        x, y = rng.integers(0, PIXELS, 2)
        cv2.circle(image, (int(x), int(y)), int(rng.integers(1, 5)), float(rng.integers(40, 215)), -1, cv2.LINE_AA)
    return np.clip(image, 0, 255).astype(np.uint8)


def make_map(ground, folder, encoders, seed):
    """An older, softer photo of the same ground, in other light."""
    rng = np.random.default_rng(seed + 100)
    small = cv2.GaussianBlur(cv2.resize(ground, (MAP_PIXELS, MAP_PIXELS), interpolation=cv2.INTER_AREA), (0, 0), .7)
    light = cv2.resize(rng.uniform(.7, 1.2, (4, 4)).astype(np.float32), small.shape, interpolation=cv2.INTER_CUBIC)
    image = np.clip(small * light * .8 + 40 + rng.normal(0, 4, small.shape), 0, 255).astype(np.uint8)
    cv2.imwrite(str(folder / "map.png"), cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
    spec = dict(image=(folder / "map.png").resolve().as_posix(), geometry=dict(width_px=MAP_PIXELS, height_px=MAP_PIXELS,
                width_m=METRES, height_m=METRES, origin="center"))
    (folder / "map.json").write_text(json.dumps(spec))
    subprocess.run([sys.executable, str(ROOT / "tools/retrieval/build_local_index.py"), "--map", str(folder / "map.json"),
                    "--encoders", str(encoders), "--output", str((folder / "index").resolve()), "--tile-width-m", "3"],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)


def pose_at(t, speed):
    """Two seconds still, then loops of radius 2.5 m."""
    a = max(0., t - 2) * speed / 2.5
    angles = (.04 * math.sin(2.1 * t), .04 * math.sin(1.7 * t), .5 + .3 * math.sin(.3 * t))
    return 2.5 * math.sin(a), 2.5 - 2.5 * math.cos(a) - 2.5, angles


def render(ground, north, east, height, angles, camera):
    metre = METRES / PIXELS
    to_ned = np.array([[0., -metre, (PIXELS / 2 - .5) * metre - north], [metre, 0., -(PIXELS / 2 - .5) * metre - east],
                       [0., 0., height]])
    turn = body_to_ned(*angles) @ NADIR_TO_BODY
    view = cv2.warpPerspective(ground, camera @ turn.T @ to_ned, SIZE, flags=cv2.INTER_AREA)
    return cv2.cvtColor(cv2.GaussianBlur(view, (0, 0), .6), cv2.COLOR_GRAY2BGR)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output", type=Path, help="new folder")
    p.add_argument("--encoders", type=Path, default=Path("weights/onnx_v2_small"))
    p.add_argument("--seconds", type=float, default=70)
    p.add_argument("--speed", type=float, default=.5)
    p.add_argument("--height", type=float, default=1.5)
    p.add_argument("--delay", type=float, default=1.)
    p.add_argument("--height-error", type=float, default=.04, help="share by which the height reads high")
    p.add_argument("--yaw-error", type=float, default=2., help="degrees")
    p.add_argument("--blind", type=float, nargs=2, default=(math.inf, math.inf), help="flow sees nothing between these times")
    p.add_argument("--seed", type=int, default=4)
    a = p.parse_args()
    a.output.mkdir(parents=True)
    cv2.setNumThreads(2)
    ground = make_ground(a.seed)
    make_map(ground, a.output, a.encoders, a.seed)
    config = PipelineConfig(hfov_deg=66.)
    match = MapMatcher(a.output / "map.json", a.output / "index", a.encoders / "drone.onnx", config)
    flow, fusion = FlowPipeline(config), FlowMapFilter()
    rng = np.random.default_rng(a.seed)
    flow.rectify(np.zeros(SIZE[::-1], np.uint8))
    camera, start, pending, rows, matches = flow.lens.full, np.array(pose_at(0, a.speed)[:2]), None, [], []
    for i in range(int(a.seconds * 20)):
        t = i / 20
        north, east, angles = pose_at(t, a.speed)
        image = render(ground, north, east, a.height, angles, camera)
        image = np.clip(image + rng.normal(0, 3, image.shape[:2])[..., None], 0, 255).astype(np.uint8)
        if a.blind[0] <= t < a.blind[1]:
            image[:] = 127
        told = np.array(angles) + [0, 0, math.radians(a.yaw_error)]
        height = a.height * (1 + a.height_error)
        turn = body_to_ned(*told) @ flow.mount
        alone = flow.update(t, flow.rectify(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)), Pose(told, turn, height))
        joined = fusion.flow(alone)
        if pending and t >= pending[0]:
            found, true = pending[1], pending[2]
            if found["found"]:
                found["error_m"] = float(np.hypot(found["north"] - true[0], found["east"] - true[1]))
                found["action"] = fusion.match(found["t"], found["north"], found["east"], found["sigma_m"])
            matches.append(found)
            pending = None
        if pending is None and i:
            jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
            pending = t + a.delay, match(jpeg, height, told, fusion.guess) | dict(t=t), (north, east)
        moved = np.array([north, east]) - start
        place = fusion.map_position
        rows.append([t, *moved, *alone.position, *joined.position, *(place if place is not None else (math.nan,) * 2),
                     north, east, fusion.sigma_m])
    rows = np.array(rows)
    error = {"flow alone": np.hypot(*(rows[:, 3:5] - rows[:, 1:3]).T), "flow and map": np.hypot(*(rows[:, 5:7] - rows[:, 1:3]).T),
             "map position": np.hypot(*(rows[:, 7:9] - rows[:, 9:11]).T)}
    found = [m for m in matches if m["found"]]
    result = dict(settings={k: str(v) for k, v in vars(a).items()}, photos=len(matches), found=len(found),
                  largest_match_error_m=max((m["error_m"] for m in found), default=None), actions=fusion.counts,
                  heading_error_deg=math.degrees(fusion.state[2]), scale_error=float(fusion.state[3]),
                  match_ms=float(np.median([m["match_s"] for m in matches]) * 1000),
                  tiles_checked=float(np.median([m["tiles_checked"] for m in matches])),
                  locked_after_s=next((m["t"] for m in matches if m.get("action") == "locked"), None),
                  errors_m={k: dict(largest=float(np.nanmax(v)), typical=float(np.nanmedian(v)), final=float(v[-1]))
                            for k, v in error.items()})
    np.savetxt(a.output / "track.csv", rows, "%.4f", ",", comments="",
               header="t,true_n,true_e,flow_n,flow_e,joined_n,joined_e,map_n,map_e,true_map_n,true_map_e,sigma")
    (a.output / "matches.json").write_text(json.dumps(matches, indent=1))
    (a.output / "result.json").write_text(json.dumps(result, indent=1))
    print(a.output.name, json.dumps({k: v for k, v in result.items() if k != "settings"}))


if __name__ == "__main__":
    main()
