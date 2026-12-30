"""Does the map still work after the place has changed? Rendered pictures with exact truth.

The floor is mapped once. Then its light, shadows and objects change, and single photos must be placed on the
old map with no hint of where they were taken. A wrong place counts separately from no place.

    python tools/mapping/change_bench.py
    python tools/mapping/change_bench.py --ground map.png --metres-per-pixel 0.004
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np

from localnav.slam_map import Place, plane
from localnav.slam_tracker import SlamTracker
from slam_bench import CAMERA, PIXELS_PER_M, from_photo, make_floor, pose, view

CHANGES = ("nothing", "half the light", "low sun", "hard shadows", "leaves on 10%", "leaves on 30%", "leaves on 50%", "wet patches",
           "shadows and 30% leaves")


def changed(floor, change, rng):
    n, image = len(floor), floor.astype(np.float32)
    if change == "half the light":
        image = image * .5
    if change == "low sun":           # Light from the side: grain casts tiny shadows, so fine detail looks different.
        soft = cv2.GaussianBlur(image, (0, 0), 1.2)
        image = image * .85 + 2.2 * (np.roll(soft, 2, 1) - np.roll(soft, -2, 1))
        image *= np.linspace(.75, 1.2, n, dtype=np.float32)
    if "shadows" in change:           # Bars such as branches, a railing or the drone's own shadow.
        mask = np.ones((n, n), np.float32)
        for _ in range(26):
            a, b = rng.integers(0, n, (2, 2))
            cv2.line(mask, tuple(map(int, a)), tuple(map(int, b)), .45, int(rng.integers(.06 * PIXELS_PER_M, .4 * PIXELS_PER_M)))
        image *= cv2.GaussianBlur(mask, (0, 0), 3)
    if "leaves" in change:
        wanted, covered = int(change.split("%")[0].split()[-1]) / 100, np.zeros((n, n), np.uint8)
        while covered.mean() < wanted:
            for x, y in rng.integers(0, n, (150, 2)):
                size = tuple(int(v) for v in rng.integers(.02 * PIXELS_PER_M, .08 * PIXELS_PER_M, 2))
                angle, shade = float(rng.uniform(0, 180)), float(rng.uniform(40, 190))
                cv2.ellipse(image, (int(x), int(y)), size, angle, 0, 360, shade, -1, cv2.LINE_AA)
                cv2.ellipse(covered, (int(x), int(y)), size, angle, 0, 360, 1, -1)
    if change == "wet patches":
        blot = cv2.resize(rng.normal(0, 1, (14, 14)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
        image = np.where(blot > .1, 30 + .55 * image, image)
    return np.clip(image, 0, 255).astype(np.uint8)


def trial(job):
    seed, ground, metres, photos = job
    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    floor = from_photo(ground, metres, seed) if ground else make_floor(seed)
    look = lambda f, p: np.clip(view(f, *p) + rng.normal(0, 3, (360, 640)), 0, 255).astype(np.uint8)
    tracker = SlamTracker(CAMERA, height_m=1.2, steady=True)
    for i in range(110):
        tracker.update(i / 10, look(floor, pose(i * .1, seed)))
    world, first = tracker.map, pose(0, seed)
    world.config = replace(world.config, max_keyframes=len(world.keyframes))   # The old map is only read from now on.
    result = {}
    for change in CHANGES:
        other, counts = changed(floor, change, rng), dict(right=0, wrong=0, none=0, errors=[])
        for _ in range(photos):
            north, east, height, yaw = pose(rng.uniform(0, 11), seed)
            north, east, yaw = north + rng.uniform(-.2, .2), east + rng.uniform(-.2, .2), yaw + rng.uniform(-.6, .6)
            world.last, world.lost_for = Place("lost"), 0
            place = world.add(look(other, (north, east, height, yaw)), plane(CAMERA, 1.2))
            if not place.known:
                counts["none"] += 1
                continue
            step = complex(north - first[0], east - first[1]) * complex(math.cos(first[3]), -math.sin(first[3]))
            miss = abs(place.b * height_ratio(first) - step)
            counts["right" if miss < .25 else "wrong"] += 1
            counts["errors"].append(miss)
        result[change] = counts
    return result


def height_ratio(first):
    """The map takes the first picture's height as 1.2 m."""
    return first[2] / 1.2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ground", type=Path)
    p.add_argument("--metres-per-pixel", type=float, default=.004)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--photos", type=int, default=30)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(trial, [(s, a.ground, a.metres_per_pixel, a.photos) for s in a.seeds]))
    print(f"{'change':26s}right  wrong  no place  typical error")
    for change in CHANGES:
        r = [row[change] for row in rows]
        total = sum(x["right"] + x["wrong"] + x["none"] for x in r)
        errors = sum((x["errors"] for x in r), [])
        print(f"{change:26s}{sum(x['right'] for x in r) / total:4.0%}  {sum(x['wrong'] for x in r) / total:5.0%}  "
              f"{sum(x['none'] for x in r) / total:8.0%}  {np.median(errors) if errors else math.nan:.3f} m")
    if a.output:
        a.output.mkdir(parents=True, exist_ok=False)
        (a.output / "result.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
