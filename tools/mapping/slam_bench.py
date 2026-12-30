"""How fast can the camera move before SLAM loses its place? Rendered pictures with exact truth.

A camera is swept over made-up ground at walking height, further out each time and back over its own path.
Motion blur is drawn by averaging the views during the exposure. This is a simulation, not a flight.

    python tools/mapping/slam_bench.py --speeds 0.5 1 2 --exposure-ms 2 10 --output output/slam_bench
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np

from localnav.live_map import LiveMap
from localnav.slam_tracker import SlamTracker

SIZE, PIXELS_PER_M, EXTENT_M = (640, 360), 350, 9.
FOCAL = SIZE[0] / 2 / math.tan(math.radians(33))
CAMERA = np.array([[FOCAL, 0, (SIZE[0] - 1) / 2], [0, FOCAL, (SIZE[1] - 1) / 2], [0, 0, 1.]])


def make_floor(seed):
    """Tiles with grain and speckles, much like paving: the pattern repeats, only the details differ."""
    rng, n = np.random.default_rng(seed), int(EXTENT_M * PIXELS_PER_M)
    image = np.full((n, n), 150, np.float32)
    for cells, strength in ((15, 10), (120, 3), (900, 3)):
        image += cv2.resize(rng.normal(0, strength, (cells, cells)).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
    for x, y in rng.integers(0, n, (int(EXTENT_M ** 2 * 40), 2)):
        cv2.circle(image, (int(x), int(y)), int(rng.integers(1, 6)), float(rng.integers(130, 172)), -1, cv2.LINE_AA)
    tile = int(.3 * PIXELS_PER_M)
    for at in range(0, n, tile):
        image[at:at + 3], image[:, at:at + 3] = 128, 128
    return np.clip(image, 0, 255).astype(np.uint8)


def view(floor, north, east, height, yaw, tilt=0.):
    half = floor.shape[0] / 2
    c, s = math.cos(yaw), math.sin(yaw)
    turn = np.array([[-s, -c, 0], [c, -s, 0], [0, 0, 1.]])     # Picture right, down and forward in north, east, down.
    c, s = math.cos(tilt), math.sin(tilt)
    turn = turn @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])  # The picture's top leans forward or back.
    to_ned = np.array([[0, -1 / PIXELS_PER_M, half / PIXELS_PER_M - north], [1 / PIXELS_PER_M, 0, -half / PIXELS_PER_M - east], [0, 0, height]])
    return cv2.warpPerspective(floor, CAMERA @ turn.T @ to_ned, SIZE, flags=cv2.INTER_AREA)


def pose(way, rng_phase):
    """A hand-like sweep. `way` is metres travelled: loops that grow, then shrink, with a little turn and bob."""
    angle, radius = way / 1.1, .5 + 1.1 * abs(math.sin(way / 9))
    return (radius * math.sin(angle), radius * math.cos(angle), 1.2 + .08 * math.sin(way + rng_phase), .25 * math.sin(way / 2 + rng_phase))


def from_photo(path, metres_per_pixel, seed):
    """Real ground from a finished map: a square of it, turned a quarter further for each seed."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    scale, n = metres_per_pixel * PIXELS_PER_M, int(EXTENT_M * PIXELS_PER_M)
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    # Mirror it outwards, so a narrow map is still wide enough.
    more = [max(0, n - s) for s in image.shape]
    image = np.pad(image, [(m // 2, m - m // 2) for m in more], mode="reflect")
    top, left = [(s - n) // 2 for s in image.shape]
    return np.ascontiguousarray(np.rot90(image[top:top + n, left:left + n], seed))


class Debris:
    """Leaves and grit blown outwards from under the drone. They move, the floor doesn't."""

    def __init__(self, share, rng):
        self.rng, self.size = rng, rng.uniform(4, 13, (int(share * SIZE[0] * SIZE[1] / 200), 2))
        self.at = rng.uniform([0, 0], SIZE, (len(self.size), 2))
        self.shade, self.angle = rng.uniform(60, 200, len(self.size)), rng.uniform(0, 180, len(self.size))
        self.speed = rng.uniform(.5, 2.5, len(self.size))        # Metres a second over the ground.

    def draw(self, image, seconds):
        out = self.at - np.array(SIZE) / 2
        far = np.linalg.norm(out, axis=1, keepdims=True) + 1
        self.at += out / far * self.speed[:, None] * seconds * FOCAL / 1.2 + self.rng.normal(0, 2, self.at.shape)
        gone = ((self.at < 0) | (self.at > SIZE)).any(1)
        self.at[gone] = np.array(SIZE) / 2 + self.rng.normal(0, 90, (gone.sum(), 2))
        for (x, y), size, shade, angle in zip(self.at, self.size, self.shade, self.angle):
            cv2.ellipse(image, (int(x), int(y)), (int(size[0]), int(size[1])), angle, 0, 360, float(shade), -1, cv2.LINE_AA)
        return image


def trial(job):
    kind, seed, speed, exposure, seconds, fps, map_fps, ground, metres, tilt, debris = job
    cv2.setNumThreads(1)
    floor, noise = from_photo(ground, metres, seed) if ground else make_floor(seed), np.random.default_rng(seed + 50)
    tracker = SlamTracker(CAMERA, height_m=1.2, steady=True, every_s=1 / map_fps - .004) if kind == "new" else LiveMap()
    places, truth, last, gone, began = [], [], -9., 0., pose(0, seed)
    way, before, blown = 0., None, Debris(debris, noise)
    for i in range(int(seconds * fps)):
        t, ramp = i / fps, min(1., i / fps)
        steps = max(1, min(9, math.ceil(speed * ramp * exposure / 1000 * FOCAL / 1.2)))
        shots = [view(floor, *pose(way + speed * ramp * exposure / 1000 * k / steps, seed), tilt) for k in range(steps)]
        image = np.mean(shots, axis=0) if steps > 1 else shots[0]
        image = blown.draw(np.ascontiguousarray(image, np.float32), 1 / fps)
        image = np.clip(image + noise.normal(0, 3, image.shape), 0, 255).astype(np.uint8)
        north, east, _, _ = pose(way + speed * ramp * exposure / 2000, seed)
        if before is not None:
            gone += math.dist(before, (north, east))
        before = north, east
        way += speed * ramp / fps
        if kind == "new":
            p = tracker.update(t, image)
            places.append((p.known, p.piece, p.b))
        elif t - last >= 1 / map_fps - .004:
            last = t
            p = tracker.add(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), t)
            places.append((p.state != "lost", int(tracker.piece[tracker.current]) if len(tracker.piece) else 0, p.b * 1j))
        else:
            continue
        truth.append(complex(north, east))
    known, piece = np.array([p[0] for p in places]), np.array([p[1] for p in places])
    b, truth = np.array([p[2] for p in places]), np.array(truth)
    world = tracker.map if kind == "new" else tracker
    errors = []
    for q in np.unique(piece[known]):
        m = known & (piece == q)
        x, y = b[m] - b[m].mean(), truth[m] - truth[m].mean()
        if m.sum() > 5:
            errors += list(abs((np.conj(x) * y).sum() / max((abs(x) ** 2).sum(), 1e-9) * x - y))
    return dict(kind=kind, seed=seed, speed=speed, exposure_ms=exposure, path_m=gone, lost=float(1 - known.mean()),
                pieces=int(len(np.unique(world.piece))), typical_m=float(np.median(errors)) if errors else None,
                p95_m=float(np.percentile(errors, 95)) if errors else None, saved_pictures=len(world.keyframes),
                warned=bool(kind == "new" and world.tilted()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--speeds", type=float, nargs="+", default=[.5, 1, 2, 3])
    p.add_argument("--exposure-ms", type=float, nargs="+", default=[2, 10])
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--seconds", type=float, default=25)
    p.add_argument("--fps", type=float, default=20)
    p.add_argument("--map-fps", type=float, default=10, help="how often SIFT and RANSAC run")
    p.add_argument("--ground", type=Path, help="use this picture of real ground from above instead of a made-up floor")
    p.add_argument("--metres-per-pixel", type=float, default=.005, help="of --ground")
    p.add_argument("--tilt-deg", type=float, default=0, help="the camera leans this much, and SLAM isn't told")
    p.add_argument("--debris", type=float, default=0, help="percent of the view covered by leaves blown about by the propellers")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    jobs = [(k, s, v, e, a.seconds, a.fps, a.map_fps, a.ground, a.metres_per_pixel, math.radians(a.tilt_deg), a.debris / 100) for e, v, k, s in product(a.exposure_ms, a.speeds, ("old", "new"), a.seeds)]
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(trial, jobs))
    print("exposure  speed   version  lost    pieces  typical  95%")
    for e, v, k in product(a.exposure_ms, a.speeds, ("old", "new")):
        r = [x for x in rows if (x["exposure_ms"], x["speed"], x["kind"]) == (e, v, k)]
        mean = lambda key: np.mean([x[key] for x in r if x[key] is not None] or [np.nan])
        warned = "  warned" if mean("warned") > .5 else ""
        print(f"{e:5g} ms {v:4g} m/s  {k:7s}{100 * mean('lost'):5.1f}%  {mean('pieces'):5.1f}  {mean('typical_m'):.3f} m  {mean('p95_m'):.3f} m{warned}")
    if a.output:
        a.output.mkdir(parents=True, exist_ok=False)
        (a.output / "result.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
