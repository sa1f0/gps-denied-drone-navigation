"""Play exported photos at real speed through our SLAM: flow on every photo, the map in a second thread.

Writes one line per photo: seconds, 2 if the place is known, north, east, number of the map, milliseconds.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from localnav.slam_map import SlamMap
from localnav.slam_tracker import SlamTracker

CAMERA = np.array([[716.1103, 0, 318.0603], [0, 715.7616, 178.9049], [0, 0, 1]])


def main(folder, output):
    cv2.setNumThreads(1)
    rows = [line.split() for line in (Path(folder) / "rgb.txt").read_text().splitlines() if line and line[0] != "#"]
    images = [cv2.imread(str(Path(folder) / name), cv2.IMREAD_GRAYSCALE) for _, name in rows]
    times, steps, photos, behind = [float(t) for t, _ in rows], [], [], 0.
    add = SlamMap.add

    def timed(*args, **options):
        began = time.perf_counter()
        place = add(*args, **options)
        steps.append((time.perf_counter() - began) * 1000)
        return place
    SlamMap.add = timed
    with ThreadPoolExecutor(1) as pool, open(output + ".txt", "w") as file:
        tracker = SlamTracker(CAMERA, height_m=1., every_s=.096, run=pool.submit)
        start = time.perf_counter()
        for seconds, image in zip(times, images):
            early = start + seconds - times[0] - time.perf_counter()
            time.sleep(max(0., early))
            behind = max(behind, -early)
            began = time.perf_counter()
            place = tracker.update(seconds, image)
            photos.append((time.perf_counter() - began) * 1000)
            file.write(f"{seconds} {2 if place.known else 3} {place.b.real} {place.b.imag} {place.piece} {photos[-1]}\n")
        tracker.collect(wait=True)
    for name, ms in (("photo", photos), ("map step", steps)):
        print(f"{name}: average {np.mean(ms):.1f} ms, typical {np.median(ms):.1f}, slowest 5% {np.percentile(ms, 95):.1f}")
    print(f"furthest behind real time: {behind * 1000:.0f} ms")


if __name__ == "__main__":
    main(*sys.argv[1:])
