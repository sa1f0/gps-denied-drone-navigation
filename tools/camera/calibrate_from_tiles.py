"""Calibrate the camera from photos or a recording of tag tiles lying on the floor.

Give it a folder of photos, or a recording folder from the X500 Station app. In a recording,
hold the camera still for about a second at each view: only those moments are used.
Keep focus and picture size fixed, and tilt the camera 20 to 40 degrees in most views.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import sys
import threading

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from localnav.tag_tiles import CalibrationError, calibrate, distance_difference, find_tiles, make_detector

PICTURES = (".png", ".jpg", ".jpeg")
STILL_PX = 1.5              # Largest corner movement between neighbouring video frames.
LOCAL = threading.local()


def read(path):
    if not hasattr(LOCAL, "detector"):
        LOCAL.detector = make_detector()
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return (None, {}) if gray is None else (gray.shape[::-1], find_tiles(gray, LOCAL.detector))


def movement(first, second):
    """Median corner movement in pixels between two detections."""
    shared = first.keys() & second.keys()
    if not shared:
        return float("inf")
    return float(np.median([np.linalg.norm(first[n] - second[n], axis=1).max() for n in shared]))


def still_moments(found, most=60):
    """One frame, the steadiest, from each stretch where the camera was held still."""
    moves = [movement(a, b) for a, b in zip(found[:-1], found[1:])]
    chosen, group = [], []
    for i in range(1, len(found)):
        steady = i < len(moves) and max(moves[i - 1], moves[i]) < STILL_PX and len(found[i]) >= 2
        if steady:
            group.append(i)
        if group and (not steady or i == len(found) - 1):
            if len(group) >= 3:
                chosen.append(min(group, key=lambda k: moves[k - 1] + moves[k]))
            group = []
    if len(chosen) > most:
        chosen = [chosen[i] for i in np.linspace(0, len(chosen) - 1, most).round().astype(int)]
    return chosen


def load(folder):
    """(names, sizes, detections, lens position) from photos or from a recording."""
    folder, lens = Path(folder), None
    record = folder / "frames.jsonl"
    if record.exists():
        frames = [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines() if line.strip()]
        paths = [folder / f["image"] for f in frames]
        positions = [f.get("metadata", {}).get("LensPosition") for f in frames]
        positions = [p for p in positions if p is not None]
        if positions:
            if max(positions) - min(positions) > .02:
                raise CalibrationError("The focus changed during this recording. Lock it, then record again.")
            lens = float(np.median(positions))
    else:
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in PICTURES)
    if not paths:
        raise CalibrationError(f"No pictures in {folder}.")
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(read, paths))
    if record.exists():
        chosen = still_moments([tiles for _, tiles in results])
        paths, results = [paths[i] for i in chosen], [results[i] for i in chosen]
    kept = [(p.name, size, tiles) for p, (size, tiles) in zip(paths, results) if size]
    return [k[0] for k in kept], {k[1] for k in kept}, [k[2] for k in kept], lens


def coverage(photos, size, columns=6, rows=4):
    """Share of the picture, in 6 x 4 parts, that held at least one tag corner."""
    points = np.concatenate([c for p in photos for c in p.values()])
    cells = {(int(x * columns / size[0]), int(y * rows / size[1])) for x, y in points}
    return len(cells) / (columns * rows)


def assess(result, photos, size, options):
    """Independent halves, coverage and tilt, with plain advice for anything weak."""
    used = [photos[i] for i in result.views]
    advice, difference = [], None
    try:
        halves = [calibrate(used[k::2], size, min_photos=5, **options) for k in (0, 1)]
        difference = abs(distance_difference(*halves))
    except CalibrationError:
        advice.append("Take more photos: too few to compare two independent halves.")
    share, tilts = coverage(used, size), list(result.tilts_deg().values())
    tilted = sum(t >= 15 for t in tilts)
    if len(used) < 15:
        advice.append(f"Take more photos: {len(used)} were usable, aim for 30.")
    if share < .85:
        advice.append("Fill the edges and corners of the picture with tiles in some photos.")
    if tilted < max(6, .3 * len(used)):
        advice.append(f"Tilt the camera more: only {tilted} photos were tilted 15 degrees or more.")
    if result.rms_px > .7:
        advice.append("Corners do not fit well. Hold still, add light, and check that focus was locked.")
    if difference is not None and difference > .005:
        advice.append(f"Two halves of the photos disagree by {100 * difference:.1f}% in distance. Add tilted photos.")
    return dict(photos_used=len(used), coverage=share, tilted_photos=tilted, largest_tilt_deg=max(tilts),
                halves_differ=difference, advice=advice)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tag-mm", type=float, default=100., help="Black square width, measured with calipers")
    parser.add_argument("--hfov-deg", type=float, default=66., help="Rough starting value")
    parser.add_argument("--output", type=Path, help="New folder for the result")
    args = parser.parse_args()
    options = dict(tag_m=args.tag_mm / 1000, hfov_deg=args.hfov_deg)
    try:
        names, sizes, photos, lens = load(args.folder)
        if len(sizes) > 1:
            raise CalibrationError("All pictures must have the same size.")
        if not sizes:
            raise CalibrationError("No still moments with two or more tiles. Hold the camera still for a second at each view.")
        size = sizes.pop()
        result = calibrate(photos, size, **options)
    except CalibrationError as error:
        sys.exit(f"Calibration failed: {error}")
    checks = assess(result, photos, size, options)
    a, b, distance = result.farthest_tiles()
    folder = args.output or Path("output") / f"calibration_{datetime.now():%Y%m%d_%H%M%S}"
    folder.mkdir(parents=True)
    data = dict(model="pinhole", image_size=list(size), camera_matrix=result.matrix.tolist(),
                distortion=result.distortion.tolist(), rms_reprojection_px=result.rms_px,
                per_view_rmse_px={names[i]: e for i, e in result.view_rms_px.items()},
                rejected_photos=[names[i] for i in result.rejected], tag_mm=args.tag_mm, lens_position=lens,
                target="3D-printed tag36h11 tiles, positions solved", checks=checks,
                tape_check=dict(tiles=[a, b], centre_distance_m=distance))
    (folder / "camera.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"{checks['photos_used']} photos used, {len(result.rejected)} rejected, {len(result.tiles)} tiles")
    print(f"Fit {result.rms_px:.2f} px, picture coverage {100 * checks['coverage']:.0f}%, "
          f"{checks['tilted_photos']} tilted photos")
    if checks["halves_differ"] is not None:
        print(f"Two independent halves agree within {100 * checks['halves_differ']:.2f}% in distance")
    print(f"Tape check: centres of tiles {a} and {b} should be {100 * distance:.1f} cm apart")
    print("Result: " + ("GOOD" if not checks["advice"] else "NEEDS WORK"))
    for line in checks["advice"]:
        print(f"- {line}")
    print(f"Saved {(folder / 'camera.json').resolve()}")


if __name__ == "__main__":
    main()
