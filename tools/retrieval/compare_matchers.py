"""Run both map matchers on frames whose place is known, and count right, wrong and refused answers.

Each reference photo is treated as a small map. Their true sizes were not measured, so the check that
compares size with height is tried at several heights; every other check runs as it does in flight.
Reads a CSV with image and label columns; a reference photo's file name is its label.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from localnav.registration import Registrar
from localnav.registration_verified import VerifiedRegistrar

HEIGHTS = (.4, 1., 2.5, 6., 15.)
CAMERA = dict(hfov_deg=66., lever_frd_m=[0., 0., 0.])


def prepare(references, folder):
    """Reference photos as same-size PNG tiles of one made-up map per photo."""
    tiles = []
    for path in sorted(p for p in references.iterdir() if p.is_file()):
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        scale = 960 / max(image.shape[:2])
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(folder / f"{path.stem}.png"), image)
        tiles.append(dict(id=path.stem, image=f"{path.stem}.png", pixel_transform=[0, 0, 1, 1]))
    return tiles


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames", type=Path, required=True, help="CSV with image and label columns")
    p.add_argument("--references", type=Path, required=True, help="folder of reference photos")
    p.add_argument("--output", type=Path, required=True, help="new folder")
    a = p.parse_args()
    a.output.mkdir(parents=True)
    cv2.setNumThreads(4)
    tiles = prepare(a.references, a.output)
    rows = list(csv.DictReader(a.frames.open(newline="", encoding="utf-8")))
    spec = dict(geometry=dict(width_px=960, height_px=960, width_m=4., height_m=4.))
    report = {}
    for name, kind in (("original", Registrar), ("verified", VerifiedRegistrar)):
        matcher, out = kind(spec, tiles, a.output), []
        for row in rows:
            frame = cv2.imdecode(np.fromfile(row["image"], np.uint8), cv2.IMREAD_COLOR)
            features = (matcher.describe(frame) if hasattr(matcher, "describe") else
                        matcher.sift.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None))
            found = []
            for tile in tiles:
                for height in HEIGHTS:
                    fix = matcher.match(frame, tile, height, CAMERA, features=features)
                    if fix:
                        found.append(fix)
                        break
            best = max(found, key=lambda f: f.inliers * f.coverage, default=None)
            out.append(dict(image=Path(row["image"]).name, label=row["label"], answer=best and best.tile_id,
                            inliers=best and best.inliers, ratio=best and round(best.inlier_ratio, 3),
                            accepted=[f.tile_id for f in found]))
        right = sum(r["answer"] == r["label"] for r in out)
        wrong = sum(r["answer"] not in (None, r["label"]) for r in out)
        report[name] = dict(frames=len(out), right=right, wrong=wrong, refused=len(out) - right - wrong, rows=out)
        print(name, {k: v for k, v in report[name].items() if k != "rows"}, flush=True)
    (a.output / "results.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
