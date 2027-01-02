"""Compare recorded paths with the true positions. Every map a program started is fitted on its own: turned, moved and stretched.

File names must contain the name of the pass, such as r1. Files from mono_flight start with "orb".
"""
import csv
from pathlib import Path
import sys

import numpy as np


def fit(path, truth):
    a, b = path.mean(0), truth.mean(0)
    u, s, v = np.linalg.svd((truth - b).T @ (path - a))
    flip = np.eye(len(s))
    flip[-1, -1] = np.sign(np.linalg.det(u @ v))
    return (s * np.diag(flip)).sum() / ((path - a) ** 2).sum() * (path - a) @ (u @ flip @ v).T + b


def score(file, truth):
    data = np.loadtxt(file)
    seconds, known, orb = data[:, 0], data[:, 1] == 2, file.name.startswith("orb")
    near = abs(seconds[:, None] - truth[None, :, 0]).min(1) < .15
    true = np.column_stack([np.interp(seconds, truth[:, 0], truth[:, i]) for i in (1, 2, 3)]) * [1, 1, -1]
    if orb:      # State 2 is tracking. Falling back below it means that a new map is started.
        path, maps = data[:, 2:5], np.cumsum(np.r_[0, (data[1:, 1] < 2) & (data[:-1, 1] >= 2)])
    else:
        path, true, maps = data[:, 2:4], true[:, :2], data[:, 4].astype(int)
    errors = []
    for m in np.unique(maps[known]):
        use = known & near & (maps == m)
        if use.sum() >= 6:
            errors += list(np.linalg.norm((fit(path[use], true[use]) - true[use])[:, :2], axis=1))
    text = f"{file.stem:20s} place known {known.mean():6.1%}, {len(np.unique(maps[known]))} maps"
    return text + (f", typical error {np.median(errors):.3f} m, 95% within {np.percentile(errors, 95):.3f} m" if errors else "")


def main(folder, *files):
    truth = {}
    for path in Path(folder).glob("*/positions.csv"):
        with path.open(encoding="utf-8") as file:
            truth[path.parent.name] = np.array([[float(r[k]) for k in ("seconds", "north_m", "east_m", "height_m")] for r in csv.DictReader(file)])
    for file in map(Path, files):
        print(score(file, next(rows for name, rows in truth.items() if name in file.stem)))


if __name__ == "__main__":
    main(*sys.argv[1:])
