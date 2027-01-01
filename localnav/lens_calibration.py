"""Calibrate the camera from a chessboard on a flat screen, with advice while it runs.

A laptop shows the board, so no printer is needed. The size of its squares doesn't matter here: it only sets
the distance to the board, not the lens. What matters is that the screen is flat and that the pictures show
the board in every part of the view and from several sides.
"""
from datetime import datetime
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np

BOARD = 9, 6                 # Inner corners: a board of 10 by 7 squares.
CELLS = 6, 4
ENOUGH, MOST = 16, 45
KEEP_S = 12 * 3600            # An unfinished calibration can be carried on for this long.
FLAGS = cv2.CALIB_CB_NORMALIZE_IMAGE


def board_points():
    grid = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
    grid[:, :2] = np.mgrid[:BOARD[0], :BOARD[1]].T.reshape(-1, 2)
    return grid


def find_board(gray, quick=True):
    """Corners in full-size pixels, or None. `quick` looks in a smaller copy first."""
    if quick and gray.shape[1] > 700:
        small = cv2.resize(gray, None, fx=640 / gray.shape[1], fy=640 / gray.shape[1], interpolation=cv2.INTER_AREA)
        if not cv2.findChessboardCornersSB(small, BOARD, FLAGS)[0]:
            return None
    ok, corners = cv2.findChessboardCornersSB(gray, BOARD, FLAGS | cv2.CALIB_CB_ACCURACY)
    return corners.reshape(-1, 2) if ok else None


class Collector:
    """Chooses pictures that add something: held still, and unlike those already taken."""

    def __init__(self, hfov_deg=66.):
        self.hfov_deg, self.views, self.size, self.last = hfov_deg, [], None, None
        self.cells = np.zeros(CELLS[::-1], bool)
        self.tilts = []

    def add(self, gray):
        """Look at one picture. Returns what to tell the person holding the camera."""
        size = gray.shape[::-1]
        if self.size not in (None, size):
            raise ValueError("The picture size changed. Start the calibration again.")
        self.size, corners = size, find_board(gray)
        before, self.last = self.last, corners
        if corners is None:
            return self.report("Point the camera at the whole board.", False)
        if before is None or np.abs(corners - before).max() > .004 * size[0]:
            return self.report("Hold still…", True)
        if any(np.abs(corners - v).mean() < .035 * size[0] for v in self.views) or len(self.views) >= MOST:
            return self.report(self.advice(), True)
        self._take(corners)
        return self.report("Taken. " + self.advice(), True)

    def keep(self, path, lens_position):
        """Write the photos' corners down, so that a power cut doesn't lose them."""
        write_safely(path, json.dumps(dict(size=self.size, lens_position=lens_position, hfov_deg=self.hfov_deg,
                                           saved=datetime.now().isoformat(timespec="seconds"), views=[v.tolist() for v in self.views])))

    def carry_on(self, path, lens_position):
        """Take over the photos of an unfinished calibration, if the focus and lens are still the same."""
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            views = [np.float32(v).reshape(len(board_points()), 2) for v in data["views"]]
            fits = data["lens_position"] == lens_position and data["hfov_deg"] == self.hfov_deg
            recent = abs((datetime.now() - datetime.fromisoformat(data["saved"])).total_seconds()) < KEEP_S
            size = tuple(int(v) for v in data["size"])
        except (OSError, ValueError, KeyError, TypeError):
            return 0
        if not (fits and recent and views):
            return 0
        self.size = size
        for corners in views:
            self._take(corners)
        return len(self.views)

    def _take(self, corners):
        self.views.append(corners)
        for x, y in corners:
            self.cells[min(CELLS[1] - 1, int(y * CELLS[1] / self.size[1])), min(CELLS[0] - 1, int(x * CELLS[0] / self.size[0]))] = True
        self.tilts.append(self.tilt(corners))

    def tilt(self, corners):
        """Angle between the camera's direction and straight at the board, with a rough lens."""
        focal = self.size[0] / 2 / math.tan(math.radians(self.hfov_deg) / 2)
        matrix = np.array([[focal, 0, self.size[0] / 2], [0, focal, self.size[1] / 2], [0, 0, 1.]])
        ok, turn, _ = cv2.solvePnP(board_points(), corners, matrix, None)
        return math.degrees(math.acos(min(1., abs(cv2.Rodrigues(turn)[0][2, 2])))) if ok else 0.

    def tilted(self):
        return sum(15 <= t <= 60 for t in self.tilts)

    def ready(self):
        return len(self.views) >= ENOUGH and self.cells.mean() >= .85 and self.tilted() >= 6

    def advice(self):
        empty = np.argwhere(~self.cells)
        if len(empty) > .15 * self.cells.size:
            y, x = empty[len(empty) // 2]
            side = "left" if x < CELLS[0] / 3 else "right" if x >= 2 * CELLS[0] / 3 else "middle"
            level = "top" if y < CELLS[1] / 2 else "bottom"
            return f"Now bring the board into the {level} {side} of the picture."
        if self.tilted() < 6:
            return f"Now look at the board from the side, about 30° tilted ({self.tilted()} of 6)."
        if len(self.views) < ENOUGH:
            return "Now change the distance or the angle a little."
        return "That's enough. Press Finish."

    def report(self, words, seen):
        outline = [] if self.last is None else [[round(float(v) / s, 4) for v, s in zip(self.last[i], self.size)]
                                                for i in (0, BOARD[0] - 1, len(self.last) - 1, len(self.last) - BOARD[0])]
        return dict(words=words, seen=seen, photos=len(self.views), enough=ENOUGH, cells=self.cells.astype(int).tolist(),
                    tilted=self.tilted(), ready=self.ready(), outline=outline)


def solve(views, size):
    points = [board_points()] * len(views)
    fixed = cv2.CALIB_FIX_K3
    corners = [np.float32(v).reshape(-1, 1, 2) for v in views]
    rms, matrix, distortion, _, _, deviations, _, per_view = cv2.calibrateCameraExtended(points, corners, size, None, None, flags=fixed)
    return rms, matrix, distortion.ravel()[:5], deviations.ravel(), per_view.ravel()


def bend(matrix, distortion, size):
    """How far, in pixels, the lens moves points near the edge compared with a perfect lens."""
    w, h = size
    edge = np.float32([[x * w, y * h] for x in (.03, .5, .97) for y in (.03, .5, .97)]).reshape(-1, 1, 2)
    return cv2.undistortPoints(edge, matrix, distortion, P=matrix).reshape(-1, 2)


def finish(views, size, hfov_deg=66., lens_position=None):
    """Solve the lens and judge the result. Returns the file's contents, with `checks` for the pilot."""
    if len(views) < 10:
        raise RuntimeError(f"Only {len(views)} pictures. At least 10 are needed.")
    views = list(views)
    while True:       # Leave out pictures that fit much worse than the rest, such as blurred ones.
        rms, matrix, distortion, deviations, errors = solve(views, size)
        good = errors <= max(.6, 2.5 * float(np.median(errors)))
        if good.all() or good.sum() < 10:
            break
        views = [v for v, g in zip(views, good) if g]
    halves = [solve(views[k::2], size) for k in (0, 1)]
    differ = float(np.linalg.norm(bend(halves[0][1], halves[0][2], size) - bend(halves[1][1], halves[1][2], size), axis=1).max())
    focal_differ = abs(halves[0][1][0, 0] / halves[1][1][0, 0] - 1)
    found = math.degrees(2 * math.atan(size[0] / 2 / matrix[0, 0]))
    checks = [dict(name="Corners fit the lens", ok=rms < .7, detail=f"{rms:.2f} px, needs under 0.7"),
              dict(name="Two halves of the pictures agree", ok=focal_differ < .01, detail=f"{100 * focal_differ:.1f}% apart, needs under 1%"),
              dict(name="Picture edges agree", ok=differ < 6, detail=f"{differ:.1f} px apart, needs under 6"),
              dict(name="Square pixels", ok=abs(matrix[1, 1] / matrix[0, 0] - 1) < .01, detail=f"{100 * abs(matrix[1, 1] / matrix[0, 0] - 1):.1f}% off"),
              dict(name="View angle fits this lens", ok=abs(found - hfov_deg) < .12 * hfov_deg, detail=f"{found:.1f}°, expected about {hfov_deg:.0f}°")]
    for check in checks:
        check["ok"] = bool(check["ok"])       # NumPy's own True can't be written as JSON.
    return dict(model="pinhole", image_size=list(size), camera_matrix=matrix.tolist(), distortion=distortion.tolist(),
                rms_reprojection_px=float(rms), pictures=len(views), lens_position=lens_position, target="chessboard on a screen",
                made=datetime.now().isoformat(timespec="seconds"), checks=checks, passed=all(c["ok"] for c in checks))


def write_safely(path, text):
    """All or nothing, and really on the card, even if the power goes right after."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    with part.open("w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    part.replace(path)
    if os.name == "posix":
        folder = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(folder)
        finally:
            os.close(folder)


def save(result, path):
    """Write the file. An older one is kept beside it under its date."""
    path, text = Path(path), json.dumps(result, indent=2)      # If this fails, the older file stays where it is.
    kept = None
    if path.is_file():
        kept = path.with_name(f"{path.stem}_until_{datetime.now():%Y%m%d_%H%M%S}.json")
        path.replace(kept)
    write_safely(path, text)
    return kept.name if kept else None
