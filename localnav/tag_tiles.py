"""3D-printable AprilTag tiles, and camera calibration from photos of them lying anywhere.

A tile is a white plate with a black tag36h11 on top. The calibration solves the camera and
every tile's position together, so tiles never need to be placed accurately.
"""
from dataclasses import dataclass, field
import struct

import cv2
import numpy as np

FAMILY = cv2.aruco.DICT_APRILTAG_36h11
MODULES, BORDER = 8, 1                # The tag's own cells, and white cells around it.
GAP_MM = .15                          # Splits black cells that would only touch at a corner.
SEGMENTS = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd",
            "6": "afgedc", "7": "abc", "8": "abcdefg", "9": "abcdfg"}


# ---- Printable tiles -------------------------------------------------------------------------

def tile_mm(tag_mm):
    return tag_mm * (MODULES + 2 * BORDER) / MODULES


def black_rectangles(identity, tag_mm):
    """Tape marks and the printed number, as (left, top, right, bottom) in mm from the top left."""
    size, cell = tile_mm(tag_mm), tag_mm / MODULES
    long, thin, middle = .28 * cell, .04 * cell, size / 2
    marks = [(middle - thin, size - long, middle + thin, size), (0, middle - thin, long, middle + thin),
             (size - long, middle - thin, size, middle + thin)]
    marks.append((middle - 6 * thin, 0, middle + 6 * thin, long))          # Wide mark: forward.
    height, width, stroke, x = .5 * cell, .27 * cell, .08 * cell, .12 * cell
    top = .12 * cell
    for digit in str(identity):
        half = top + (height - stroke) / 2
        shapes = dict(a=(x, top, x + width, top + stroke), d=(x, top + height - stroke, x + width, top + height),
                      g=(x, half, x + width, half + stroke), f=(x, top, x + stroke, half + stroke),
                      b=(x + width - stroke, top, x + width, half + stroke),
                      e=(x, half, x + stroke, top + height), c=(x + width - stroke, half, x + width, top + height))
        marks += [shapes[name] for name in SEGMENTS[digit]]
        x += width + stroke
    return marks


def tile_grid(identity, tag_mm):
    """Uneven grid lines in mm and which of its cells are black. Rows run down from the forward edge."""
    cell, size = tag_mm / MODULES, tile_mm(tag_mm)
    bits = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(FAMILY), identity, MODULES) == 0
    bits = np.pad(bits, BORDER)
    marks = black_rectangles(identity, tag_mm)
    inner = [i * cell + d for i in range(1, len(bits)) for d in (-GAP_MM, 0, GAP_MM)]
    lines = lambda extra: np.unique(np.round([0, size, *inner, *extra], 4))
    xs, ys = lines([v for m in marks for v in (m[0], m[2])]), lines([v for m in marks for v in (m[1], m[3])])
    cx, cy = (xs[1:] + xs[:-1]) / 2, (ys[1:] + ys[:-1]) / 2
    black = bits[(cy // cell).astype(int)[:, None], (cx // cell).astype(int)[None]]
    for left, top, right, bottom in marks:
        black |= ((cx > left) & (cx < right))[None] & ((cy > top) & (cy < bottom))[:, None]
    for r in range(1, len(bits)):
        for c in range(1, len(bits)):
            a, b, d, e = bits[r - 1, c - 1], bits[r - 1, c], bits[r, c - 1], bits[r, c]
            if a == e and b == d and a != b:
                near = (abs(cx - c * cell) < GAP_MM)[None] & (abs(cy - r * cell) < GAP_MM)[:, None]
                black[near] = False
    return xs, ys, black


def solid(xs, ys, filled, bottom, top):
    """Closed triangles for grid cells between two heights. `top` may differ per cell."""
    filled = np.asarray(filled, bool)
    top = np.broadcast_to(np.asarray(top, float), filled.shape)
    size, quads = ys[-1], []
    levels = sorted({bottom, *top[filled].tolist()})
    height = np.where(filled, top, bottom)
    padded = np.pad(height, 1, constant_values=bottom)
    point = lambda c, r, z: (xs[c], size - ys[r], z)            # Forward is +y on the print bed.
    for r, c in np.argwhere(filled):
        z = top[r, c]
        quads.append([point(c, r + 1, z), point(c + 1, r + 1, z), point(c + 1, r, z), point(c, r, z)])
        quads.append([point(c, r, bottom), point(c + 1, r, bottom), point(c + 1, r + 1, bottom), point(c, r + 1, bottom)])
        for dr, dc, first, second in ((-1, 0, (c + 1, r), (c, r)), (1, 0, (c, r + 1), (c + 1, r + 1)),
                                      (0, -1, (c, r), (c, r + 1)), (0, 1, (c + 1, r + 1), (c + 1, r))):
            other = padded[r + 1 + dr, c + 1 + dc]
            steps = [v for v in levels if other <= v <= z]
            for low, high in zip(steps[:-1], steps[1:]):
                quads.append([point(*first, low), point(*second, low), point(*second, high), point(*first, high)])
    quads = np.array(quads)
    return np.concatenate((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))


def tile_solids(identity, tag_mm=100., base_mm=2., black_mm=.4):
    """Triangles for one-nozzle printing (`tile`) and for two-colour printers (`white`, `black`)."""
    xs, ys, black = tile_grid(identity, tag_mm)
    everywhere, high = np.ones_like(black), base_mm + black_mm
    return dict(tile=solid(xs, ys, everywhere, 0., np.where(black, high, base_mm)),
                white=solid(xs, ys, everywhere, 0., np.where(black, base_mm, high)),
                black=solid(xs, ys, black, base_mm, high))


def save_stl(triangles, path):
    triangles = np.asarray(triangles, float)
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    record = np.zeros(len(triangles), dtype=[("v", "<f4", (4, 3)), ("a", "<u2")])
    record["v"] = np.concatenate((normal[:, None], triangles), axis=1)
    path.write_bytes(b"AprilTag tile, millimetres".ljust(80) + struct.pack("<I", len(record)) + record.tobytes())


def tile_picture(identity, tag_mm=100., pixels_per_mm=4):
    """What a finished tile looks like from above."""
    xs, ys, black = tile_grid(identity, tag_mm)
    centres = (np.arange(round(tile_mm(tag_mm) * pixels_per_mm)) + .5) / pixels_per_mm
    pick = lambda lines: np.clip(np.searchsorted(lines, centres) - 1, 0, len(lines) - 2)
    return np.where(black[pick(ys)[:, None], pick(xs)[None]], 25, 235).astype(np.uint8)


# ---- Calibration -----------------------------------------------------------------------------

class CalibrationError(ValueError):
    pass


def tag_corners(tag_m):
    """In OpenCV's detection order, seen from above with y down the picture."""
    return np.array([[-1., -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * tag_m / 2


def make_detector():
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    parameters.cornerRefinementWinSize = 4
    parameters.cornerRefinementMaxIterations = 60
    parameters.cornerRefinementMinAccuracy = .005
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(FAMILY), parameters)


def sharpen_corners(gray, corners, samples=24):
    """Corners as the crossing of straight lines fitted to the tag's four edges, or None.

    Blur pulls ordinary corner refinement towards the inside of the tag, which makes the tag
    look small. Blur moves the middle of a straight edge far less.
    """
    following = np.roll(corners, -1, axis=0)
    along = following - corners
    length = np.linalg.norm(along, axis=1)
    reach = float(np.clip(.4 * length.min() / MODULES, 1.5, 5))
    along /= length[:, None]
    across = np.column_stack((along[:, 1], -along[:, 0]))                  # Points out of the tag.
    offsets = np.arange(-reach, reach + .01, .25)
    part = np.linspace(.08, .92, samples)[:, None]
    lines = []
    for edge in range(4):
        base = corners[edge] + part * length[edge] * along[edge]
        at = (base[:, None] + offsets[None, :, None] * across[edge]).astype(np.float32)
        slope = np.clip(np.diff(cv2.remap(gray, at, None, cv2.INTER_LINEAR).astype(float), axis=1), 0, None)
        slope[slope < .15 * slope.max(1, keepdims=True)] = 0
        total = slope.sum(1)
        good = total > .4 * np.median(total)
        if good.sum() < samples // 2 or np.median(total) < 15:
            return None
        middle = (slope[good] * (offsets[1:] + offsets[:-1]) / 2).sum(1) / total[good]
        points = base[good] + middle[:, None] * across[edge]
        x, y, px, py = cv2.fitLine(points.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
        lines.append((-y, x, y * px - x * py))
    result = np.array([np.cross(lines[k - 1], lines[k]) for k in range(4)], float)
    result = result[:, :2] / result[:, 2:]
    return result if np.linalg.norm(result - corners, axis=1).max() < reach else None


def find_tiles(gray, detector=None, edge_px=6):
    """{tile number: 4 x 2 pixels}. Repeated numbers and tags cut by the edge are left out."""
    corners, identities, _ = (detector or make_detector()).detectMarkers(gray)
    if identities is None:
        return {}
    numbers, limit = identities.ravel().tolist(), np.array(gray.shape[::-1]) - 1 - edge_px
    found = {n: sharpen_corners(gray, c.reshape(4, 2).astype(float)) for n, c in zip(numbers, corners)
             if numbers.count(n) == 1 and (c >= edge_px).all() and (c.reshape(4, 2) <= limit).all()}
    return {n: c for n, c in found.items() if c is not None}


def _turn(vectors, points):
    """Rotate points (n, 4, 3) by rotation vectors (n, 3)."""
    angle = np.linalg.norm(vectors, axis=1)[:, None, None] + 1e-12
    axis = vectors[:, None] / angle
    return (points * np.cos(angle) + np.cross(np.broadcast_to(axis, points.shape), points) * np.sin(angle)
            + axis * (points * axis).sum(-1, keepdims=True) * (1 - np.cos(angle)))


def _project(camera, views, tiles, shape):
    """Pixels for matching rows of views and tiles, each (rotation, position)."""
    points = _turn(tiles[:, :3], np.broadcast_to(shape, (len(tiles), 4, 3))) + tiles[:, None, 3:]
    points = _turn(views[:, :3], points) + views[:, None, 3:]
    x, y = points[..., 0] / points[..., 2], points[..., 1] / points[..., 2]
    fx, fy, cx, cy, k1, k2, p1, p2 = camera
    r = x * x + y * y
    bend = 1 + k1 * r + k2 * r * r
    return np.stack((fx * (x * bend + 2 * p1 * x * y + p2 * (r + 2 * x * x)) + cx,
                     fy * (y * bend + p1 * (r + 2 * y * y) + 2 * p2 * x * y) + cy), -1)


def _plane_points(pixels, view, matrix):
    """Where pixels land on the floor plane z = 0."""
    rotation = cv2.Rodrigues(view[:3])[0]
    rays = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(matrix).T @ rotation
    centre = -rotation.T @ view[3:]
    if (np.abs(rays[:, 2]) < 1e-6).any():
        return None
    distance = -centre[2] / rays[:, 2]
    return None if (distance <= 0).any() else (centre + distance[:, None] * rays)[:, :2]


def _place(points, shape):
    """Best flat position and heading of a tile from its corners on the floor, and the misfit."""
    centre = points.mean(0)
    a, b = shape[:, :2], points - centre
    heading = np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    c, s = np.cos(heading), np.sin(heading)
    misfit = np.sqrt(np.mean((a @ np.array([[c, s], [-s, c]]) - b) ** 2))
    return np.array([0, 0, heading, *centre, 0.]), misfit


def _first_view(seen, known, matrix, shape):
    """Camera pose from known tiles. Of the two flat-target answers, keep the one in which
    every tile in the picture has its true size on the floor."""
    shared = [n for n in seen if n in known]
    ground = np.concatenate([_turn(known[n][None, :3], shape[None])[0] + known[n][3:] for n in shared])
    ground[:, 2] = 0
    count, turns, moves, _ = cv2.solvePnPGeneric(ground, np.concatenate([seen[n] for n in shared]), matrix, None,
                                                 flags=cv2.SOLVEPNP_IPPE)
    best = None
    for turn, move in zip(turns[:count], moves[:count]):
        view = np.concatenate((turn.ravel(), move.ravel()))
        points = [_plane_points(p, view, matrix) for p in seen.values()]
        if any(p is None for p in points):
            continue
        misfit = np.mean([_place(p, shape)[1] for p in points])
        if best is None or misfit < best[1]:
            best = view, misfit
    return best


def _first_guess(photos, matrix, shape):
    """Rough poses, assuming the tiles lie on one flat floor."""
    best = None
    for index in sorted(range(len(photos)), key=lambda i: -len(photos[i]))[:5]:
        for number in photos[index]:
            start = _first_view(photos[index], {number: np.zeros(6)}, matrix, shape)
            if start and (best is None or start[1] < best[0]):
                best = start[1], number
    if best is None:
        raise CalibrationError("No photo gave a usable starting point.")
    tiles, views, left = {best[1]: np.zeros(6)}, {}, set(range(len(photos)))
    while left:
        index = max(left, key=lambda i: (sum(n in tiles for n in photos[i]), len(photos[i])))
        left.remove(index)
        if not any(n in tiles for n in photos[index]):
            break                                             # The remaining photos share no tile with these.
        found = _first_view(photos[index], tiles, matrix, shape)
        if found is None:
            continue
        views[index] = found[0]
        for number, pixels in photos[index].items():
            if number not in tiles:
                tiles[number] = _place(_plane_points(pixels, found[0], matrix), shape)[0]
    return best[1], tiles, views


def _refine(camera, views, tiles, view_of, tile_of, pixels, fixed, shape, rounds=60):
    """Levenberg-Marquardt over camera, views and tiles. Bad corners get little weight."""
    n_view, n_tile, m = len(views), len(tiles), len(pixels)
    camera, views, tiles = camera.copy(), views.copy(), tiles.copy()
    size = 8 + 6 * (n_view + n_tile)
    free = np.ones(size, bool)
    free[8 + 6 * (n_view + fixed):14 + 6 * (n_view + fixed)] = False
    rows = np.arange(8 * m).reshape(m, 8)
    steps = np.array([.01, .01, .01, .01, 1e-6, 1e-6, 1e-6, 1e-6])

    def errors(c, v, t):
        return (_project(c, v[view_of], t[tile_of], shape) - pixels).reshape(m, 8)

    def cost(e, scale):
        a = np.abs(e) / scale
        return scale ** 2 * np.where(a < 1, a * a, 2 * a - 1).sum()

    current, damping = errors(camera, views, tiles), 1e-3
    for _ in range(rounds):
        scale = max(.15, 2.5 * 1.4826 * np.median(np.abs(current)))
        jacobian = np.zeros((8 * m, size))
        for k in range(8):
            c = camera.copy()
            c[k] += steps[k]
            jacobian[:, k] = ((errors(c, views, tiles) - current) / steps[k]).ravel()
        for k in range(6):
            v, t = views.copy(), tiles.copy()
            v[:, k] += 1e-6
            t[:, k] += 1e-6
            jacobian[rows, (8 + 6 * view_of + k)[:, None]] = (errors(camera, v, tiles) - current) / 1e-6
            jacobian[rows, (8 + 6 * (n_view + tile_of) + k)[:, None]] = (errors(camera, views, t) - current) / 1e-6
        jacobian = jacobian[:, free]
        weight = 1 / np.maximum(1, np.abs(current.ravel()) / scale)
        normal = jacobian.T @ (jacobian * weight[:, None])
        gradient = jacobian.T @ (weight * current.ravel())
        before, improved = cost(current, scale), False
        for _ in range(8):
            step = np.zeros(size)
            step[free] = -np.linalg.solve(normal + damping * np.diag(np.diag(normal) + 1e-9), gradient)
            c, v, t = camera + step[:8], views + step[8:8 + 6 * n_view].reshape(-1, 6), tiles + step[8 + 6 * n_view:].reshape(-1, 6)
            trial = errors(c, v, t)
            if np.isfinite(trial).all() and cost(trial, scale) < before:
                camera, views, tiles, current, improved = c, v, t, trial, True
                damping = max(damping / 5, 1e-9)
                break
            damping *= 6
        if not improved or before - cost(current, scale) < 1e-7 * before:
            break
    return camera, views, tiles, current


@dataclass
class Calibration:
    size: tuple
    camera: np.ndarray                      # fx, fy, cx, cy, k1, k2, p1, p2
    rms_px: float
    views: dict                             # Photo index: rotation and position.
    tiles: dict                             # Tile number: rotation and position.
    view_rms_px: dict
    rejected: list = field(default_factory=list)

    @property
    def matrix(self):
        fx, fy, cx, cy = self.camera[:4]
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])

    @property
    def distortion(self):
        return np.array([*self.camera[4:], 0.])

    def tilts_deg(self):
        """How far each photo was from looking straight at the reference tile's plane."""
        return {i: float(np.degrees(np.arccos(min(1., abs(cv2.Rodrigues(v[:3])[0][2, 2]))))) for i, v in self.views.items()}

    def farthest_tiles(self):
        """(tile, tile, centre distance in m), to check against a tape."""
        numbers = sorted(self.tiles)
        return max(((a, b, float(np.linalg.norm(self.tiles[a][3:] - self.tiles[b][3:])))
                    for i, a in enumerate(numbers) for b in numbers[i + 1:]), key=lambda p: p[2])


def calibrate(photos, size, tag_m=.1, hfov_deg=66., min_photos=8):
    """Solve the camera from a list of `find_tiles` results. Needs no layout."""
    shape = tag_corners(tag_m)
    wanted = {i: p for i, p in enumerate(photos) if len(p) >= 2}
    if len(wanted) < min_photos:
        raise CalibrationError(f"Only {len(wanted)} photos show two or more whole tiles. At least {min_photos} are needed.")
    keys = list(wanted)
    focal = size[0] / (2 * np.tan(np.radians(hfov_deg) / 2))
    guess = np.array([[focal, 0, (size[0] - 1) / 2], [0, focal, (size[1] - 1) / 2], [0, 0, 1.]])
    reference, tiles, views = _first_guess([wanted[k] for k in keys], guess, shape)
    views = {keys[i]: v for i, v in views.items()}
    camera, rejected = np.array([focal, focal, *guess[:2, 2], 0, 0, 0, 0]), [k for k in keys if k not in views]
    while True:
        counts = {n: sum(n in wanted[k] for k in views) for n in tiles}
        tiles = {n: t for n, t in tiles.items() if counts[n] >= 2 or n == reference}
        if len(views) < min_photos or len(tiles) < 2:
            raise CalibrationError(f"Only {len(views)} photos agree with each other. Take sharper photos that share more tiles.")
        photo_keys, numbers = list(views), list(tiles)
        rows = [(a, numbers.index(n), p) for a, k in enumerate(photo_keys) for n, p in wanted[k].items() if n in tiles]
        view_of, tile_of = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
        camera, solved_views, solved_tiles, errors = _refine(
            camera, np.array([views[k] for k in photo_keys]), np.array([tiles[n] for n in numbers]),
            view_of, tile_of, np.array([r[2] for r in rows]), numbers.index(reference), shape)
        views, tiles = dict(zip(photo_keys, solved_views)), dict(zip(numbers, solved_tiles))
        per_view = {k: float(np.sqrt(np.mean(np.sum(errors[view_of == a].reshape(-1, 2) ** 2, 1))))
                    for a, k in enumerate(photo_keys)}
        limit = max(.5, 3 * float(np.median(list(per_view.values()))))
        bad = [k for k, e in per_view.items() if e > limit]
        if not bad:
            break
        rejected += bad
        views = {k: v for k, v in views.items() if k not in bad}
    rms = float(np.sqrt(np.mean(np.sum(errors.reshape(-1, 2) ** 2, 1))))
    return Calibration(tuple(size), camera, rms, views, tiles, per_view, sorted(rejected))


def distance_difference(first, second):
    """Relative difference in measured ground distance between two calibrations."""
    width, height = first.size
    grid = np.stack(np.meshgrid(np.linspace(20, width - 20, 15), np.linspace(20, height - 20, 9)), -1).reshape(-1, 1, 2)
    a = cv2.undistortPoints(grid, first.matrix, first.distortion).reshape(-1, 2)
    b = cv2.undistortPoints(grid, second.matrix, second.distortion).reshape(-1, 2)
    a, b = a - a.mean(0), b - b.mean(0)
    return float((a * b).sum() / (a * a).sum() - 1)
