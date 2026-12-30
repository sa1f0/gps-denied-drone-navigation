"""Version 2 of the map matcher: finds more in blurred, low-contrast frames and drops more false pairs.

A drop-in alternative to Registrar in registration.py, which stays unchanged and is still the
default. Choose this one with matcher="verified". What differs:

    original   SIFT, one-way matching, RANSAC
    verified   more sensitive SIFT on boosted contrast, RootSIFT, two-way matching, MAGSAC

The limits for accepting a match are the same in both. Not yet flown, in simulation or for real.
"""
import math

import cv2
import numpy as np

from .fast_math import similarity
from .field_registration import root_features
from .geometry import MapGeometry, camera_gsd, ground_point_to_vehicle
from .registration import Fix, Registrar


def two_way_pairs(query, tile, ratio=.8):
    """Exact two-way ratio matching of RootSIFT descriptors, as (query rows, tile rows).

    One matrix product compares every pair, which is faster here than building and searching trees.
    The descriptors have length one, so squared distance is 2 - 2 * similarity.
    """
    if min(len(query), len(tile)) < 2:
        return np.empty(0, int), np.empty(0, int)
    score, rows = similarity(query, tile), np.arange(len(query))
    best = score.argmax(1)
    top = score[rows, best]
    score[rows, best] = -1
    second = score.max(1)
    score[rows, best] = top
    keep = np.flatnonzero(1 - top < ratio ** 2 * (1 - second))
    back = score[:, best[keep]]  # the way back is only needed for pairs that passed
    cols = np.arange(len(keep))
    best_back = back.argmax(0)
    top_back = back[best_back, cols]
    back[best_back, cols] = -1
    good = (best_back == keep) & (1 - top_back < ratio ** 2 * (1 - back.max(0)))
    return keep[good], best[keep[good]]


class VerifiedRegistrar(Registrar):
    MAX_EDGE = 960  # larger frames are shrunk first: faster, and it hides sensor noise
    MIN_INLIERS, MIN_RATIO, MIN_COVERAGE = 16, .45, .12
    MAX_ERROR_PX, SCALE_RANGE = 2.5, (.55, 1.8)

    def __init__(self, map_spec, tiles, root):
        self.geometry = MapGeometry(**map_spec["geometry"])
        self.sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=.015)
        self.cache = {}
        for tile in tiles:
            image = cv2.imread(str(root / tile["image"]))
            if image is None:
                raise FileNotFoundError(tile["image"])
            points, words = root_features(image, self.sift)
            self.cache[tile["id"]] = (cv2.KeyPoint_convert(points), words, image.shape[:2])

    def describe(self, frame):
        """Points in the pixels of the full frame, with their RootSIFT descriptors."""
        scale = min(1., self.MAX_EDGE / max(frame.shape[:2]))
        small = frame if scale == 1. else cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        points, words = root_features(small, self.sift)
        points = np.float32(cv2.KeyPoint_convert(points)).reshape(-1, 2)
        ratio = np.float32([frame.shape[1] / small.shape[1], frame.shape[0] / small.shape[0]])
        return (points + .5) * ratio - .5, words

    def match(self, frame, tile, altitude_m, camera, attitude=(0., 0., 0.), features=None):
        if altitude_m < .3 or max(abs(attitude[0]), abs(attitude[1])) > math.radians(25):
            return None
        h, w = frame.shape[:2]
        points, words = features if features is not None else self.describe(frame)
        tile_points, tile_words, shape = self.cache[tile["id"]]
        if words is None or tile_words is None or min(len(words), len(tile_words)) < self.MIN_INLIERS:
            return None
        rows, cols = two_way_pairs(words, tile_words)
        if len(rows) < self.MIN_INLIERS:
            return None
        source, target = points[rows], tile_points[cols]
        H, mask = cv2.findHomography(source, target, cv2.USAC_MAGSAC, 3., maxIters=5000, confidence=.999)
        if H is None or mask is None or not np.isfinite(H).all():
            return None
        agree = mask.ravel().astype(bool)
        inliers, ratio = int(agree.sum()), float(agree.mean())
        if inliers < self.MIN_INLIERS or ratio < self.MIN_RATIO:
            return None
        coverage = cv2.contourArea(cv2.convexHull(source[agree])) / (w * h)
        if coverage < self.MIN_COVERAGE:
            return None

        def project(p):
            return cv2.perspectiveTransform(np.float32(p).reshape(-1, 1, 2), H).reshape(-1, 2)

        center = project([[(w - 1) / 2, (h - 1) / 2]])[0]
        corners = project([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        if not np.isfinite(corners).all() or not cv2.isContourConvex(corners.astype(np.float32)):
            return None
        if not (-.5 <= center[0] < shape[1] - .5 and -.5 <= center[1] < shape[0] - .5):
            return None
        error = float(np.median(np.linalg.norm(project(source[agree]) - target[agree], axis=1)))
        if error > self.MAX_ERROR_PX:
            return None
        u0, v0, sx, sy = tile["pixel_transform"]
        g = self.geometry
        metres = np.array([g.width_m / g.width_px, g.height_m / g.height_px])
        # A wrong place can still give a tidy alignment, but rarely at the size the height predicts.
        footprint = float(np.linalg.norm((corners[1] - corners[0]) * [sx, sy] * metres))
        gsd = camera_gsd(altitude_m, camera["hfov_deg"], w)
        if not self.SCALE_RANGE[0] < footprint / (gsd * w) < self.SCALE_RANGE[1]:
            return None
        u, v = center * [sx, sy] + [u0, v0]
        if not (-.5 <= u < g.width_px - .5 and -.5 <= v < g.height_px - .5):
            return None
        north, east = ground_point_to_vehicle(*g.pixel_to_ne(u, v), altitude_m, *attitude, camera["lever_frd_m"])
        sigma = max(.15, error * float(max(np.array([sx, sy]) * metres)))
        to_map = np.array([[sx, 0, u0], [0, sy, v0], [0, 0, 1.]])
        return Fix(float(north), float(east), inliers, ratio, error, coverage, sigma, tile["id"], gsd, to_map @ H)

    def localize(self, frame, candidates, altitude, camera, attitude=(0., 0., 0.)):
        """The best accepted candidate, or None if nothing fits or two places fit about equally well."""
        features = self.describe(frame)
        fixes = [self.match(frame, tile, altitude, camera, attitude, features) for tile, _ in candidates]
        return self.choose(fixes)

    @staticmethod
    def choose(fixes):
        fixes = sorted((f for f in fixes if f), key=lambda f: f.inliers * f.coverage, reverse=True)
        if not fixes:
            return None
        best = fixes[0]
        if any(math.hypot(f.north - best.north, f.east - best.east) > .75 and f.inliers > .7 * best.inliers
               for f in fixes[1:]):
            return None
        return best
