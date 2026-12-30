"""Find the drone on an older map from the last few seconds of photos, not from one photo.

One photo of plain paving often holds too few details to match a map from another day. Optical flow
knows how the last photos lie next to each other, so they are joined into one north-up strip and
matched together. Two things the drone knows throw out most wrong pairs before they can do harm:

    heading and height   a detail must have about the same direction and size in both pictures
    rough position       only ground close to where flow says we are is searched

It needs a rough position, so it can't replace the network when the drone has no idea where it is.
Tested on recordings only. Not part of the flight program yet.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .fast_math import similarity
from .field_registration import root_features
from .ground_mapper import Solution


@dataclass(frozen=True)
class StripConfig:
    metres_per_pixel: float = .0067
    contrast: float = .003           # Low, because worn paving has only faint details.
    map_points: int = 60000
    strip_points: int = 4000
    heading_tolerance_deg: float = 25.
    size_tolerance: float = .6       # In doublings: 0.6 allows 1.5 times larger or smaller.
    ratio: float = .8
    agree_m: float = .04
    min_inliers: int = 14
    max_strip_px: int = 4000


@dataclass(frozen=True)
class StripFix:
    north: float
    east: float
    inliers: int
    ratio: float
    turn_deg: float                  # Heading error found by the match.
    scale: float                     # Above 1: the photos cover more ground than the height says.


@dataclass
class Features:
    points: np.ndarray
    words: np.ndarray
    angles: np.ndarray
    sizes: np.ndarray

    def pick(self, keep):
        return Features(self.points[keep], self.words[keep], self.angles[keep], self.sizes[keep])


def describe(picture, count, contrast, edge):
    """RootSIFT points of a picture whose unseen parts are black."""
    seen = cv2.erode((picture.max(2) > 0).astype(np.uint8), np.ones((edge, edge)))
    cells = max(2, picture.shape[1] // 90), max(2, picture.shape[0] // 90)
    gray = cv2.createCLAHE(3, cells).apply(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY))
    found, words = root_features(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
                                 cv2.SIFT_create(nfeatures=count, contrastThreshold=contrast))
    if words is None or not len(found):
        return Features(np.empty((0, 2), np.float32), np.empty((0, 128), np.float32), np.empty(0, np.float32), np.empty(0, np.float32))
    points = np.float32([p.pt for p in found])
    features = Features(points, np.float32(words), np.float32([p.angle for p in found]), np.float32([p.size for p in found]))
    return features.pick(seen[points[:, 1].astype(int), points[:, 0].astype(int)] > 0)


def join(views, camera, metres_per_pixel, max_px=4000):
    """North-up picture of all views, and the (north, east) of its pixel (0, 0).

    Every view needs its position, height and rotation. Newer photos cover older ones.
    """
    poses = np.zeros((len(views), 6))
    poses[:, :2] = [v.position for v in views]
    ground = Solution(views, camera, poses)
    h, w = views[0].image.shape[:2]
    corners = np.float64([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    quads = [ground.ground(i, corners) for i in range(len(views))]
    north, east = max(q[:, 0].max() for q in quads), min(q[:, 1].min() for q in quads)
    quads = [np.column_stack([q[:, 1] - east, north - q[:, 0]]) / metres_per_pixel for q in quads]
    size = np.ceil(np.max([q.max(0) for q in quads], 0)).astype(int) + 1
    if max(size) > max_px:
        raise ValueError("The strip is too long. Use fewer photos.")
    picture = np.zeros((size[1], size[0], 3), np.uint8)
    for view, quad in zip(views, quads):
        matrix = cv2.getPerspectiveTransform(np.float32(corners), np.float32(quad))
        shrink = math.sqrt(abs(np.linalg.det(matrix[:2, :2])))
        image = cv2.GaussianBlur(view.image, (0, 0), .4 / shrink) if shrink < .8 else view.image
        patch = cv2.warpPerspective(image, matrix, (int(size[0]), int(size[1])))
        inside = cv2.erode((patch.max(2) > 0).astype(np.uint8), np.ones((3, 3))) > 0
        picture[inside] = patch[inside]
    return picture, np.array([north, east])


class StripMatcher:
    def __init__(self, spec, picture=None, config=None):
        """`spec` is the map.json of tools/mapping/build_ground_map.py."""
        self.config = config or StripConfig()
        picture = cv2.imread(spec["image"]) if picture is None else picture
        if picture is None:
            raise FileNotFoundError(spec["image"])
        g, step = spec["geometry"], self.config.metres_per_pixel
        scale = g["width_m"] / g["width_px"] / step
        picture = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        north, east = spec.get("centre_north_east_m", (0., 0.))
        self.corner = np.array([north + g["height_m"] / 2, east - g["width_m"] / 2])   # North-west corner of the map.
        self.map = describe(picture, self.config.map_points, self.config.contrast, 9)

    def find(self, views, camera, guess, radius_m=1.2):
        """Position of the newest view, or None. `guess` is its rough (north, east) on the map."""
        c = self.config
        picture, corner = join(views, camera, c.metres_per_pixel, c.max_strip_px)
        strip = describe(picture, c.strip_points, c.contrast, 5)
        newest, guess = np.asarray(views[-1].position, float), np.asarray(guess, float)
        to_px = lambda p, start: np.array([p[1] - start[1], start[0] - p[0]]) / c.metres_per_pixel
        middle, expected = to_px(newest, corner), to_px(guess, self.corner)
        found = self._align(strip, middle, expected, radius_m / c.metres_per_pixel)
        if found is None:
            return None
        matrix, inliers, ratio = found
        x, y = matrix @ [*middle, 1]
        return StripFix(float(self.corner[0] - y * c.metres_per_pixel), float(self.corner[1] + x * c.metres_per_pixel),
                        inliers, ratio, math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])), math.hypot(matrix[0, 0], matrix[1, 0]))

    def _align(self, strip, middle, expected, radius):
        c = self.config
        if len(strip.points) < c.min_inliers:
            return None
        where = strip.points - np.float32(middle - expected)   # Where each detail should be on the map.
        near = ((self.map.points > where.min(0) - radius) & (self.map.points < where.max(0) + radius)).all(1)
        ground = self.map.pick(near)
        if len(ground.points) < c.min_inliers:
            return None
        score = similarity(strip.words, ground.words)
        turn = np.abs((strip.angles[:, None] - ground.angles[None] + 180) % 360 - 180)
        size = np.abs(np.log2(strip.sizes[:, None] / ground.sizes[None]))
        far = ((where[:, None] - ground.points[None]) ** 2).sum(2) > radius ** 2
        score[(turn > c.heading_tolerance_deg) | (size > c.size_tolerance) | far] = -1
        rows = np.arange(len(score))
        best = score.argmax(1)
        top = score[rows, best]
        back = score.argmax(0)[best] == rows
        # The same spot described at another size is not a rival, so skip what lies next to the best.
        rival = np.array([np.where(np.abs(ground.points - ground.points[b]).max(1) < 6, -1, row).max()
                          for row, b in zip(score, best)])
        keep = back & (top > 0) & (1 - top < c.ratio ** 2 * (1 - rival))
        first, second = strip.points[keep], ground.points[best[keep]]
        if len(first) < c.min_inliers:
            return None
        # Heading and size are nearly right already, so good pairs agree on one shift.
        shift = second - first
        slack = .12 / c.metres_per_pixel + .12 * np.linalg.norm(first - middle, axis=1)
        votes = (np.linalg.norm(shift[:, None] - shift[None], axis=2) < slack[None]).sum(1)
        agree = np.linalg.norm(shift - shift[votes.argmax()], axis=1) < slack
        if agree.sum() < c.min_inliers:
            return None
        matrix, mask = cv2.estimateAffinePartial2D(np.float32(first[agree]), np.float32(second[agree]), maxIters=20000,
                                                   confidence=.999, ransacReprojThreshold=c.agree_m / c.metres_per_pixel)
        if matrix is None or mask.sum() < c.min_inliers:
            return None
        if not .75 < math.hypot(matrix[0, 0], matrix[1, 0]) < 1.33 or abs(math.atan2(matrix[1, 0], matrix[0, 0])) > math.radians(20):
            return None
        return matrix, int(mask.sum()), float(mask.sum() / len(first))
