"""Find a printed crosshair on the ground: a black cross on a white square of known size.

The height says how large the crosshair must look, so the photo is first redrawn from straight above at a
fixed scale. Then only its heading is unknown, and a cross looks the same again after a quarter turn.
"""
from collections import deque
from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class CrosshairConfig:
    side_m: float = .3
    line: float = .16             # Width of the black lines as a share of the side.
    metres_per_pixel: float = .015
    turns: int = 12
    min_likeness: float = .7      # 1 is a perfect copy.
    min_contrast: float = 25.     # Grey levels between the black and the white parts.


def crosshair_image(pixels, line=.16):
    """The crosshair to print: white square, black cross that stops short of the edge."""
    image = np.full((pixels, pixels), 255, np.uint8)
    half, middle, edge = pixels * line / 2, pixels / 2, pixels * .1
    a, b, c, d = (round(v) for v in (middle - half, middle + half, edge, pixels - edge))
    image[a:b, c:d] = image[c:d, a:b] = 0
    return image


class CrosshairFinder:
    def __init__(self, config=None):
        self.config = c = config or CrosshairConfig()
        side = c.side_m / c.metres_per_pixel
        fine = crosshair_image(400, c.line).astype(np.float32)
        size = math.ceil(side * 1.42) + 2
        self.patterns = []
        for i in range(c.turns):
            m = cv2.getRotationMatrix2D((199.5, 199.5), 90 * i / c.turns, side / 400)
            m[:, 2] += (size - 1) / 2 - 199.5
            turned = cv2.warpAffine(fine, m, (size, size), flags=cv2.INTER_AREA, borderValue=0)
            square = cv2.warpAffine(np.ones_like(fine), m, (size, size), flags=cv2.INTER_AREA)
            self.patterns.append((turned, (square > .99).astype(np.float32)))
        self.size = size

    def find(self, gray, camera, rotation, height):
        """Returns (metres north and east of the camera, likeness), or None.

        `camera` is the 3 × 3 lens matrix of `gray`. `rotation` turns camera directions into north, east, down.
        """
        c = self.config
        if height is None or height <= .2:
            return None
        h, w = gray.shape
        # Ground (north, east, 1) seen from the camera at `height` -> pixel.
        ground = camera @ rotation.T @ np.array([[1., 0, 0], [0, 1., 0], [0, 0, height]])
        corners = np.linalg.inv(ground) @ np.array([[0, w, w, 0], [0, 0, h, h], [1, 1, 1, 1.]])
        if (corners[2] <= 0).any():
            return None                     # The horizon is in the picture.
        corners = corners[:2] / corners[2]
        low, high = corners.min(1), corners.max(1)
        if (high - low > 12).any():
            return None
        scale = c.metres_per_pixel
        out = np.ceil((high - low) / scale).astype(int)
        if min(out) <= self.size:
            return None
        # Rows go north, columns go east.
        to_ground = np.array([[0, scale, low[0]], [scale, 0, low[1]], [0, 0, 1.]])
        shrink = height / camera[0, 0] / scale          # Ground pixels per photo pixel.
        source = cv2.GaussianBlur(gray, (0, 0), .4 / shrink) if shrink < .7 else gray
        above = cv2.warpPerspective(source, ground @ to_ground, (int(out[1]), int(out[0])), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        seen = cv2.warpPerspective(np.full_like(gray, 255), ground @ to_ground, (int(out[1]), int(out[0])), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        best = None
        for pattern, mask in self.patterns:
            score = cv2.matchTemplate(above.astype(np.float32), pattern, cv2.TM_CCOEFF_NORMED, mask=mask)
            score[~np.isfinite(score)] = -1
            _, value, _, (x, y) = cv2.minMaxLoc(score)
            if value <= 1.001 and (best is None or value > best[0]):
                best = value, x, y, pattern, mask, score
        if best is None or best[0] < c.min_likeness:
            return None
        value, x, y, pattern, mask, score = best
        window = above[y:y + self.size, x:x + self.size]
        inside = mask > 0
        if not (seen[y:y + self.size, x:x + self.size][inside] > 0).all():
            return None                     # Only partly in the photo.
        if window[inside & (pattern > 200)].mean() - window[inside & (pattern < 55)].mean() < c.min_contrast:
            return None
        spot = to_ground @ np.array([x + (self.size - 1) / 2, y + (self.size - 1) / 2, 1.])
        return spot[:2], float(value)


class Sightings:
    """Believes in a crosshair only after several photos put it in the same place."""

    def __init__(self, needed=5, within_m=.15, keep=30):
        self.needed, self.within_m = needed, within_m
        self.spots = deque(maxlen=keep)

    def add(self, spot):
        """Returns the agreed place, or None."""
        self.spots.append(np.asarray(spot, float))
        near = [s for s in self.spots if np.linalg.norm(s - self.spots[-1]) <= self.within_m]
        return np.median(near, axis=0) if len(near) >= self.needed else None
