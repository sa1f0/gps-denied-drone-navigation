"""Draw a map of flat ground while the camera moves, from pictures alone.

It needs no Pixhawk, height or heading, so it also works with a camera held in the hand. The camera has
to look straight down at a fairly flat surface with some texture.

    1. SIFT and RANSAC compare each picture with a saved one (a keyframe). That gives its place.
    2. When the overlap gets small, the picture becomes a new keyframe.
    3. A new keyframe is also compared with older ones nearby. A match there is a loop closure.
    4. All keyframes are then solved together, and the map is drawn again.
    5. If the place stays lost, a new piece of map is started. It is joined to the old one when they meet.

Each keyframe is placed by a shift, a turn and a size. Written as complex numbers, a point p of the picture
lies at a * p + b on the map. Two pictures of the same spot give a1 * p1 + b1 = a2 * p2 + b2. That is linear,
so step 4 is one small least-squares problem without a starting guess.

Tilt is not modelled. A few degrees make the edges fit less well.
"""
from dataclasses import dataclass, field
import math
import time

import cv2
import numpy as np

from .field_registration import root_features
from .registration_verified import two_way_pairs


@dataclass(frozen=True)
class LiveConfig:
    width: int = 480                  # Pictures are shrunk to this width.
    points: int = 700
    contrast: float = .015            # Lower finds fainter details, such as those of worn paving.
    min_inliers: int = 18
    min_ratio: float = .4
    new_keyframe_overlap: float = .6
    loop_overlap: float = .25         # Older keyframes expected to share this much are compared.
    search_when_lost: int = 6         # Old keyframes tried per picture while lost.
    new_piece_after: int = 5          # Lost pictures in a row before a new piece is started.
    max_keyframes: int = 400
    max_stretch: float = 1.6          # Largest change of size between two pictures.
    refuse_px: float = 12.            # A loop that still disagrees this much after solving is dropped.


@dataclass
class Keyframe:
    image: np.ndarray
    points: np.ndarray                # Complex: right + i * down, from the middle of the picture.
    words: np.ndarray
    seconds: float


@dataclass
class Link:
    a: int
    b: int
    first: np.ndarray
    second: np.ndarray


@dataclass
class Place:
    state: str                        # "tracking", "new keyframe", "new piece" or "lost"
    a: complex = 0j
    b: complex = 0j
    inliers: int = 0
    keyframe: int = -1
    loops: int = 0
    work_ms: float = 0.


@dataclass
class LiveMap:
    config: LiveConfig = field(default_factory=LiveConfig)
    metres_per_pixel: float = 0.      # Of the first picture. Zero if the height is unknown.

    def __post_init__(self):
        self.sift = cv2.SIFT_create(self.config.points, contrastThreshold=self.config.contrast)
        self.keyframes, self.links = [], []
        self.a, self.b = np.zeros(0, complex), np.zeros(0, complex)
        self.piece = np.zeros(0, int)  # Which piece of map each keyframe belongs to.
        self.current, self.loops, self.dropped, self.next_search, self.lost_for, self.joins = 0, 0, 0, 0, 0, 0
        self.last = Place("lost")

    # --- comparing two pictures ---------------------------------------------------------------

    def _describe(self, image):
        points, words = root_features(image, self.sift)
        if words is None or len(points) < self.config.min_inliers:
            return None
        xy = np.float64([p.pt for p in points]) - (np.array(image.shape[1::-1]) - 1) / 2
        return xy[:, 0] + 1j * xy[:, 1], words

    def _compare(self, old, points, words):
        """(a, b) that puts the new picture on the old one, with the points that agree."""
        c = self.config
        rows, cols = two_way_pairs(old.words, words)
        if len(rows) < c.min_inliers:
            return None
        first, second = old.points[rows], points[cols]
        pack = lambda z: np.float32(np.column_stack([z.real, z.imag]))
        # The homography allows for tilt, so good points aren't lost. The place only uses shift, turn and size.
        matrix, mask = cv2.findHomography(pack(second), pack(first), cv2.USAC_MAGSAC, 3., maxIters=2000, confidence=.999)
        if matrix is None or mask.sum() < c.min_inliers or mask.mean() < c.min_ratio:
            return None
        good = mask.ravel() > 0
        first, second = first[good], second[good]
        if np.ptp(second.real) * np.ptp(second.imag) < .05 * old.image.shape[0] * old.image.shape[1]:
            return None
        m, n = first.mean(), second.mean()
        a = (np.conj(second - n) * (first - m)).sum() / (abs(second - n) ** 2).sum()
        if not 1 / c.max_stretch < abs(a) < c.max_stretch or np.median(abs(a * (second - n) - first + m)) > 6:
            return None
        return a, m - a * n, first, second

    def _overlap(self, a1, b1, a2, b2):
        """Rough share of the second picture that the first one also saw."""
        h, w = self.keyframes[0].image.shape[:2]
        x, y = np.meshgrid(np.linspace(-.45, .45, 7) * w, np.linspace(-.45, .45, 5) * h)
        p = (a2 * (x + 1j * y).ravel() + b2 - b1) / a1
        return float(((abs(p.real) < w / 2) & (abs(p.imag) < h / 2)).mean())

    # --- the map ------------------------------------------------------------------------------

    def _solve(self):
        """Least squares over every keyframe's a and b. The first one of each piece stays where it is."""
        n = len(self.keyframes)
        normal = np.zeros((2 * n, 2 * n), complex)
        for l in self.links:
            rows = np.column_stack([l.first, np.ones(len(l.first)), -l.second, -np.ones(len(l.first))])
            where = np.array([2 * l.a, 2 * l.a + 1, 2 * l.b, 2 * l.b + 1])
            normal[np.ix_(where, where)] += rows.conj().T @ rows
        x = np.column_stack([self.a, self.b]).ravel()
        first = np.unique(self.piece, return_index=True)[1]
        fixed = np.isin(np.arange(2 * n) // 2, first)
        x[~fixed] = np.linalg.solve(normal[np.ix_(~fixed, ~fixed)], -normal[np.ix_(~fixed, fixed)] @ x[fixed])
        self.a, self.b = x[::2], x[1::2]

    def _gap(self, l):
        return float(np.median(abs(self.a[l.a] * l.first + self.b[l.a] - self.a[l.b] * l.second - self.b[l.b])))

    def _add(self, image, points, words, seconds, a, b, link):
        self.piece = np.append(self.piece, self.piece[link.a] if link else self.piece.max(initial=-1) + 1)
        self.keyframes.append(Keyframe(image, points, words, seconds))
        self.a, self.b = np.append(self.a, a), np.append(self.b, b)
        self.current = n = len(self.keyframes) - 1
        if link is None:
            return 0
        self.links.append(link)
        near = [(self._overlap(self.a[i], self.b[i], a, b), i) for i in np.flatnonzero(self.piece[:n] == self.piece[n]) if i != link.a]
        loops = []
        for share, i in sorted(near, reverse=True)[:4]:
            if share < self.config.loop_overlap:
                break
            found = self._compare(self.keyframes[i], points, words)
            if found:
                loops.append(Link(i, n, spread(found[2]), found[3][spread_index(found[2])]))
        if loops:
            before = self.a.copy(), self.b.copy()
            self.links += loops
            self._solve()
            wrong = [l for l in loops if self._gap(l) > self.config.refuse_px]
            if wrong:                 # Go back, then keep only the loops that fit.
                self.dropped += len(wrong)
                self.links = [l for l in self.links if all(l is not w for w in wrong)]
                self.a, self.b = before
                if len(wrong) < len(loops):
                    self._solve()
        kept = sum(any(l is k for k in self.links) for l in loops)
        self.loops += kept
        self._join(n)
        return kept

    def _join(self, n):
        """Look for keyframe n in the other pieces, a few keyframes at a time."""
        others = np.flatnonzero(self.piece[:n] != self.piece[n])
        for k in range(min(self.config.search_when_lost, len(others))):
            i = int(others[(self.next_search + k) % len(others)])
            found = self._compare(self.keyframes[i], self.keyframes[n].points, self.keyframes[n].words)
            if not found:
                continue
            old, new = sorted((self.piece[i], self.piece[n]))
            # The place of n on the piece of i, and from that the move of one whole piece onto the other.
            a, b = self.a[i] * found[0], self.a[i] * found[1] + self.b[i]
            turn = a / self.a[n]
            shift = b - turn * self.b[n]
            if old == self.piece[n]:
                turn, shift = 1 / turn, -shift / turn
            move = self.piece == new
            self.a[move], self.b[move] = turn * self.a[move], turn * self.b[move] + shift
            self.piece[move] = old
            keep = spread_index(found[2])
            self.links.append(Link(i, n, found[2][keep], found[3][keep]))
            self.joins += 1
            self._solve()
            return
        self.next_search += self.config.search_when_lost

    def add(self, image, seconds=0.):
        """Place one BGR picture. Returns its Place on the map."""
        began, c = time.perf_counter(), self.config
        scale = c.width / image.shape[1]
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else image
        seen, place = self._describe(image), Place("lost")
        if seen and not self.keyframes:
            self._add(image, *seen, seconds, 1 + 0j, 0j, None)
            place = Place("new keyframe", 1 + 0j, 0j, len(seen[0]), 0)
        elif seen:
            place = self._place(image, *seen, seconds)
        self.lost_for = self.lost_for + 1 if place.state == "lost" else 0
        if seen and self.lost_for > self.config.new_piece_after and len(self.keyframes) < self.config.max_keyframes:
            self._add(image, *seen, seconds, 1 + 0j, 0j, None)
            place, self.lost_for = Place("new piece", 1 + 0j, 0j, len(seen[0]), self.current), 0
        place.work_ms = (time.perf_counter() - began) * 1000
        self.last = place
        return place

    def _place(self, image, points, words, seconds):
        c, n = self.config, len(self.keyframes)
        order = [self.current]
        if self.last.state == "lost":   # Go through all keyframes, a few at a time.
            order += [(self.next_search + i) % n for i in range(min(c.search_when_lost, n))]
            self.next_search = (self.next_search + c.search_when_lost) % n
        elif self.last.keyframe >= 0:   # The nearest others, in case the camera went back.
            near = np.argsort(np.where(self.piece == self.piece[self.current], abs(self.b - self.last.b), np.inf))
            order += [i for i in near[:3] if i != self.current and self.piece[i] == self.piece[self.current]][:2]
        for i in dict.fromkeys(int(i) for i in order):
            found = self._compare(self.keyframes[i], points, words)
            if not found:
                continue
            a, b = self.a[i] * found[0], self.a[i] * found[1] + self.b[i]
            self.current = i
            if n < c.max_keyframes and max(self._overlap(self.a[j], self.b[j], a, b) for j in np.flatnonzero(self.piece == self.piece[i])) < c.new_keyframe_overlap:
                keep = spread_index(found[2])
                loops = self._add(image, points, words, seconds, a, b, Link(i, n, found[2][keep], found[3][keep]))
                return Place("new keyframe", self.a[-1], self.b[-1], len(found[2]), n, loops)
            return Place("tracking", a, b, len(found[2]), i)
        return Place("lost")

    def picture(self, size=(1000, 800), margin=20):
        """The current piece of map drawn to fit, with the camera's latest view. Also returns metres per pixel, or None."""
        out = np.full((size[1], size[0], 3), 32, np.uint8)
        if not self.keyframes:
            return out, None
        h, w = self.keyframes[0].image.shape[:2]
        box = np.array([-w - 1j * h, w - 1j * h, w + 1j * h, -w + 1j * h]) / 2
        here = np.flatnonzero(self.piece == self.piece[self.current])
        corners = self.a[here, None] * box + self.b[here, None]
        low = corners.real.min() + 1j * corners.imag.min()
        wide, high = np.ptp(corners.real), np.ptp(corners.imag)
        zoom = min((size[0] - 2 * margin) / wide, (size[1] - 2 * margin) / high)
        shift = margin * (1 + 1j) - low * zoom
        for frame, a, b in zip([self.keyframes[i] for i in here], self.a[here] * zoom, self.b[here] * zoom + shift):
            matrix = np.array([[a.real, -a.imag, b.real], [a.imag, a.real, b.imag]])
            matrix[:, 2] -= matrix[:, :2] @ [(w - 1) / 2, (h - 1) / 2]
            image = frame.image
            if abs(a) < .7:
                image = cv2.GaussianBlur(image, (0, 0), .4 / abs(a))
            q = (a * box + b)
            x, y = max(0, int(q.real.min())), max(0, int(q.imag.min()))
            dw, dh = min(size[0], int(q.real.max()) + 2) - x, min(size[1], int(q.imag.max()) + 2) - y
            matrix[:, 2] -= [x, y]
            patch = cv2.warpAffine(image, matrix, (dw, dh))
            seen = cv2.warpAffine(np.full((h, w), 255, np.uint8), matrix, (dw, dh)) > 254
            out[y:y + dh, x:x + dw][seen] = patch[seen]
        if self.last.state != "lost":
            q = (self.last.a * box + self.last.b) * zoom + shift
            cv2.polylines(out, [np.int32(np.column_stack([q.real, q.imag]))], True, (60, 220, 255), 2, cv2.LINE_AA)
        known = self.metres_per_pixel and self.piece[self.current] == 0
        return out, self.metres_per_pixel / zoom if known else None


def spread_index(points, count=40):
    """Up to `count` points taken evenly from the list, which SIFT gives in no special order of place."""
    return np.arange(len(points)) if len(points) <= count else np.linspace(0, len(points) - 1, count).astype(int)


def spread(points, count=40):
    return points[spread_index(points, count)]


def ground_width(height_m, hfov_deg=66.):
    return 2 * height_m * math.tan(math.radians(hfov_deg) / 2)
