"""SLAM over flat ground: optical flow carries the position, SIFT and RANSAC correct it.

This is the second version of live_map.py, which stays as it was. What differs:

    live_map.py   SIFT and RANSAC only. If one fast or blurred picture can't be matched, the place is lost.
    this file     Optical flow says how far the camera moved since the last picture. That carries the place
                  over pictures SIFT can't match, joins them into the map with a weak link, and tells SIFT
                  where to look. When everything is lost, all saved pictures are searched at once.

Saved pictures (keyframes) are chosen by overlap, not by time, so standing still costs no memory. Each keeps
its SIFT points in one byte per number and a small JPEG, together about 0.2 MB.

Every picture has flat ground coordinates p = north + i * east, in metres from the point under the camera.
A place (a, b) puts them on the map as a * p + b: b is where the camera is, a turns and stretches. With a
known height and heading, a stays near 1. Without them, the first picture sets the direction and size.

    link from SIFT    a1 * p1 + b1 = a2 * p2 + b2    for ground points seen in both pictures
    link from flow    a2 = a1 * da,  b2 = b1 + a1 * db

All places are then solved together by least squares.
"""
from dataclasses import dataclass, field
import math
import time

import cv2
import numpy as np

from .fast_math import similarity
from .field_registration import root_features
from .registration_verified import two_way_pairs

ONE = (1 + 0j, 0j)


def compose(first, step):
    """The place reached from `first` after `step`, both as (a, b)."""
    return first[0] * step[0], first[0] * step[1] + first[1]


def between(first, second):
    """The step that leads from `first` to `second`."""
    return second[0] / first[0], (second[1] - first[1]) / first[0]


def plane(camera, height=1., rotation=None):
    """Matrix from pixels to [north, east, 1] on the ground. Without a rotation, the picture's top is north."""
    if rotation is None:
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    ray = np.asarray(rotation) @ np.linalg.inv(camera)
    return np.vstack([ray[:2] * height, ray[2:]])


def on_ground(matrix, points):
    p = np.column_stack([points, np.ones(len(points))]) @ matrix.T
    return (p[:, 0] + 1j * p[:, 1]) / p[:, 2]


@dataclass(frozen=True)
class SlamConfig:
    width: int = 480                  # Pictures are shrunk to this width.
    points: int = 700
    contrast: float = .015
    min_inliers: int = 16
    min_ratio: float = .35
    crowd: int = 32                   # With this many agreeing points, a smaller share is enough: the rest may be
    crowd_ratio: float = .12          # leaves or grit blown about by the propellers.
    sure_inliers: int = 30            # Enough to believe a place that flow can't confirm.
    new_keyframe_overlap: float = .6
    loop_overlap: float = .25
    loop_tries: int = 4
    recognise_words: int = 150        # Strongest points of each keyframe used to recognise a place.
    recognise_tries: int = 5
    new_piece_after: int = 5
    max_keyframes: int = 600
    max_stretch: float = 1.6
    pixel_sigma: float = 1.5
    height_sigma: float = .02         # How far a measured height and heading are trusted.
    heading_sigma: float = math.radians(2)
    lean_sigma: float = .03           # With a Pixhawk: how far the camera may lean from what is believed, in radians,
    warp_sigma: float = .01           # and any other false turn or growth between two photos.
    steady_sigma: float = .15         # Hand-held: how much the height usually varies.
    refuse_px: float = 12.
    gate: float = 4.                  # A loop may not disagree with flow by more than this many sigmas...
    gate_m: float = .25               # ...plus this much.


@dataclass
class Keyframe:
    jpeg: bytes
    matrix: np.ndarray                # Pixels of the shrunk picture to ground.
    points: np.ndarray
    words: np.ndarray                 # RootSIFT in one byte per number.
    seconds: float
    pixel: float                      # Metres per pixel.
    height_known: bool = True         # False if the height was carried on from an earlier reading.

    def full_words(self):
        return self.words.astype(np.float32) / 255


@dataclass
class Link:
    a: int
    b: int
    first: np.ndarray | None = None   # Ground points seen by both...
    second: np.ndarray | None = None
    step: tuple | None = None         # ...or the movement flow measured,
    sigma: tuple = (.03, .05)         # with the error of its turn and of its distance.


@dataclass
class Moved:
    """Movement since the last picture given to the map. sigma: error of the turn or size, and of the distance."""
    step: tuple = ONE
    sigma: tuple = (.02, .03)


@dataclass
class Place:
    state: str                        # tracking, carried, new keyframe, found again, new piece or lost
    a: complex = 1 + 0j
    b: complex = 0j
    inliers: int = 0
    keyframe: int = -1
    piece: int = -1
    loops: int = 0
    sigma_m: float = 0.
    work_ms: float = 0.
    base: tuple = ONE                 # The place as seen from its keyframe.

    @property
    def known(self):
        return self.state != "lost"


@dataclass
class Match:
    a: complex
    b: complex
    first: np.ndarray
    second: np.ndarray

    @property
    def inliers(self):
        return len(self.first)


def spread(count, wanted=40):
    return np.arange(count) if count <= wanted else np.linspace(0, count - 1, wanted).astype(int)


@dataclass
class SlamMap:
    config: SlamConfig = field(default_factory=SlamConfig)
    metric: bool = False              # True if pictures come with a measured heading and, mostly, height.
    steady: bool = False              # Without a Pixhawk: the camera is carried at about the same height.

    def __post_init__(self):
        c = self.config
        self.sift = cv2.SIFT_create(c.points, contrastThreshold=c.contrast)
        self.keyframes, self.links = [], []
        self.a, self.b, self.piece = np.zeros(0, complex), np.zeros(0, complex), np.zeros(0, int)
        self.short = np.zeros((0, 128), np.float32)       # The strongest points of all keyframes...
        self.short_of = np.zeros(0, int)                  # ...and the keyframe each belongs to.
        self.last, self.view = Place("lost"), None
        self.since, self.lost_for = (0., 0.), 0           # Error added by flow since the last SIFT match.
        self.counts = dict(loops=0, refused_loops=0, joins=0, found_again=0, carried=0, unsure=0)
        self.version = 0                                  # Goes up whenever earlier places move.

    # --- comparing two pictures ---------------------------------------------------------------

    def _describe(self, image):
        points, words = root_features(image, self.sift)
        if words is None or len(points) < self.config.min_inliers:
            return None
        order = np.argsort([-p.response for p in points])
        return np.float64([points[i].pt for i in order]), words[order]

    def _compare(self, old, ground, words, pixel):
        """How the new picture lies on the old one, or None."""
        c = self.config
        rows, cols = two_way_pairs(old.full_words(), words)
        if len(rows) < c.min_inliers:
            return None
        first, second, size = old.points[rows], ground[cols], max(old.pixel, pixel)
        pack = lambda z: np.float32(np.column_stack([z.real, z.imag]) / size)
        # The homography allows for tilt, so good points aren't lost. The place only uses shift, turn and size.
        matrix, mask = cv2.findHomography(pack(second), pack(first), cv2.USAC_MAGSAC, 3., maxIters=2000, confidence=.999)
        if matrix is None or mask.sum() < c.min_inliers or mask.mean() < (c.crowd_ratio if mask.sum() >= c.crowd else c.min_ratio):
            return None
        good = mask.ravel() > 0
        first, second = first[good], second[good]
        if np.ptp(second.real) * np.ptp(second.imag) < .04 * self.area * pixel ** 2:
            return None
        m, n = first.mean(), second.mean()
        a = (np.conj(second - n) * (first - m)).sum() / (abs(second - n) ** 2).sum()
        if not 1 / c.max_stretch < abs(a) < c.max_stretch or np.median(abs(a * (second - n) - first + m)) > 6 * size:
            return None
        return Match(a, m - a * n, first, second)

    def _overlap(self, others, place, matrix):
        """Rough share of this view that each of the other keyframes also saw."""
        w, h = self.size
        x, y = np.meshgrid(np.linspace(.05, .95, 7) * w, np.linspace(.05, .95, 5) * h)
        spots = place[0] * on_ground(matrix, np.column_stack([x.ravel(), y.ravel()])) + place[1]
        shares = np.zeros(len(others))
        reach = abs(self.b[others] - place[1])
        for n in np.flatnonzero(reach < 2.5 * w * max(self.pixel_now, 1e-9) * abs(place[0])):
            k = self.keyframes[others[n]]
            p = (spots - self.b[others[n]]) / self.a[others[n]]
            q = np.column_stack([p.real, p.imag, np.ones(len(p))]) @ np.linalg.inv(k.matrix).T
            u = q[:, :2] / q[:, 2:]
            shares[n] = ((u > 0) & (u < [w, h])).all(1).mean()
        return shares

    def _recognise(self, words):
        """Keyframes that look most like this picture, compared with all of them at once."""
        if not len(self.short):
            return []
        score = similarity(words[:300], self.short)
        best = score.argmax(1)
        sure = score[np.arange(len(best)), best] > .85
        votes = np.bincount(self.short_of[best[sure]], minlength=len(self.keyframes))
        order = np.argsort(-votes)[:self.config.recognise_tries]
        return [int(i) for i in order if votes[i] >= 3]

    # --- the map ------------------------------------------------------------------------------

    def _equations(self):
        """One Gauss-Newton step: normal matrix and right side for a small change of every place.

        Every error is measured in the first picture's own frame. Measured on the map instead, the errors
        could be made smaller just by shrinking the map, and it would shrink a little with every solve.
        A place changes as a -> a * exp(alpha), b -> b + a * beta. All of it is linear in complex numbers.
        """
        c, n = self.config, len(self.keyframes)
        normal, right = np.zeros((2 * n, 2 * n), complex), np.zeros(2 * n, complex)
        real, real_right = np.zeros((4 * n, 4 * n)), np.zeros(4 * n)
        for l in self.links:
            ratio, away = between((self.a[l.a], self.b[l.a]), (self.a[l.b], self.b[l.b]))
            if l.step is None:
                pixel = max(self.keyframes[l.a].pixel, self.keyframes[l.b].pixel)
                rows, error, weight, turned = self._photo_rows(ratio, away, l.first, l.second, pixel)
            else:
                turn, far = ratio / (l.step[0] * l.sigma[0]), 1 / l.sigma[1]
                rows = np.array([[-turn, 0, turn, 0], [-away * far, -far, 0, ratio * far]])
                error = np.array([turn - 1 / l.sigma[0], (away - l.step[1]) * far])
            where = np.array([2 * l.a, 2 * l.a + 1, 2 * l.b, 2 * l.b + 1])
            if self.metric and l.step is None:
                block, side = self._leaning(rows, error, weight, turned, away, pixel)
                places = (2 * where[:, None] + [0, 1]).ravel()
                real[np.ix_(places, places)] += block
                real_right[places] -= side
                continue
            normal[np.ix_(where, where)] += rows.conj().T @ rows
            right[where] -= rows.conj().T @ error
        if not (self.metric or self.steady):
            return normal, right
        # Height and heading are trusted differently, so real and imaginary parts are solved separately.
        real[::2, ::2] += normal.real
        real[1::2, 1::2] += normal.real
        real[1::2, ::2] += normal.imag
        real[::2, 1::2] -= normal.imag
        right = real_right + np.column_stack([right.real, right.imag]).ravel()
        log, sigma = np.log(self.a), np.array([c.height_sigma, c.heading_sigma]) if self.metric else np.array([c.steady_sigma, np.inf])
        error = np.column_stack([log.real, log.imag])
        # A reading that is far off, such as from a height sensor out of reach, counts less.
        weights = (np.minimum(1, 2 * sigma / np.maximum(abs(error), 1e-9)) if self.metric else 1.) / sigma ** 2 * np.ones_like(error)
        weights[:, 0] *= [k.height_known for k in self.keyframes]
        at = np.arange(4 * n).reshape(-1, 4)[:, :2]
        real[at, at] += weights
        right[at] -= weights * error
        return real, right

    def _photo_rows(self, ratio, away, first, second, pixel):
        # Points of one picture share their errors, so 40 of them don't count as 40 measurements.
        weight = 1 / (self.config.pixel_sigma * pixel * math.sqrt(len(first) / 6))
        turned, one = ratio * second, np.ones(len(first))
        rows = weight * np.column_stack([-(turned + away), -one, turned, ratio * one])
        return rows, weight * (turned + away - first), weight, turned

    def _leaning(self, rows, error, weight, turned, away, pixel):
        """A photo link as real numbers, when the camera may lean a little more than believed.

        Ground at c, measured from halfway between the two photos, then seems to move by ((c.o) d + (d.o) c) / height,
        with d the way flown and o the lean. That looks like turning and climbing. Without allowing for it every link
        adds the same small false turn, and the whole path bends.
        """
        c, middle = self.config, turned + away / 2
        height = .8 * self.size[0] * pixel     # Good enough here.
        ways = np.column_stack([(middle.real * away + away.real * middle) * c.lean_sigma / height,
                                (middle.imag * away + away.imag * middle) * c.lean_sigma / height,
                                middle * c.warp_sigma, 1j * middle * c.warp_sigma]) * weight
        flat = lambda z: np.stack([z.real, z.imag], 1).reshape(2 * len(z), *z.shape[1:])
        full = np.empty((2 * len(rows), 8))
        full[:, ::2], full[:, 1::2] = flat(rows), flat(1j * rows)
        ways, error = flat(ways), flat(error)
        # Take out what those four effects could explain, as far as they are likely.
        inner = np.linalg.solve(np.eye(4) + ways.T @ ways, ways.T @ np.column_stack([full, error]))
        rest = np.column_stack([full, error]) - ways @ inner
        return full.T @ rest[:, :8], full.T @ rest[:, 8]

    def _settle(self, i, found):
        """The new picture's place, from its match with keyframe i. With a Pixhawk, heading and height have a say too.

        Taken straight from the match, a small false turn would add up until the next solve.
        """
        c, base = self.config, (self.a[i], self.b[i])
        a, b = compose(base, (found.a, found.b))
        if not self.metric:
            return a, b
        keep, pixel = spread(found.inliers), max(self.keyframes[i].pixel, self.pixel_now)
        sigma = np.array([c.height_sigma if self.height_known else 1e3, c.heading_sigma])
        for _ in range(4):
            ratio, away = between(base, (a, b))
            rows, error, weight, turned = self._photo_rows(ratio, away, found.first[keep], found.second[keep], pixel)
            block, side = self._leaning(rows, error, weight, turned, away, pixel)
            block, side, off = block[4:, 4:], side[4:], np.array([np.log(a).real, np.log(a).imag])
            trust = np.minimum(1, 2 * sigma / np.maximum(abs(off), 1e-9)) / sigma ** 2
            block[[0, 1], [0, 1]] += trust
            side[:2] += trust * off
            u = -np.linalg.solve(block, side)
            a, b = a * np.exp(np.clip(u[0], -.5, .5) + 1j * u[1]), b + a * complex(u[2], u[3])
            if abs(u).max() < 1e-5:
                break
        return a, b

    def _free(self):
        """Which unknowns may change. The first picture of a piece holds everything that isn't measured."""
        first = np.unique(self.piece, return_index=True)[1]
        if not (self.metric or self.steady):
            return ~np.isin(np.arange(2 * len(self.piece)) // 2, first)
        free = np.ones((len(self.piece), 4), bool)
        free[first, 1:] = False
        known = np.array([k.height_known for k in self.keyframes])
        free[first, 0] = [known[self.piece == self.piece[i]].any() for i in first]
        free[first, 1] = self.metric & free[first, 0]
        return free.ravel()

    def _solve(self):
        free = self._free()
        for _ in range(4):
            normal, right = self._equations()
            change = np.zeros(len(free), normal.dtype)
            change[free] = np.linalg.solve(normal[np.ix_(free, free)], right[free])
            if normal.dtype == float:
                change = change[::2] + 1j * change[1::2]
            alpha, beta = change[::2], change[1::2]
            self.a, self.b = self.a * np.exp(np.clip(alpha.real, -.5, .5) + 1j * alpha.imag), self.b + self.a * beta
            if abs(change).max() < 1e-4:
                break
        self.version += 1

    def _bad(self, l):
        """True if a link doesn't fit the solved map."""
        if l.step is None:
            gap = np.median(abs(self.a[l.a] * l.first + self.b[l.a] - self.a[l.b] * l.second - self.b[l.b]))
            return gap / abs(self.a[l.a]) > self.config.refuse_px * max(self.keyframes[l.a].pixel, self.keyframes[l.b].pixel)
        a, b = between((self.a[l.a], self.b[l.a]), (self.a[l.b], self.b[l.b]))
        return abs(b - l.step[1]) > self.config.gate * l.sigma[1] + self.config.gate_m

    def _try_links(self, links):
        """Add links, solve, and take back those that don't fit. Returns the ones kept."""
        before, kept = (self.a.copy(), self.b.copy()), list(links)
        fine = [l for l in self.links if not self._bad(l)]
        self.links += links
        self._solve()
        # A wrong loop bends the map elsewhere too, so old links that fitted must still fit.
        if any(self._bad(l) for l in links) or any(self._bad(l) for l in fine):
            self.links = self.links[:-len(links)]
            self.a, self.b = before
            kept = []
            if len(links) > 1:
                for l in links:
                    kept += self._try_links([l])
        return kept

    def _add(self, view, place, links):
        image, matrix, points, words, seconds = view
        n = len(self.keyframes)
        self.piece = np.append(self.piece, self.piece[links[0].a] if links else self.piece.max(initial=-1) + 1)
        jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
        self.keyframes.append(Keyframe(jpeg, matrix, points, np.uint8(np.rint(words * 255)), seconds, self.pixel_now, self.height_known))
        self.a, self.b = np.append(self.a, place[0]), np.append(self.b, place[1])
        strongest = words[:self.config.recognise_words]
        self.short = np.vstack([self.short, strongest])
        self.short_of = np.append(self.short_of, np.full(len(strongest), n))
        self.links += links
        return n

    def _loops(self, n, view, done):
        """Compare a new keyframe with older ones it should overlap, and with the other pieces."""
        c, k = self.config, self.keyframes[n]
        others = np.flatnonzero(self.piece[:n] == self.piece[n])
        others = others[~np.isin(others, done)]
        shares = self._overlap(others, (self.a[n], self.b[n]), k.matrix)
        links = []
        for i in np.argsort(-shares)[:c.loop_tries]:
            if shares[i] < c.loop_overlap:
                break
            found = self._compare(self.keyframes[others[i]], k.points, view[3], k.pixel)
            if found:
                keep = spread(found.inliers)
                links.append(Link(int(others[i]), n, found.first[keep], found.second[keep]))
        # Far drift can hide a loop from the overlap test, so ask the recogniser as well.
        for i in self._recognise(view[3]):
            if i == n or i in done or any(l.a == i for l in links):
                continue
            found = self._compare(self.keyframes[i], k.points, view[3], k.pixel)
            if not found or found.inliers < c.sure_inliers:
                continue
            keep = spread(found.inliers)
            link = Link(i, n, found.first[keep], found.second[keep])
            if self.piece[i] == self.piece[n]:
                links.append(link)
            else:
                self._join(link, found)
        if not links:
            return 0
        kept = self._try_links(links)
        self.counts["loops"] += len(kept)
        self.counts["refused_loops"] += len(links) - len(kept)
        return len(kept)

    def _join(self, link, found):
        """Move one whole piece of map onto another."""
        i, n = link.a, link.b
        old, new = self.piece[i], self.piece[n]
        turn, shift = compose(compose((self.a[i], self.b[i]), (found.a, found.b)), between((self.a[n], self.b[n]), ONE))
        if new < old:                 # The older piece stays where it is.
            turn, shift, old, new = 1 / turn, -shift / turn, new, old
        move = self.piece == new
        self.a[move], self.b[move] = turn * self.a[move], turn * self.b[move] + shift
        self.piece[move] = old
        self.links.append(link)
        self.counts["joins"] += 1
        self._solve()

    def add(self, image, matrix, moved=None, seconds=0., height_known=True):
        """Place one picture. `matrix` turns its pixels into ground coordinates, see `plane`.

        `moved` is the movement since the previous call, or None if that isn't known. Without a height
        reading, give the matrix for the last known height. The size of the place then takes up the change.
        """
        began, c = time.perf_counter(), self.config
        scale = c.width / image.shape[1]
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if scale != 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            matrix = matrix @ np.array([[1 / scale, 0, .5 / scale - .5], [0, 1 / scale, .5 / scale - .5], [0, 0, 1.]])
        self.height_known = height_known
        self.size, self.area = image.shape[1::-1], image.shape[0] * image.shape[1]
        middle = on_ground(matrix, np.array([[self.size[0] / 2, self.size[1] / 2], [self.size[0] / 2 + 1, self.size[1] / 2]]))
        self.pixel_now = float(abs(middle[1] - middle[0]))
        seen = self._describe(image)
        view = (image, matrix, on_ground(matrix, seen[0]), seen[1], seconds) if seen else None
        guess = None
        if moved is not None and self.last.known:
            guess = compose((self.last.a, self.last.b), moved.step)
            self.since = tuple(math.hypot(x, y) for x, y in zip(self.since, moved.sigma))
        place = self._place(view, guess)
        if place.known:
            place.base = between((self.a[place.keyframe], self.b[place.keyframe]), (place.a, place.b))
        self.lost_for = 0 if place.known else self.lost_for + 1
        place.work_ms = (time.perf_counter() - began) * 1000
        self.last, self.view = place, matrix
        return place

    def _place(self, view, guess):
        c, n = self.config, len(self.keyframes)
        full = n >= c.max_keyframes
        if not n:
            if view is None:
                return Place("lost")
            self._add(view, ONE, [])
            return Place("new keyframe", *ONE, len(view[2]), 0, 0)
        if view is None:
            return self._carry(guess, None)
        # Where to look: near the place flow expects, or everywhere.
        if guess is not None:
            others = np.flatnonzero(self.piece == self.last.piece)
            shares = self._overlap(others, guess, view[1])
            order = [int(others[i]) for i in np.argsort(-shares)[:3] if shares[i] > .15]
        else:
            order = ([self.last.keyframe] if self.last.keyframe >= 0 else []) + self._recognise(view[3])
        found = None
        for i in dict.fromkeys(order):
            found = self._compare(self.keyframes[i], view[2], view[3], self.pixel_now)
            if not found:
                continue
            place = self._settle(i, found)
            if guess is None:
                if found.inliers >= c.sure_inliers:
                    break
                self.counts["unsure"] += 1
            elif abs(place[1] - guess[1]) < (c.gate * self.since[1] + c.gate_m) * abs(guess[0]) or found.inliers >= 2 * c.sure_inliers:
                break
            found = None
        if not found:
            return self._carry(guess, view)
        self.since = (0., 0.)
        again = guess is None and self.last.state == "lost"
        self.counts["found_again"] += again
        piece, loops, state = int(self.piece[i]), 0, "found again" if again else "tracking"
        others = np.flatnonzero(self.piece == piece)
        if not full and self._overlap(others, place, view[1]).max() < c.new_keyframe_overlap:
            keep = spread(found.inliers)
            i, old = self._add(view, place, [Link(i, n, found.first[keep], found.second[keep])]), i
            loops = self._loops(i, view, [old])
            if self.metric and not loops:
                self._solve()         # Shares out small false turns before they add up.
            place, piece, state = (self.a[i], self.b[i]), int(self.piece[i]), "new keyframe"
        return Place(state, complex(place[0]), complex(place[1]), found.inliers, i, piece, loops)

    def _carry(self, guess, view):
        """SIFT found nothing. Flow keeps the place, and may add the picture to the map with a weak link."""
        c, n = self.config, len(self.keyframes)
        if guess is None:
            if view is not None and self.lost_for >= c.new_piece_after and n < c.max_keyframes:
                i = self._add(view, ONE, [])
                self.since = (0., 0.)
                self._loops(i, view, [])
                return Place("new piece", complex(self.a[i]), complex(self.b[i]), len(view[2]), i, int(self.piece[i]))
            return Place("lost", self.last.a, self.last.b, keyframe=self.last.keyframe, piece=self.last.piece)
        self.counts["carried"] += 1
        place = Place("carried", complex(guess[0]), complex(guess[1]), 0, self.last.keyframe, self.last.piece, sigma_m=self.since[1])
        others = np.flatnonzero(self.piece == self.last.piece)
        if view is None or n >= c.max_keyframes or len(view[2]) < 3 * c.min_inliers or self._overlap(others, guess, view[1]).max() > .35:
            return place
        base = self.last.keyframe
        step = between((self.a[base], self.b[base]), guess)
        i = self._add(view, guess, [Link(base, n, step=step, sigma=(self.since[0] + .01, self.since[1] + .01))])
        self.since = (0., 0.)
        loops = self._loops(i, view, [base])
        return Place("new keyframe", complex(self.a[i]), complex(self.b[i]), 0, i, int(self.piece[i]), loops)

    # --- what the map knows about itself ------------------------------------------------------

    def tilted(self):
        """True if the pictures' sizes drift apart, the usual sign of a camera that doesn't point straight down.

        Seen at an angle, moving forward looks like climbing, and the map shrinks or grows along the way.
        """
        if self.metric or len(self.keyframes) < 6:
            return False
        steps = [math.log(abs(self._ratio(l))) for l in self.links if l.step is None and l.b == l.a + 1][-20:]
        return bool(len(steps) > 4 and abs(np.mean(steps)) > .035 and abs(np.mean(steps)) > .8 * np.std(steps))

    @staticmethod
    def _ratio(l):
        p, q = l.first - l.first.mean(), l.second - l.second.mean()
        return (np.conj(q) * p).sum() / (abs(q) ** 2).sum()

    def memory_mb(self):
        return (sum(len(k.jpeg) + k.words.nbytes + k.points.nbytes for k in self.keyframes) + self.short.nbytes) / 1e6

    def sigma(self, n):
        """Expected error of keyframe n's position, seen from the first keyframe of its piece."""
        first = int(np.flatnonzero(self.piece == self.piece[n])[0])
        if first == n:
            return 0.
        free, (normal, _) = np.flatnonzero(self._free()), self._equations()
        places = [4 * n + 2, 4 * n + 3] if normal.dtype == float else [2 * n + 1]
        pick = np.zeros((len(free), len(places)))
        pick[np.searchsorted(free, places), np.arange(len(places))] = 1
        spread = (pick.T @ np.linalg.solve(normal[np.ix_(free, free)], pick)).real
        return abs(self.a[n]) * math.sqrt(max(0., np.linalg.eigvalsh(spread)[-1]))

    def outline(self, place=None, matrix=None):
        """The four corners of a view on the map."""
        place, matrix = place or self.last, self.view if matrix is None else matrix
        w, h = self.size
        return place.a * on_ground(matrix, np.array([[0, 0], [w, 0], [w, h], [0, h]], float)) + place.b

    def picture(self, size=(1000, 800), margin=20, track=(), place=None):
        """The current piece of map, north up, with the camera's view and path.

        Returns the picture, metres per pixel, and the map position of the picture's top left corner.
        """
        out = np.full((size[1], size[0], 3), 32, np.uint8)
        if not self.keyframes:
            return out, None, None
        place = place or self.last
        w, h = self.size
        here = np.flatnonzero(self.piece == (place.piece if place.piece >= 0 else self.piece[-1]))
        box = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
        corners = np.array([self.a[i] * on_ground(self.keyframes[i].matrix, box) + self.b[i] for i in here])
        north, west = corners.real.max(), corners.imag.min()
        high, wide = np.ptp(corners.real), np.ptp(corners.imag)
        zoom = min((size[0] - 2 * margin) / wide, (size[1] - 2 * margin) / high)
        north, west = north + margin / zoom, west - margin / zoom
        # Map metres to pixels of the drawing: east goes right, north goes up.
        canvas = np.array([[0, zoom, -west * zoom], [-zoom, 0, north * zoom], [0, 0, 1.]])
        for i in here:
            k, a, b = self.keyframes[i], self.a[i], self.b[i]
            matrix = canvas @ np.array([[a.real, -a.imag, b.real], [a.imag, a.real, b.imag], [0, 0, 1.]]) @ k.matrix
            image = cv2.imdecode(np.frombuffer(k.jpeg, np.uint8), cv2.IMREAD_COLOR)
            shrink = abs(a) * k.pixel * zoom
            if shrink < .7:
                image = cv2.GaussianBlur(image, (0, 0), .4 / shrink)
            q = cv2.perspectiveTransform(box[None], matrix)[0]
            x, y = np.maximum(0, np.floor(q.min(0))).astype(int)
            dw, dh = np.minimum(size, np.ceil(q.max(0)) + 1).astype(int) - [x, y]
            if dw < 1 or dh < 1:
                continue
            matrix = np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1.]]) @ matrix
            patch = cv2.warpPerspective(image, matrix, (int(dw), int(dh)))
            seen = cv2.warpPerspective(np.full((h, w), 255, np.uint8), matrix, (int(dw), int(dh))) > 254
            out[y:y + dh, x:x + dw][seen] = patch[seen]
        pixels = lambda z: np.int32(np.column_stack([(z.imag - west) * zoom, (north - z.real) * zoom]))
        if len(track) > 1:
            cv2.polylines(out, [pixels(np.asarray(track))], False, (237, 140, 51), 2, cv2.LINE_AA)
        if place.known:
            cv2.polylines(out, [pixels(self.outline(place))], True, (60, 220, 255), 2, cv2.LINE_AA)
        return out, 1 / zoom, (north, west)
