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

A camera that leans 5 degrees more than believed, 1.5 m up, sees ground 13 cm away from where it seems to be. That was
by far the largest error on our real flight. But leaning also bends the picture's perspective, which links show. So
every picture has an unknown lean o too, and its ground points are moved by it, see `leaned`.

All places and leans are then solved together by least squares.
"""
from dataclasses import dataclass, field
import heapq
import math
import time

import cv2
import numpy as np
try:
    from scipy import sparse
    from scipy.sparse.linalg import splu as sparse_lu
except ImportError:       # Then large maps are solved more slowly, with the same result.
    sparse = None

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


def leaned(points, lean, height):
    """Where the ground points really are, if the camera leans by `lean` (radians, north + i * east) more than believed."""
    return (points + height * lean) / (1 - (points * np.conj(lean)).real / height)


def lean_matrix(lean, height):
    """The same as a matrix for [north, east, 1]."""
    n, e = lean.real, lean.imag
    return np.array([[1, 0, height * n], [0, 1, height * e], [-n / height, -e / height, 1]])


def ground_corners(gray, count, rows=3, columns=5):
    """Corners from every part of the picture, so that one strong edge doesn't take them all."""
    height, width, found = *gray.shape, []
    for r in range(rows):
        for c in range(columns):
            top, left = height * r // rows, width * c // columns
            points = cv2.goodFeaturesToTrack(gray[top:height * (r + 1) // rows, left:width * (c + 1) // columns], math.ceil(count / rows / columns), .01, 8)
            if points is not None:
                found.append(points[:, 0] + [left, top])
    return np.concatenate(found) if found else np.zeros((0, 2))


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
    hidden_tries: int = 2             # More loops to try, which drift may have hidden from the overlap test.
    recognise_words: int = 150        # Strongest points of each keyframe used to recognise a place.
    recognise_tries: int = 5
    drift: float = .2                 # Two saved places are never further off than this share of the way between them,
    max_speed: float = 15.            # and the camera never moves faster than this (m/s) while nothing is seen.
    new_piece_after: int = 5
    max_keyframes: int = 600
    max_stretch: float = 1.6
    follow_points: int = 160          # Points followed from a saved picture when its place is expected. 0: always use SIFT.
    follow_ratio: float = .3          # Share of them that must be found again, or SIFT decides.
    follow_cache: int = 12            # Saved pictures kept unpacked.
    pixel_sigma: float = 1.5
    height_sigma: float = .02         # How far a measured height and heading are trusted.
    heading_sigma: float = math.radians(2)
    lean_sigma: float = .02           # How far the camera may lean from what the Pixhawk or a gimbal says, in radians,
    free_lean_sigma: float = .05      # or from straight down if nobody measures it,
    warp_sigma: float = .01           # and any other false turn, growth or skew between two photos.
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
    height: float = 1.                # The height `matrix` was made for.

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
    lean: complex = 0j                # How much more the camera leans than believed.
    shift: complex = 0j               # What that lean moves the ground by, in the picture's own frame.

    @property
    def known(self):
        return self.state != "lost"

    @property
    def seen(self):
        """Where the camera would be if the picture were taken at its word. Flow's steps add up in these terms."""
        return self.a, self.b + self.a * self.shift


@dataclass
class Match:
    a: complex
    b: complex
    first: np.ndarray
    second: np.ndarray

    @property
    def inliers(self):
        return len(self.first)


def _flat(z):
    """Complex rows as twice as many real ones. The first axis counts links, the second rows."""
    return np.concatenate([z.real, z.imag], 1)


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
        self.even = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8))
        self.keyframes, self.links = [], []
        self.a, self.b, self.piece = np.zeros(0, complex), np.zeros(0, complex), np.zeros(0, int)
        self.lean, self.height = np.zeros(0, complex), np.zeros(0)
        self.short = np.zeros((0, 128), np.float32)       # The strongest points of all keyframes...
        self.short_of = np.zeros(0, int)                  # ...and the keyframe each belongs to.
        self.last, self.view = Place("lost"), None
        self.since, self.lost_for = (0., 0.), 0           # Error added by flow since the last SIFT match.
        self.leeway, self.seconds = 0., None              # How far the camera may be from where it was last known to be.
        self.counts = dict(loops=0, refused_loops=0, joins=0, found_again=0, carried=0, unsure=0, followed=0)
        self.unpacked = {}                                # Grey pictures of the keyframes used last.
        self.solved = None, None, None                    # The solver behind `sigma`, kept until the map changes.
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
        return self._agree(old, old.points[rows], ground[cols], pixel, c.crowd_ratio)

    def _agree(self, old, first, second, pixel, crowd_ratio):
        """The place most of these pairs of ground points agree on, or None."""
        c, size = self.config, max(old.pixel, pixel)
        pack = lambda z: np.float32(np.column_stack([z.real, z.imag]) / size)
        # The homography allows for tilt, so good points aren't lost. The place only uses shift, turn and size.
        matrix, mask = cv2.findHomography(pack(second), pack(first), cv2.USAC_MAGSAC, 3., maxIters=2000, confidence=.999)
        if matrix is None or mask.sum() < c.min_inliers or mask.mean() < (crowd_ratio if mask.sum() >= c.crowd else max(crowd_ratio, c.min_ratio)):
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

    @property
    def lean_sigma(self):
        return self.config.lean_sigma if self.metric else self.config.free_lean_sigma

    def _seen(self, i):
        """Places of keyframes in the terms of Place.seen."""
        return self.a[i], self.b[i] + self.a[i] * self.height[i] * self.lean[i]

    def _follow(self, i, guess, gray, matrix):
        """Place the new picture on keyframe i without SIFT, when flow already says about where it is.

        The saved picture is drawn as the camera should see it from there. What is left is a shift of a few pixels,
        which optical flow measures faster than SIFT.
        """
        c, k, (w, h) = self.config, self.keyframes[i], self.size
        a, b = between(guess, (self.a[i], self.b[i]))
        to_new = np.linalg.inv(matrix) @ np.array([[a.real, -a.imag, b.real], [a.imag, a.real, b.imag], [0, 0, 1.]]) @ lean_matrix(self.lean[i], self.height[i])
        if i not in self.unpacked:
            picture = cv2.imdecode(np.frombuffer(k.jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
            picture = self.even.apply(picture)
            corners = ground_corners(picture, c.follow_points)      # SIFT's points are often smooth spots, which slip.
            corners = corners[((corners > 12) & (corners < [w - 12, h - 12])).all(1)]    # The edge isn't on the ground.
            self.unpacked[i] = picture, on_ground(k.matrix, corners)
            while len(self.unpacked) > c.follow_cache:
                self.unpacked.pop(next(iter(self.unpacked)))
        picture, ground = self.unpacked[i]
        spots = np.column_stack([ground.real, ground.imag, np.ones(len(ground))]) @ to_new.T
        spots = spots[:, :2] / spots[:, 2:]
        seen = np.flatnonzero(((spots > 8) & (spots < [w - 8, h - 8])).all(1))
        if len(seen) < c.min_inliers:
            return None
        gray = self.even.apply(gray)
        drawn = cv2.warpPerspective(picture, to_new @ k.matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
        points, settings = np.float32(spots[seen])[:, None], dict(winSize=(17, 17), maxLevel=2, minEigThreshold=1e-5)
        new, ok, _ = cv2.calcOpticalFlowPyrLK(drawn, gray, points, None, **settings)
        back, back_ok, _ = cv2.calcOpticalFlowPyrLK(gray, drawn, new, None, **settings)
        good = (ok.ravel() == 1) & (back_ok.ravel() == 1) & (np.linalg.norm(back - points, axis=2).ravel() < 1.)
        if good.sum() < max(c.min_inliers, c.follow_ratio * len(seen)):
            return None
        return self._agree(k, ground[seen[good]], on_ground(matrix, new[good][:, 0]), self.pixel_now, .6)

    def _overlap(self, others, place, matrix):
        """Rough share of this view that each of the other keyframes also saw."""
        w, h = self.size
        x, y = np.meshgrid(np.linspace(.05, .95, 7) * w, np.linspace(.05, .95, 5) * h)
        spots = place[0] * on_ground(matrix, np.column_stack([x.ravel(), y.ravel()])) + place[1]
        shares = np.zeros(len(others))
        turns, middles = self._seen(others)
        reach = abs(middles - place[1])
        for n in np.flatnonzero(reach < 2.5 * w * max(self.pixel_now, 1e-9) * abs(place[0])):
            k = self.keyframes[others[n]]
            p = (spots - middles[n]) / turns[n]
            q = np.column_stack([p.real, p.imag, np.ones(len(p))]) @ np.linalg.inv(k.matrix).T
            u = q[:, :2] / q[:, 2:]
            shares[n] = ((u > 0) & (u < [w, h])).all(1).mean()
        return shares

    def _ways(self, start):
        """Shortest way from one keyframe to every other one, going only from linked photo to linked photo."""
        ways, near = np.full(len(self.keyframes), np.inf), [[] for _ in self.keyframes]
        ends = np.array([(l.a, l.b) for l in self.links], int).reshape(-1, 2)
        for (i, j), far in zip(ends.tolist(), abs(self.b[ends[:, 0]] - self.b[ends[:, 1]]).tolist()):
            near[i].append((far, j))
            near[j].append((far, i))
        ways[start], queue = 0., [(0., start)]
        while queue:
            way, i = heapq.heappop(queue)
            if way > ways[i]:
                continue
            for far, j in near[i]:
                if way + far < ways[j]:
                    ways[j] = way + far
                    heapq.heappush(queue, (way + far, j))
        return ways

    def _in_reach(self, start, place, matrix, leeway=0.):
        """Which keyframes this view could show at all. `start` is the keyframe its place was measured from.

        Nothing gets from one end of the map to the other without passing what lies between, so the place of
        another keyframe can only be wrong by a share of the way there. A loop is a shortcut, and makes that less.
        Where unlinked pieces of map lie isn't known, so they always count.
        """
        middle = np.array([[self.size[0] / 2, self.size[1] / 2]])
        turns, places = self._seen(slice(None))
        saved = np.array([on_ground(k.matrix, middle)[0] for k in self.keyframes])
        gap = abs(places + turns * saved - place[1] - place[0] * on_ground(matrix, middle)[0])
        # Two pictures can only overlap if their middles are closer than half of both diagonals, and a bit for tilt.
        views = .8 * self.size[0] * (np.array([k.pixel for k in self.keyframes]) * abs(turns) + self.pixel_now * abs(place[0]))
        return gap < views + self.config.drift * self._ways(start) + leeway

    def _recognise(self, words, allowed):
        """The allowed keyframes that look most like this picture, compared with all of them at once."""
        use = allowed[self.short_of]
        short, of = (self.short, self.short_of) if use.all() else (self.short[use], self.short_of[use])
        if not len(short):
            return []
        score = similarity(words[:300], short)
        best = score.argmax(1)
        sure = score[np.arange(len(best)), best] > .85
        votes = np.bincount(of[best[sure]], minlength=len(self.keyframes))
        order = np.argsort(-votes)[:self.config.recognise_tries]
        return [int(i) for i in order if votes[i] >= 3]

    # --- the map ------------------------------------------------------------------------------

    def _together(self, links):
        """All photo links as one block of numbers: ends, ground points, how many are real, and metres per pixel."""
        most = max(len(l.first) for l in links)
        first, second = np.zeros((2, len(links), most), complex)
        for n, l in enumerate(links):
            first[n, :len(l.first)], second[n, :len(l.first)] = l.first, l.second
        ends = np.array([(l.a, l.b) for l in links])
        pixels = np.array([k.pixel for k in self.keyframes])
        return ends, first, second, np.array([len(l.first) for l in links]), pixels[ends].max(1)

    def _steps(self, ends):
        """Turn and way from one end of each link to the other, as the map has it now."""
        a, b = ends.T
        return self.a[b] / self.a[a], (self.b[b] - self.b[a]) / self.a[a]

    def _equations(self):
        """One Gauss-Newton step for a small change of every place: small matrices with their positions, and the right side.

        Every error is measured in the first picture's own frame. Measured on the map instead, the errors
        could be made smaller just by shrinking the map, and it would shrink a little with every solve.
        A place changes as a -> a * exp(alpha), b -> b + a * beta. Each place has six real unknowns:
        alpha (size, turn), beta (north, east) and the lean (north, east). Only places joined by a link share a matrix, so nearly all of
        the whole system is zero.
        """
        c, n = self.config, len(self.keyframes)
        right, blocks, places = np.zeros(6 * n), [], []

        def put(ends, full, rest):
            """`full` holds real rows, `rest` the same and the error, after taking out what may be false."""
            where = (6 * ends[:, :, None] + np.arange(full.shape[2] // 2)).reshape(len(ends), -1)
            turned = full.transpose(0, 2, 1)
            blocks.append(turned @ rest[..., :-1])
            places.append(where)
            np.subtract.at(right, where, (turned @ rest[..., -1:])[..., 0])

        photos, flown = [l for l in self.links if l.step is None], [l for l in self.links if l.step is not None]
        if photos:
            ends, first, second, count, pixel = self._together(photos)
            (ratio, away), (i, j) = (v[:, None] for v in self._steps(ends)), ends.T
            weight = (np.arange(first.shape[1]) < count[:, None]) * self._weight(pixel, count)[:, None]
            full, rest = self._photo_rows(ratio, away, leaned(first, self.lean[i, None], self.height[i, None]), leaned(second, self.lean[j, None], self.height[j, None]),
                                          self.height[i, None], self.height[j, None], weight)
            put(ends, full, rest)
        if flown:
            ends = np.array([(l.a, l.b) for l in flown])
            ratio, away = self._steps(ends)
            step, sigma = np.array([l.step for l in flown]), np.array([l.sigma for l in flown])
            turn, far, zero = ratio / (step[:, 0] * sigma[:, 0]), 1 / sigma[:, 1] + 0j, np.zeros(len(flown))
            rows = np.stack([np.stack([-turn, zero, turn, zero], 1), np.stack([-away * far, -far, zero, ratio * far], 1)], 1)
            full, error = np.empty((len(rows), 4, 8)), _flat(np.stack([turn - 1 / sigma[:, 0], (away - step[:, 1]) * far], 1))
            full[..., ::2], full[..., 1::2] = _flat(rows), _flat(1j * rows)
            put(ends, full, np.concatenate([full, error[..., None]], 2))
        own = np.zeros(6 * n)
        for k, values in ((4, self.lean.real), (5, self.lean.imag)):
            own[k::6] = self.lean_sigma ** -2
            right[k::6] -= values * self.lean_sigma ** -2
        if self.metric or self.steady:
            log, sigma = np.log(self.a), np.array([c.height_sigma, c.heading_sigma]) if self.metric else np.array([c.steady_sigma, np.inf])
            error = np.column_stack([log.real, log.imag])
            # A reading that is far off, such as from a height sensor out of reach, counts less.
            weights = (np.minimum(1, 2 * sigma / np.maximum(abs(error), 1e-9)) if self.metric else 1.) / sigma ** 2 * np.ones_like(error)
            weights[:, 0] *= [k.height_known for k in self.keyframes]
            at = np.arange(6 * n).reshape(-1, 6)[:, :2]
            own[at] += weights
            right[at] -= weights * error
        return blocks, places, own, right

    def _solver(self, blocks, places, own, free):
        """A function that solves the system for the unknowns in `free`."""
        where = np.cumsum(free) - 1
        size, diagonal = int(free.sum()), np.flatnonzero(free)
        rows = [np.repeat(p, p.shape[1], axis=1).ravel() for p in places]
        columns = [np.tile(p, (1, p.shape[1])).ravel() for p in places]
        rows, columns, values = (np.concatenate(v) if v else np.zeros(0, t) for v, t in
                                 ((rows, int), (columns, int), ([b.ravel() for b in blocks], float)))
        both = free[rows] & free[columns]
        rows = np.concatenate([where[rows[both]], where[diagonal]])
        columns = np.concatenate([where[columns[both]], where[diagonal]])
        values = np.concatenate([values[both], own[diagonal]])
        if sparse is not None and size > 200:
            matrix = sparse.csc_matrix((values, (rows, columns)), (size, size))
            return sparse_lu(matrix, permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True)).solve
        matrix = np.bincount(rows * size + columns, values, size * size).reshape(size, size)
        return lambda v: np.linalg.solve(matrix, v)

    def _weight(self, pixel, count):
        # Points of one picture share their errors, so 40 of them don't count as 40 measurements.
        return 1 / (self.config.pixel_sigma * pixel * np.sqrt(count / 6))

    def _photo_rows(self, ratio, away, first, second, height, height2, weight):
        """How the gaps between ground points seen twice change with both pictures' unknowns. First axis: links.

        Returns the real rows, and the same with the errors after taking out what a small false turn or growth explains.
        """
        turned, one = ratio * second, np.ones_like(second)
        sway = lambda p, h: (h + p * p.real / h, 1j * h + p * p.imag / h)       # By a lean north, and east.
        n, e = sway(first, height)
        n2, e2 = sway(second, height2)
        rows = [-(turned + away), -1j * (turned + away), -one, -1j * one, -n, -e, turned, 1j * turned, ratio * one, 1j * ratio * one, ratio * n2, ratio * e2]
        # A camera that reads its rows one after another skews and stretches the picture while it moves.
        rows += [turned + away - first] + [way * self.config.warp_sigma for way in (turned, 1j * turned, turned.conj(), 1j * turned.conj())]
        rows = _flat(np.stack(np.broadcast_arrays(*rows), -1) * weight[..., None])
        rest, ways = rows[..., :13], rows[..., 13:]
        across = ways.transpose(0, 2, 1)
        return rows[..., :12], rest - ways @ np.linalg.solve(np.eye(4) + across @ ways, across @ rest)

    def _settle(self, i, found):
        """The new picture's place and lean, from its match with keyframe i.

        With a Pixhawk, heading and height have a say too. Taken straight from the match, a small false turn would
        add up until the next solve.
        """
        c, base = self.config, (self.a[i], self.b[i])
        (a, b), lean, height = compose(self._seen(i), (found.a, found.b)), 0j, self.height_now
        keep = spread(found.inliers)
        weight = np.full((1, len(keep)), self._weight(max(self.keyframes[i].pixel, self.pixel_now), len(keep)))
        first = leaned(found.first[keep], self.lean[i], self.height[i])[None]
        sigma = np.array([c.height_sigma if self.height_known else 1e3, c.heading_sigma])
        for _ in range(5):
            ratio, away = between(base, (a, b))
            full, rest = self._photo_rows(ratio, away, first, leaned(found.second[keep], lean, height)[None], self.height[i], height, weight)
            across = full[0, :, 6:].T
            block, side = across @ rest[0, :, 6:12], across @ rest[0, :, 12]
            block[[4, 5], [4, 5]] += self.lean_sigma ** -2
            side[4:] += np.array([lean.real, lean.imag]) * self.lean_sigma ** -2
            if self.metric:
                off = np.array([np.log(a).real, np.log(a).imag])
                trust = np.minimum(1, 2 * sigma / np.maximum(abs(off), 1e-9)) / sigma ** 2
                block[[0, 1], [0, 1]] += trust
                side[:2] += trust * off
            u = -np.linalg.solve(block, side)
            a, b, lean = a * np.exp(np.clip(u[0], -.5, .5) + 1j * u[1]), b + a * complex(u[2], u[3]), lean + complex(u[4], u[5])
            if abs(u).max() < 1e-5:
                break
        return a, b, lean

    def _free(self):
        """Which unknowns may change. The first picture of a piece holds everything that isn't measured."""
        first = np.unique(self.piece, return_index=True)[1]
        free = np.ones((len(self.piece), 6), bool)
        free[first, :4] = False
        if self.metric or self.steady:
            known = np.array([k.height_known for k in self.keyframes])
            free[first, 0] = [known[self.piece == self.piece[i]].any() for i in first]
            free[first, 1] = self.metric & free[first, 0]
        return free.ravel()

    def _solve(self):
        free = self._free()
        for _ in range(4):
            if not free.any():
                break
            blocks, places, own, right = self._equations()
            change = np.zeros(len(free))
            change[free] = self._solver(blocks, places, own, free)(right[free])
            alpha, beta, lean = (change[::2] + 1j * change[1::2]).reshape(-1, 3).T
            self.lean = self.lean + lean
            self.a, self.b = self.a * np.exp(np.clip(alpha.real, -.5, .5) + 1j * alpha.imag), self.b + self.a * beta
            if abs(change).max() < 1e-4:
                break
        self.version += 1

    def _misfits(self, links):
        """The links that don't fit the solved map."""
        c, bad = self.config, []
        photos, flown = [l for l in links if l.step is None], [l for l in links if l.step is not None]
        if photos:
            ends, first, second, count, pixel = self._together(photos)
            a, b = ends.T
            first, second = (leaned(p, self.lean[i, None], self.height[i, None]) for p, i in ((first, a), (second, b)))
            gap = abs(self.a[a, None] * first + self.b[a, None] - self.a[b, None] * second - self.b[b, None]) / abs(self.a[a, None])
            gap[np.arange(gap.shape[1]) >= count[:, None]] = np.nan
            bad += [l for l, wrong in zip(photos, np.nanmedian(gap, 1) > c.refuse_px * pixel) if wrong]
        if flown:
            _, away = self._steps(np.array([(l.a, l.b) for l in flown]))
            bad += [l for l, b in zip(flown, away) if abs(b - l.step[1]) > c.gate * l.sigma[1] + c.gate_m]
        return bad

    def _try_links(self, links):
        """Add links, solve, and take back those that don't fit. Returns the ones kept."""
        before, kept = (self.a, self.b, self.lean), list(links)
        wrong = {id(l) for l in self._misfits(self.links)}
        self.links += links
        self._solve()
        # A wrong loop bends the map elsewhere too, so old links that fitted must still fit.
        if any(id(l) not in wrong for l in self._misfits(self.links)):
            self.links = self.links[:-len(links)]
            self.a, self.b, self.lean = before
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
        self.keyframes.append(Keyframe(jpeg, matrix, points, np.uint8(np.rint(words * 255)), seconds, self.pixel_now, self.height_known, self.height_now))
        self.a, self.b = np.append(self.a, place[0]), np.append(self.b, place[1])
        self.lean, self.height = np.append(self.lean, place[2] if len(place) > 2 else 0j), np.append(self.height, self.height_now)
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
        shares = self._overlap(others, self._seen(n), k.matrix)
        links, tried = [], []
        for i in np.argsort(-shares)[:c.loop_tries]:
            if shares[i] < c.loop_overlap:
                break
            tried.append(others[i])
            found = self._compare(self.keyframes[others[i]], k.points, view[3], k.pixel)
            if found:
                keep = spread(found.inliers)
                links.append(Link(int(others[i]), n, found.first[keep], found.second[keep]))
        # Far drift can hide a loop from the overlap test, so ask the recogniser as well.
        allowed = self._in_reach(n, self._seen(n), k.matrix)
        allowed[[n, *done, *tried]] = False
        for i in self._recognise(view[3], allowed)[:c.hidden_tries]:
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

    def add(self, image, matrix, moved=None, seconds=0., height_known=True, height=None):
        """Place one picture. `matrix` turns its pixels into ground coordinates, see `plane`.

        `moved` is the movement since the previous call, or None if that isn't known. Without a height
        reading, give the matrix for the last known height. The size of the place then takes up the change.
        `height` is the one `matrix` was made with. Without it, a common lens is assumed.
        """
        began, c = time.perf_counter(), self.config
        scale = c.width / image.shape[1]
        size = (c.width, round(image.shape[0] * scale))
        if scale != 1:
            matrix = matrix @ np.array([[1 / scale, 0, .5 / scale - .5], [0, 1 / scale, .5 / scale - .5], [0, 0, 1.]])
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = gray if scale == 1 else cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

        def colour():                 # Only needed when SIFT runs, so it isn't shrunk for every photo.
            full = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            return full if scale == 1 else cv2.resize(full, size, interpolation=cv2.INTER_AREA)
        self.height_known = height_known
        self.size, self.area = size, size[0] * size[1]
        middle = on_ground(matrix, np.array([[self.size[0] / 2, self.size[1] / 2], [self.size[0] / 2 + 1, self.size[1] / 2]]))
        self.pixel_now = float(abs(middle[1] - middle[0]))
        self.height_now = height or .8 * size[0] * self.pixel_now
        passed, self.seconds = seconds - (seconds if self.seconds is None else self.seconds), seconds
        if self.last.known:
            self.leeway = 0.
        if moved is not None:             # While lost, the way isn't added to the last place, so all of it counts.
            self.leeway += abs(moved.step[1] * self.last.a) * (1 + c.drift)
        else:                             # Without a height nobody knows how long a metre is on this map.
            self.leeway += c.max_speed * passed if self.metric and passed > 0 else math.inf
        guess = None
        if moved is not None and self.last.known:
            guess = compose(self.last.seen, moved.step)
            self.since = tuple(math.hypot(x, y) for x, y in zip(self.since, moved.sigma))
        place = self._near(gray, colour, matrix, guess, seconds) if guess is not None and c.follow_points else None
        if place is None:
            place = self._place(self._look(colour(), matrix, seconds), guess)
        if place.known:
            place.base = between((self.a[place.keyframe], self.b[place.keyframe]), (place.a, place.b))
        self.lost_for = 0 if place.known else self.lost_for + 1
        place.work_ms = (time.perf_counter() - began) * 1000
        self.last, self.view = place, matrix
        return place

    def _look(self, image, matrix, seconds):
        seen = self._describe(image)
        return (image, matrix, on_ground(matrix, seen[0]), seen[1], seconds) if seen else None

    def _expected(self, guess, matrix, count):
        """Keyframes that should show this ground, most overlap first."""
        others = np.flatnonzero(self.piece == self.last.piece)
        shares = self._overlap(others, guess, matrix)
        return [int(others[i]) for i in np.argsort(-shares)[:count] if shares[i] > .15]

    def _fits(self, place, guess, found):
        c, seen = self.config, place[1] + place[0] * self.height_now * place[2]
        return abs(seen - guess[1]) < (c.gate * self.since[1] + c.gate_m) * abs(guess[0]) or found.inliers >= 2 * c.sure_inliers

    def _near(self, gray, colour, matrix, guess, seconds):
        """The quick way: follow a saved picture. None if that isn't clear enough, then SIFT decides."""
        for i in self._expected(guess, matrix, 1):
            found = self._follow(i, guess, gray, matrix)
            if not found:
                continue
            place = self._settle(i, found)
            if not self._fits(place, guess, found):
                continue
            view = None
            if self._wants_keyframe(i, place, matrix):
                view = self._look(colour(), matrix, seconds)  # A saved picture needs SIFT points, for loops.
                if view is None:
                    return None
                # These links hold the map together, so they come from SIFT, which has more points to measure with.
                sure = self._compare(self.keyframes[i], view[2], view[3], self.pixel_now)
                if sure and self._fits(self._settle(i, sure), guess, sure):
                    found, place = sure, self._settle(i, sure)
            self.counts["followed"] += 1
            return self._accept(i, found, place, view, "tracking")
        return None

    def _wants_keyframe(self, i, place, matrix):
        if len(self.keyframes) >= self.config.max_keyframes:
            return False
        place = place[0], place[1] + place[0] * self.height_now * place[2]
        return self._overlap(np.flatnonzero(self.piece == self.piece[i]), place, matrix).max() < self.config.new_keyframe_overlap

    def _accept(self, i, found, place, view, state):
        """Believe a match with keyframe i. With a view, the picture is saved as a new keyframe."""
        self.since = (0., 0.)
        loops, n = 0, len(self.keyframes)
        if view is not None:
            keep = spread(found.inliers)
            i, old = self._add(view, place, [Link(i, n, found.first[keep], found.second[keep])]), i
            loops = self._loops(i, view, [old])
            if self.metric and not loops:
                self._solve()         # Shares out small false turns before they add up.
            place, state = (self.a[i], self.b[i], self.lean[i]), "new keyframe"
        lean = complex(place[2])
        return Place(state, complex(place[0]), complex(place[1]), found.inliers, i, int(self.piece[i]), loops, lean=lean, shift=self.height_now * lean)

    def _place(self, view, guess):
        c, n = self.config, len(self.keyframes)
        if not n:
            if view is None:
                return Place("lost")
            self._add(view, ONE, [])
            return Place("new keyframe", *ONE, len(view[2]), 0, 0)
        if view is None:
            return self._carry(guess, None)
        # Where to look: near the place flow expects, or everywhere.
        if guess is not None:
            order = self._expected(guess, view[1], 3)
        else:
            last = self.last.keyframe
            allowed = self._in_reach(last, self.last.seen, view[1], self.leeway) if last >= 0 else np.ones(n, bool)
            order = ([last] if last >= 0 else []) + self._recognise(view[3], allowed)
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
            elif self._fits(place, guess, found):
                break
            found = None
        if not found:
            return self._carry(guess, view)
        again = guess is None and self.last.state == "lost"
        self.counts["found_again"] += again
        return self._accept(i, found, place, view if self._wants_keyframe(i, place, view[1]) else None, "found again" if again else "tracking")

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
        here = complex(guess[0]), complex(guess[1] - guess[0] * self.last.shift)      # It probably still leans the same way.
        place = Place("carried", *here, 0, self.last.keyframe, self.last.piece, sigma_m=self.since[1], lean=self.last.lean, shift=self.last.shift)
        others = np.flatnonzero(self.piece == self.last.piece)
        if view is None or n >= c.max_keyframes or len(view[2]) < 3 * c.min_inliers or self._overlap(others, guess, view[1]).max() > .35:
            return place
        base = self.last.keyframe
        step = between((self.a[base], self.b[base]), here)
        i = self._add(view, (*here, self.last.lean), [Link(base, n, step=step, sigma=(self.since[0] + .01, self.since[1] + .01))])
        self.since = (0., 0.)
        loops = self._loops(i, view, [base])
        return Place("new keyframe", complex(self.a[i]), complex(self.b[i]), 0, i, int(self.piece[i]), loops, lean=complex(self.lean[i]), shift=complex(self.height_now * self.lean[i]))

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
        if self.solved[0] != (self.version, len(self.links)):
            free = self._free()
            blocks, places, own, _ = self._equations()
            self.solved = (self.version, len(self.links)), np.flatnonzero(free), self._solver(blocks, places, own, free)
        _, free, solve = self.solved                # The same for every photo until the map changes.
        places = [6 * n + 2, 6 * n + 3]
        pick = np.zeros((len(free), 2))
        pick[np.searchsorted(free, places), np.arange(2)] = 1
        spread = pick.T @ solve(pick)
        return abs(self.a[n]) * math.sqrt(max(0., np.linalg.eigvalsh(spread)[-1]))

    def outline(self, place=None, matrix=None):
        """The four corners of a view on the map."""
        place, matrix = place or self.last, self.view if matrix is None else matrix
        w, h = self.size
        a, b = place.seen
        return a * on_ground(matrix, np.array([[0, 0], [w, 0], [w, h], [0, h]], float)) + b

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
        flat = {i: lean_matrix(self.lean[i], self.height[i]) @ self.keyframes[i].matrix for i in here}
        corners = np.array([self.a[i] * on_ground(flat[i], box) + self.b[i] for i in here])
        north, west = corners.real.max(), corners.imag.min()
        high, wide = np.ptp(corners.real), np.ptp(corners.imag)
        zoom = min((size[0] - 2 * margin) / wide, (size[1] - 2 * margin) / high)
        north, west = north + margin / zoom, west - margin / zoom
        # Map metres to pixels of the drawing: east goes right, north goes up.
        canvas = np.array([[0, zoom, -west * zoom], [-zoom, 0, north * zoom], [0, 0, 1.]])
        for i in here:
            k, a, b = self.keyframes[i], self.a[i], self.b[i]
            matrix = canvas @ np.array([[a.real, -a.imag, b.real], [a.imag, a.real, b.imag], [0, 0, 1.]]) @ flat[i]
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
