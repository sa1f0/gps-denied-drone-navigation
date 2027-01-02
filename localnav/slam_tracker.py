"""Runs the two halves of SLAM side by side: flow on every picture, SIFT and RANSAC on as many as fit.

    flow     every picture, quick      how far the camera moved since the previous one
    map      when free, slower         where that is on the map, and corrections to the map

The map's answer belongs to a picture that is already a little old. The movement flow measured since then is
added, so the position is always current.
"""
from collections import deque
from dataclasses import dataclass, replace
import math

import cv2
import numpy as np

from .flow_odometry import ground_points
from .moving_things import even_out, on_mask, still_mask
from .slam_map import ONE, Moved, Place, SlamConfig, SlamMap, between, compose, on_ground, plane


@dataclass(frozen=True)
class PictureFlowConfig:
    width: int = 480
    features: int = 300
    window: int = 17                  # Pixels around a point that are compared.
    levels: int = 3                   # Halvings of the picture, for large movements.
    min_points: int = 20
    min_ratio: float = .5
    crowd: int = 40                   # With this many agreeing points, a smaller share is enough.
    crowd_ratio: float = .25
    bridge_s: float = .5              # Longest gap between two pictures that is still compared.
    coarse_response: float = .12      # How clear the whole-picture comparison must be to count.


class PictureFlow:
    """Movement from one picture to the next as a step on the ground: shift, turn and size.

    First the two whole pictures are laid over each other (phase correlation). That survives motion blur and
    jumps of a third of the picture. Then single points refine it. If too few points agree, the coarse answer
    is used, with a larger error.
    """

    def __init__(self, config=None):
        self.config = config or PictureFlowConfig()
        self.previous = self.window = None
        self.total, self.sigma, self.segment = ONE, (0., 0.), 0
        self.counts = dict(points=0, coarse=0, broken=0)

    def _coarse(self, old, new):
        small = [cv2.resize(i, (240, round(240 * i.shape[0] / i.shape[1])), interpolation=cv2.INTER_AREA).astype(np.float32) for i in (old, new)]
        if self.window is None:
            self.window = cv2.createHanningWindow(small[0].shape[::-1], cv2.CV_32F)
        (x, y), response = cv2.phaseCorrelate(*small, self.window)
        return np.array([x, y]) * old.shape[1] / 240, response

    def update(self, seconds, gray, matrix):
        """`matrix` turns pixels into ground coordinates, see slam_map.plane. It takes care of tilt and heading.

        Returns False if the movement to this picture isn't known yet. `total` is then still the place of an
        older picture. After `bridge_s` that one is given up, and a new segment starts here.
        """
        c = self.config
        if gray.shape[1] != c.width:
            scale = gray.shape[1] / c.width
            matrix = matrix @ np.array([[scale, 0, scale / 2 - .5], [0, scale, scale / 2 - .5], [0, 0, 1.]])
            gray = cv2.resize(gray, (c.width, round(c.width * gray.shape[0] / gray.shape[1])), interpolation=cv2.INTER_AREA)
        before, points = self.previous, ground_points(gray, c.features)
        blank = before is not None and (before[2] is None or len(before[2]) < c.min_points)     # A covered lens, say.
        if before is None or blank or seconds - before[0] > c.bridge_s:
            if before is not None:
                self.segment += 1
                self.counts["broken"] += 1
            self.previous = (seconds, gray, points, matrix)
            return True
        step = self._step(before, gray, matrix)
        if step is None:
            # Keep the older picture for a moment: the next one may be sharper and still overlap it.
            return False
        self.total = compose(self.total, step[0])
        self.sigma = tuple(math.hypot(a, b) for a, b in zip(self.sigma, step[1]))
        self.previous = (seconds, gray, points, matrix)
        return True

    def _step(self, before, gray, matrix):
        c, (_, old, points, old_matrix) = self.config, before
        spots = on_ground(matrix, np.array([(np.array(gray.shape[::-1]) - 1) / 2 + d for d in ([0, 0], [1, 0])]))
        pixel = abs(spots[1] - spots[0])
        shift, response = self._coarse(old, gray)
        found = self._refine(old, gray, points, old_matrix, matrix, shift, response, pixel)
        if found:
            return found
        # Once more with strong edges capped, and without whatever moved over the ground.
        old, gray = even_out(old), even_out(gray)
        shift, response = self._coarse(old, gray)
        points = ground_points(old, c.features)
        if points is not None and response > .03:
            over = cv2.warpAffine(old, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), old.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
            points = points[on_mask(still_mask(over, gray), points + shift)]
        found = self._refine(old, gray, points, old_matrix, matrix, shift, response, pixel)
        if found:
            return found
        if response > c.coarse_response and np.linalg.norm(shift) < .5 * gray.shape[1]:
            self.counts["coarse"] += 1
            was = on_ground(old_matrix, np.array([(np.array(gray.shape[::-1]) - 1) / 2 - shift]))[0]
            return (1 + 0j, complex(was - spots[0])), (.04, 6 * pixel)
        return None

    def _refine(self, old, gray, points, old_matrix, matrix, shift, response, pixel):
        c = self.config
        starts = (shift, np.zeros(2)) if response > .03 and np.linalg.norm(shift) > 2 else (np.zeros(2),)
        for start in starts:
            if points is None or len(points) < c.min_points:
                return None
            guess = np.float32(points + start)
            settings = dict(winSize=(c.window, c.window), maxLevel=c.levels, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            new, ok, _ = cv2.calcOpticalFlowPyrLK(old, gray, points, guess, **settings)
            back, back_ok, _ = cv2.calcOpticalFlowPyrLK(gray, old, new, np.float32(new - start), **settings)
            good = (ok.ravel() == 1) & (back_ok.ravel() == 1) & (np.linalg.norm(back - points, axis=2).ravel() < 1.)
            if good.sum() < c.min_points:
                continue
            found, mask = cv2.estimateAffinePartial2D(new[good], points[good], method=cv2.RANSAC, ransacReprojThreshold=2.)
            if found is None or mask.sum() < c.min_points or mask.mean() < (c.crowd_ratio if mask.sum() >= c.crowd else c.min_ratio):
                continue
            right = mask.ravel() > 0
            p, q = on_ground(old_matrix, points[good][right][:, 0]), on_ground(matrix, new[good][right][:, 0])
            m, n = p.mean(), q.mean()
            a = (np.conj(q - n) * (p - m)).sum() / (abs(q - n) ** 2).sum()
            if not .7 < abs(a) < 1.4:
                continue
            self.counts["points"] += 1
            return (complex(a), complex(m - a * n)), (.003, (.5 + .01 * np.linalg.norm(shift)) * pixel)
        return None


@dataclass
class Odometry:
    """Where flow is now, counted from its start. A new segment means the movement in between is unknown."""
    place: tuple = ONE
    sigma: tuple = (0., 0.)
    segment: int = 0


class SlamTracker:
    """Joins flow and map. `run(work)` starts a map job and returns a future; without it, jobs run at once."""

    def __init__(self, camera, *, height_m=1., metric=False, steady=False, config=None, run=None, every_s=0., keep_track=6000):
        self.camera, self.height_m = np.asarray(camera, float), height_m
        self.map = SlamMap(config or SlamConfig(), metric, steady and not metric)
        self.flow = PictureFlow()
        self.run, self.every_s = run, every_s
        self.odometry, self.at_map, self.job = Odometry(), None, None
        self.anchor, self.anchor_odometry = Place("lost"), Odometry()
        self.track, self.last_job, self.jobs = deque(maxlen=keep_track), -math.inf, 0

    def update(self, seconds, image, pose=None):
        """One picture, free of lens distortion. With a Pixhawk, `pose` comes from FlowPipeline.orientation."""
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        known = True
        if self.map.metric:
            if pose is None or pose.rotation is None or pose.rotation[2][2] < .75:
                return self.place()   # Without the camera's direction there is nothing to measure.
            known = pose.height is not None
            self.height_m = pose.height if known else self.height_m
        height = self.height_m
        matrix = plane(self.camera, height, pose.rotation if self.map.metric else None)
        measured = self.flow.update(seconds, gray, matrix)
        self.odometry = Odometry(self.flow.total, self.flow.sigma, self.flow.segment)
        self.collect()
        if self.job is None and measured and seconds - self.last_job >= self.every_s:
            self.last_job, now = seconds, replace(self.odometry)
            moved = self._moved(self.at_map, now) if self.at_map else None
            self.at_map, self.jobs = now, self.jobs + 1
            work = lambda: self.map.add(image, matrix, moved, seconds, known, height)
            if self.run:
                self.job = now, self.run(work)
            else:
                self.anchor, self.anchor_odometry = work(), now
        place = self.place()
        if place.known:           # Kept relative to a saved picture, so the path moves along when the map is corrected.
            self.track.append((place.keyframe, place.base))
        return place

    @staticmethod
    def _moved(first, second):
        if first.segment != second.segment:
            return None
        step = between(first.place, second.place)
        sigma = tuple(math.sqrt(max(0., b * b - a * a)) for a, b in zip(first.sigma, second.sigma))
        return Moved(step, (max(sigma[0], .003), max(sigma[1], .002 + .04 * abs(step[1]))))

    def collect(self, wait=False):
        if self.job and (wait or self.job[1].done()):
            (odometry, future), self.job = self.job, None
            self.anchor, self.anchor_odometry = future.result(), odometry

    def place(self):
        """The position now: the map's last answer plus the movement since then."""
        if not self.anchor.known:
            return self.anchor
        moved = self._moved(self.anchor_odometry, self.odometry)
        if moved is None:
            return replace(self.anchor, state="lost")
        a, b = compose((self.anchor.a, self.anchor.b), moved.step)
        return replace(self.anchor, a=a, b=b, base=compose(self.anchor.base, moved.step), sigma_m=math.hypot(self.anchor.sigma_m, moved.sigma[1]))

    def path(self, piece):
        """The path so far on one piece of map."""
        m = self.map
        return [compose((m.a[i], m.b[i]), base)[1] for i, base in list(self.track) if i < len(m.piece) and m.piece[i] == piece]

    def picture(self, size=(1000, 800)):
        """See SlamMap.picture. If `run` is used, call this through it as well, so the map isn't changing."""
        place = self.place()
        return self.map.picture(size, track=self.path(place.piece), place=place)
