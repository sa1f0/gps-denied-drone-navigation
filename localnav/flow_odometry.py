"""Metric camera motion over flat ground, without a map or GPS.

Give it one grayscale image at a time with the camera's orientation and height. It
follows ground texture between frames and also compares each frame with a saved
keyframe, so a hover does not collect error. It does no camera, file or network work,
which lets live flight and replay run exactly the same estimate.

With `heights` (a HeightFilter) it also measures how height and heading changed since the keyframe. Those replace
the less exact height and heading given with each image.

The image must be free of lens distortion. Position is the camera's, in metres north
and east of the first usable frame.
"""
from collections import deque
from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from .field_replay import ground_offsets
from .geometry import body_to_ned
from .ground_motion import ground_motion
from .moving_things import even_out, on_mask, still_mask

WAITING, TRACKING, DEGRADED, LOST = "waiting", "tracking", "degraded", "lost"


@dataclass(frozen=True)
class FlowConfig:
    min_height_m: float = .25
    min_down_component: float = .75   # Camera axis within about 41 degrees of straight down.
    lost_after_s: float = .3
    max_speed_m_s: float = 5.
    features: int = 350
    min_inliers: int = 25
    min_inlier_ratio: float = .65
    min_coverage: float = .10
    keyframe_overlap: float = .6
    keyframes_kept: int = 20
    proposal_inliers: int = 12
    proposal_ratio: float = .25
    recovery_candidates: int = 6
    distance_error: float = .04       # 3% height and 1.5 degrees of yaw combined.
    keyframe_noise_m: float = .01
    unseen_drift_m_s: float = .5
    compass_s: float = 300.           # How slowly the camera's heading goes back to the given one.
    ignore_moving: bool = False       # Leave out leaves and grit that the propellers blow about.


@dataclass(frozen=True)
class Estimate:
    time: float
    state: str
    position: np.ndarray
    velocity: np.ndarray
    sigma_m: float
    quality: int                      # -1 whenever this frame gave no new measurement.
    reset_count: int
    reason: str
    keyframe: int = -1
    velocity_known: bool = False      # False on the first frame and just after a recovery.


@dataclass
class View:
    time: float
    gray: np.ndarray
    rotation: np.ndarray
    height: float
    points: np.ndarray
    mask: np.ndarray | None = None
    position: np.ndarray | None = None
    sigma_m: float = 0.
    index: int = -1
    ratio: float = 1.                 # Height over the keyframe's, and its error.
    ratio_sigma: float = 0.
    height_sigma: float = 0.
    descriptors: tuple | None = field(default=None, repr=False)
    evened: tuple | None = field(default=None, repr=False)       # Picture and points with strong edges capped.

    def even(self, count):
        if self.evened is None:
            gray = even_out(self.gray)
            self.evened = gray, ground_points(gray, count, self.mask)
        return self.evened


def ground_points(gray, count, mask=None, rows=4, columns=6):
    """Corners chosen separately in each part of the image.

    Corner strength is judged against the strongest one, so over the whole image a single
    glint or sheet of paper would hide ordinary ground texture everywhere else.
    """
    height, width = gray.shape
    each, found = math.ceil(count / (rows * columns)), []
    for top, bottom in ((height * r // rows, height * (r + 1) // rows) for r in range(rows)):
        for left, right in ((width * c // columns, width * (c + 1) // columns) for c in range(columns)):
            points = cv2.goodFeaturesToTrack(gray[top:bottom, left:right], each, .01, 8,
                                             mask=None if mask is None else mask[top:bottom, left:right])
            if points is not None:
                found.append(points + np.float32([left, top]))
    return np.concatenate(found) if found else None


def ground_homography(source, destination, position, intrinsics):
    """Pixels of `source` to pixels of `destination`, whose camera is displaced by `position`."""
    inverse = np.linalg.inv(intrinsics)
    ray = source.rotation @ inverse
    shift = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]) * source.height
    shift[0, 2], shift[1, 2] = -position[0], -position[1]
    shift[2, 2] = destination.height
    # A ground point is ray * source.height / ray_z, so scaling by ray_z gives this form.
    return intrinsics @ destination.rotation.T @ shift @ ray


def fit_displacement(before, after, tolerance, min_ratio, min_count):
    """Camera displacement, allowing a small height or heading mismatch between the views.

    Both nuisance terms are pulled towards zero, so an uneven spread of points cannot
    turn a noisy height reading into sideways motion.
    """
    usable = np.isfinite(before).all(axis=1) & np.isfinite(after).all(axis=1)
    before, after = before[usable], after[usable]
    if len(before) < min_count:
        return None
    motion = before - after
    keep = np.linalg.norm(motion - np.median(motion, axis=0), axis=1) < 3 * tolerance
    solution = None
    for _ in range(3):
        if keep.sum() < min_count or keep.mean() < min_ratio:
            return None
        a, m = after[keep], motion[keep]
        count = len(a)
        design = np.zeros((2 * count + 2, 4))
        design[:count, 0] = design[count:2 * count, 1] = 1.
        design[:count, 2], design[count:2 * count, 2] = a[:, 0], a[:, 1]
        design[:count, 3], design[count:2 * count, 3] = -a[:, 1], a[:, 0]
        # Priors of 3% scale and 1.5 degrees against the ground-position tolerance.
        design[-2, 2], design[-1, 3] = tolerance / .03, tolerance / math.radians(1.5)
        target = np.concatenate((m[:, 0], m[:, 1], (0., 0.)))
        solution = np.linalg.lstsq(design, target, rcond=None)[0]
        north = solution[0] + solution[2] * after[:, 0] - solution[3] * after[:, 1]
        east = solution[1] + solution[2] * after[:, 1] + solution[3] * after[:, 0]
        keep = np.linalg.norm(motion - np.column_stack((north, east)), axis=1) < tolerance
    if keep.sum() < min_count or keep.mean() < min_ratio:
        return None
    if abs(solution[2]) > .15 or abs(solution[3]) > math.radians(10):
        return None
    return solution[:2]


class FlowOdometry:
    def __init__(self, intrinsics, config=None, heights=None):
        self.heights = heights
        self.turn = 0.                # Add this to the given heading. The caller applies it to `rotation`.
        self.intrinsics = np.asarray(intrinsics, float)
        self.config = config or FlowConfig()
        self.keyframes = deque(maxlen=self.config.keyframes_kept)
        self.keyframe = self.previous = None
        self.position, self.velocity = np.zeros(2), np.zeros(2)
        self.velocity_known = False
        self.sigma_m = 0.
        self.state = WAITING
        self.reset_count = 0
        self.last_time = self.last_valid = None
        self.next_index = 0
        self.sift = cv2.SIFT_create(800)

    def update(self, time, gray, rotation, height, *, mask=None, degraded=False):
        if self.last_time is not None and time <= self.last_time:
            return self._result(time, -1, "stale_frame")
        self.last_time = time
        if self.last_valid is not None and time - self.last_valid > self.config.lost_after_s:
            self.state = LOST
        problem = self._input_problem(rotation, height)
        view = None
        if problem is None:
            view = self._view(time, gray, np.asarray(rotation, float), float(height), mask)
            if view is None:
                problem = "too_little_texture"
        if problem:
            return self._failed(time, problem)
        if self.keyframe is None:
            view.position = self.position.copy()
            self._add_keyframe(view)
            return self._accept(view, self.position, None, "first_frame", degraded, .9)
        if self.state == LOST:
            return self._recover(view, degraded)

        elapsed = view.time - self.previous.time
        step = self._track(self.previous, view, self.velocity * elapsed)
        if step is not None and np.linalg.norm(step[0]) > self.config.max_speed_m_s * elapsed:
            step = None
        if step is not None and self.heights:
            step = (step[3].moved[:2] * self.previous.height, *step[1:])
        predicted = self.position + (step[0] if step is not None else self.velocity * elapsed)
        anchored = self._track(self.keyframe, view, predicted - self.keyframe.position)
        position = self.keyframe.position + anchored[0] if anchored is not None else None
        if position is not None:
            limit = self.config.max_speed_m_s * (view.time - self.last_valid) + .05
            if np.linalg.norm(position - self.position) > limit:
                position = anchored = None
        if position is not None and self.heights:
            position = self.keyframe.position + self._settle(self.keyframe, view, anchored)[0]
        if position is None and step is None:
            return self._failed(time, "no_consistent_motion")
        if position is None and self.heights:
            predicted = self.position + self._settle(self.previous, view, step)[0]
        ratio = anchored[1] if anchored is not None else step[1]
        moved = step[0] / elapsed if step is not None else (position - self.position) / elapsed
        reason = "keyframe" if position is not None else "frame_to_frame"
        overlap = anchored[2] if anchored is not None else 0.
        return self._accept(view, position if position is not None else predicted, moved, reason,
                            degraded, ratio, overlap)

    def _settle(self, source, view, fit):
        """Take height and heading from the camera's own measurement, and work out the movement again with them."""
        motion = fit[3]
        view.ratio = motion.ratio * source.ratio
        view.ratio_sigma = view.ratio * math.hypot(motion.ratio_sigma / motion.ratio, source.ratio_sigma / source.ratio)
        known = self.heights.seen(view.time, view.ratio, view.ratio_sigma / view.ratio)
        if known is None:
            return fit
        self._turn(view, motion.turn)
        self.keyframe.height, below = known
        view.height, view.height_sigma = below, self.heights.sigma()
        return (motion.moved[:2] * source.height, *fit[1:])

    def _turn(self, view, angle):
        view.rotation = body_to_ned(0., 0., angle) @ view.rotation
        self.turn += angle

    def _input_problem(self, rotation, height):
        if rotation is None or not np.isfinite(rotation).all():
            return "missing_attitude"
        if rotation[2][2] < self.config.min_down_component:
            return "camera_not_facing_ground"
        if height is None or not math.isfinite(height):
            return "missing_height"
        if height < self.config.min_height_m:
            return "too_low"
        return None

    def _view(self, time, gray, rotation, height, mask):
        points = ground_points(gray, self.config.features, mask)
        if points is None or len(points) < self.config.min_inliers:
            return None
        return View(time, gray, rotation, height, points, mask)

    def _track(self, source, view, displacement):
        """Displacement from `source`, the matching share and the share of it still in view."""
        fit = self._follow(source, view, displacement, source.gray, view.gray, source.points)
        if fit is None and self.config.ignore_moving:
            old, points = source.even(self.config.features)
            if points is not None:
                fit = self._follow(source, view, displacement, old, view.even(self.config.features)[0], points, True)
        return fit

    def _follow(self, source, view, displacement, old, new, points, ignore_moving=False):
        predicted = ground_homography(source, view, displacement, self.intrinsics)
        height, width = new.shape
        expected = cv2.perspectiveTransform(points.astype(np.float64), predicted).astype(np.float32)
        flat = expected.reshape(-1, 2)
        inside = ((flat > 8) & (flat < np.array([width - 9, height - 9]))).all(axis=1)
        if inside.sum() < self.config.min_inliers:
            return None
        moving = None
        if ignore_moving:
            predicted, expected, inside, moving = self._leave_out_moving(old, new, predicted, expected)
            if inside.sum() < self.config.min_inliers:
                return None
        # Warping first leaves only a small residual, even after a turn or height change.
        warped = cv2.warpPerspective(old, predicted, (width, height), borderMode=cv2.BORDER_REPLICATE)
        settings = dict(winSize=(31, 31), maxLevel=4)
        begin = expected[inside]
        end, ok, _ = cv2.calcOpticalFlowPyrLK(warped, new, begin, None, **settings)
        back, back_ok, _ = cv2.calcOpticalFlowPyrLK(new, warped, end, None, **settings)
        good = ((ok.ravel() == 1) & (back_ok.ravel() == 1)
                & (np.linalg.norm(back - begin, axis=2).ravel() < 1.))
        fit = self._fit(source, view, points[inside][good], end[good])
        return None if fit is None else (*fit[:2], float(inside.mean() if moving is None else moving), fit[2])

    @staticmethod
    def _leave_out_moving(old, new, predicted, expected):
        """Line the pictures up better, then drop points where they still differ. Keeps the share in view."""
        height, width = new.shape
        warp = lambda matrix: cv2.warpPerspective(old, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
        over, half = warp(predicted), (width // 2, height // 2)
        a, b = (cv2.resize(i, half, interpolation=cv2.INTER_AREA).astype(np.float32) for i in (over, new))
        (x, y), response = cv2.phaseCorrelate(a, b, cv2.createHanningWindow(half, cv2.CV_32F))
        if response > .05:
            x, y = 2 * x, 2 * y
            predicted = np.array([[1., 0., x], [0., 1., y], [0., 0., 1.]]) @ predicted
            expected = expected + np.float32([x, y])
            over = warp(predicted)
        flat = expected.reshape(-1, 2)
        inside = ((flat > 8) & (flat < np.array([width - 9, height - 9]))).all(axis=1)
        return predicted, expected, inside & on_mask(still_mask(over, new), flat), float(inside.mean())

    def _fit(self, source, view, first, second, min_inliers=None, min_ratio=None):
        min_inliers = min_inliers or self.config.min_inliers
        min_ratio = min_ratio or self.config.min_inlier_ratio
        if view.mask is not None and len(second):
            pixel = np.clip(np.rint(second.reshape(-1, 2)).astype(int), 0,
                            np.array(view.mask.shape[::-1]) - 1)
            allowed = view.mask[pixel[:, 1], pixel[:, 0]] > 0
            first, second = first[allowed], second[allowed]
        if len(first) < min_inliers:
            return None
        matrix, mask = cv2.findHomography(first, second, cv2.RANSAC, 2., maxIters=1000, confidence=.995)
        if matrix is None or not np.isfinite(matrix).all():
            return None
        inliers = mask.ravel().astype(bool)
        if inliers.sum() < min_inliers or inliers.mean() < min_ratio:
            return None
        first, second = first[inliers], second[inliers]
        if cv2.contourArea(cv2.convexHull(second)) < self.config.min_coverage * view.gray.size:
            return None
        before = ground_offsets(first, self.intrinsics, source.rotation, source.height)
        after = ground_offsets(second, self.intrinsics, view.rotation, view.height)
        tolerance = max(.02, 4 * max(source.height, view.height) / self.intrinsics[0, 0])
        moved = fit_displacement(before, after, tolerance, self.config.min_inlier_ratio, min_inliers)
        motion = None
        if moved is not None and self.heights:
            motion = ground_motion(first, second, self.intrinsics, source.rotation, view.rotation)
        if moved is None or self.heights and motion is None:
            return None
        return moved, float(inliers.mean()), motion

    def _descriptors(self, view):
        if view.descriptors is None:
            view.descriptors = self.sift.detectAndCompute(view.gray, view.mask)
        return view.descriptors

    def _recover(self, view, degraded):
        gap = view.time - self.last_valid
        reach = self.config.max_speed_m_s * gap + .5
        points, features = self._descriptors(view)
        nearest = sorted(self.keyframes, key=lambda k: np.linalg.norm(k.position - self.position))
        matcher = cv2.BFMatcher(cv2.NORM_L2)
        for keyframe in nearest[:self.config.recovery_candidates]:
            old_points, old_features = self._descriptors(keyframe)
            if features is None or old_features is None or len(features) < 2:
                continue
            pairs = [p for p in matcher.knnMatch(old_features, features, k=2) if len(p) == 2]
            pairs = [a for a, b in pairs if a.distance < .75 * b.distance]
            if len(pairs) < self.config.proposal_inliers:
                continue
            first = np.float32([old_points[m.queryIdx].pt for m in pairs]).reshape(-1, 1, 2)
            second = np.float32([points[m.trainIdx].pt for m in pairs]).reshape(-1, 1, 2)
            proposal = self._fit(keyframe, view, first, second, self.config.proposal_inliers,
                                 self.config.proposal_ratio)
            # Loose matches only suggest where to look. The normal tracking gates must agree.
            fit = self._track(keyframe, view, proposal[0]) if proposal is not None else None
            if fit is None:
                continue
            position = keyframe.position + fit[0]
            if np.linalg.norm(position - self.position) <= reach:
                self.reset_count += 1
                self.sigma_m, self.keyframe = keyframe.sigma_m, keyframe
                if self.heights:
                    self.heights.mark_known(keyframe.height, max(keyframe.height_sigma, .02 * keyframe.height))
                    position = keyframe.position + self._settle(keyframe, view, fit)[0]
                return self._accept(view, position, None, "relocalised", degraded, fit[1], fit[2])
        elapsed = view.time - self.previous.time
        step = self._track(self.previous, view, np.zeros(2)) if elapsed <= self.config.lost_after_s else None
        if step is None or np.linalg.norm(step[0]) > self.config.max_speed_m_s * elapsed:
            self.previous = view
            return self._result(view.time, -1, "searching")
        # The place is new, so distance covered while lost stays unknown.
        self.reset_count += 1
        self.position = self.position + step[0]
        self.sigma_m += self.config.unseen_drift_m_s * gap
        view.position, view.sigma_m = self.position.copy(), self.sigma_m
        self._add_keyframe(view)
        return self._accept(view, self.position, step[0] / elapsed, "resumed_without_place", degraded, step[1])

    def _add_keyframe(self, view):
        if self.heights:
            if self.keyframe is not None:
                self._turn(view, -self.turn * (1 - math.exp((self.keyframe.time - view.time) / self.config.compass_s)))
            view.ratio, view.ratio_sigma, view.height_sigma = 1., 0., self.heights.sigma()
            self.heights.mark()
        view.index = self.next_index
        self.next_index += 1
        self.keyframes.append(view)
        self.keyframe = view

    def _accept(self, view, position, velocity, reason, degraded, ratio, overlap=1.):
        travelled = float(np.linalg.norm(position - self.keyframe.position))
        self.sigma_m = self.keyframe.sigma_m + self.config.distance_error * travelled
        if view.position is None:
            self.sigma_m = math.hypot(self.sigma_m, self.config.keyframe_noise_m)
        self.position = np.array(position, float)
        self.velocity_known = velocity is not None
        self.velocity = np.array(velocity, float) if self.velocity_known else np.zeros(2)
        if overlap < self.config.keyframe_overlap:
            view.position, view.sigma_m = self.position.copy(), self.sigma_m
            self._add_keyframe(view)
        self.previous, self.last_valid = view, view.time
        self.state = DEGRADED if degraded else TRACKING
        quality = min(60, round(100 * ratio)) if degraded else round(100 * ratio)
        return self._result(view.time, quality, reason)

    def _failed(self, time, reason):
        if self.state in (TRACKING, DEGRADED):
            self.state = DEGRADED
        return self._result(time, -1, reason)

    def _result(self, time, quality, reason):
        return Estimate(time, self.state, self.position.copy(), self.velocity.copy(), self.sigma_m,
                        int(quality), self.reset_count, reason,
                        self.keyframe.index if self.keyframe is not None else -1,
                        self.velocity_known and quality >= 0)
