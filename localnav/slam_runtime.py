"""Optical flow at camera speed, corrected by a map the drone draws while it flies. No map is needed beforehand.

    flow    every photo          smooth and quick, but its error grows with the distance flown
    SLAM    a few times a second recognises ground seen before and says how far off flow has become

SLAM runs in a separate process, so flow never waits for it. What the drone gets is always flow plus a
correction. The correction changes slowly, and only when SIFT and RANSAC really recognised a saved photo.
If SLAM stops, is lost or says something implausible, the drone simply continues on flow.

GPS is not used here.
"""
from collections import deque
from dataclasses import dataclass, replace
import math
import time

import numpy as np

from .dataset import camera_arm_timestamp
from .flow_pipeline import FlowPipeline, Lens
from .flow_runtime import FlowRuntime


@dataclass(frozen=True)
class CorrectionConfig:
    slew_m_s: float = .2          # Fastest the sent position moves towards a correction.
    settle_s: float = 1.          # Small corrections fade in over about this time.
    small_m: float = .15          # A larger change must be repeated before it is believed.
    repeats: int = 3
    repeat_m: float = .15
    plausible_m: float = .3       # Never correct by more than this plus...
    plausible_sigmas: float = 4.  # ...this many times flow's own expected error.
    keep_s: float = 5.            # Oldest answer that can still be used.
    growth: float = .04           # Expected flow error per metre since the last recognised photo.


class Corrector:
    """Slowly moves flow's position to where SLAM says the drone is."""

    def __init__(self, config=None):
        self.config = config or CorrectionConfig()
        self.history = deque()                      # time, flow position, flow's expected error, distance flown
        self.start = None                           # Flow position of the map's zero.
        self.piece = None
        self.target, self.sent = np.zeros(2), np.zeros(2)
        self.waiting, self.previous = [], None
        self.sigma, self.sigma_at = None, 0.        # Of the last used answer, and the distance flown then.
        self.distance = 0.
        self.counts = dict(used=0, repeated=0, waiting=0, implausible=0, other_piece=0)

    def flow(self, estimate):
        c, before = self.config, self.previous
        elapsed = max(0., estimate.time - before.time) if before else 0.
        if before is not None:
            self.distance += float(np.linalg.norm(estimate.position - before.position))
        self.previous = estimate
        self.history.append((estimate.time, estimate.position.copy(), estimate.sigma_m, self.distance))
        while self.history[0][0] < estimate.time - c.keep_s:
            self.history.popleft()
        gap = self.target - self.sent
        far = float(np.linalg.norm(gap))
        if far > 1e-9:
            self.sent = self.sent + gap * min(1 - math.exp(-elapsed / c.settle_s), c.slew_m_s * elapsed / far)
        if self.sigma is None:
            return estimate
        # The part of the correction still being fed in counts as error.
        sigma = math.hypot(self.sigma + c.growth * (self.distance - self.sigma_at), np.linalg.norm(self.target - self.sent))
        return replace(estimate, position=estimate.position + self.sent, sigma_m=max(.02, sigma))

    def place(self, seconds, position, piece, sigma_m):
        """Use SLAM's position for the photo taken at `seconds`. Returns what was done with it."""
        c, position = self.config, np.asarray(position, float)
        row = min(self.history, key=lambda r: abs(r[0] - seconds), default=None)
        if row is None or abs(row[0] - seconds) > .1:
            return "too_old"
        _, flow, expected, distance = row
        if self.start is None:
            self.start, self.piece = flow - position, piece
        if piece != self.piece:
            # A separate piece of map has its own zero, so it can't say anything about the drone's position.
            self.counts["other_piece"] += 1
            return "other_piece"
        wanted = self.start + position - flow
        if np.linalg.norm(wanted) > c.plausible_m + c.plausible_sigmas * expected:
            self.waiting = []
            self.counts["implausible"] += 1
            return "implausible"
        action = "used"
        if np.linalg.norm(wanted - self.target) > c.small_m:
            if self.waiting and np.linalg.norm(wanted - np.mean(self.waiting, axis=0)) > c.repeat_m:
                self.waiting = []
            self.waiting.append(wanted)
            if len(self.waiting) < c.repeats:
                self.counts["waiting"] += 1
                return "waiting"
            wanted, action = np.mean(self.waiting, axis=0), "repeated"
        self.waiting, self.target = [], wanted
        self.sigma, self.sigma_at = sigma_m, distance
        self.counts[action] += 1
        return action


# --- the SLAM process ---------------------------------------------------------------------------

_mapper = None


class FlightMapper:
    """The map, for one photo at a time."""

    def __init__(self, config, slam=None):
        from .slam_map import SlamConfig, SlamMap
        self.config, self.lens = config, None
        self.map = SlamMap(slam or SlamConfig(), metric=True)

    def add(self, seconds, jpeg, height, rotation, moved):
        import cv2
        from .slam_map import Moved, plane
        began = time.perf_counter()
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.lens = self.lens or Lens(self.config, image.shape[1::-1])
        step = None
        if moved is not None:
            far = math.hypot(*moved)
            step = Moved((1 + 0j, complex(*moved)), (.01, .005 + .04 * far))
        place = self.map.add(self.lens(image), plane(self.lens.full, height, rotation), step, seconds, height=height)
        recognised = place.known and place.inliers > 0
        # The FC wants one error for the position. The map knows it from how its links hang together.
        sigma = self.map.sigma(place.keyframe) if recognised else 0.
        return dict(state=place.state, recognised=recognised, north=place.b.real, east=place.b.imag, piece=place.piece,
                    sigma_m=float(math.hypot(sigma, .02)), inliers=int(place.inliers), loops=int(place.loops),
                    photos=len(self.map.keyframes), slam_s=time.perf_counter() - began)

    def save(self, folder):
        """Writes the map the drone drew."""
        import cv2
        picture, scale, corner = self.map.picture((1600, 1200))
        if scale is None:
            return None
        cv2.imwrite(str(folder / "slam_map.jpg"), picture)
        return dict(metres_per_pixel=float(scale), north=float(corner[0]), west=float(corner[1]), photos=len(self.map.keyframes),
                    pieces=len(np.unique(self.map.piece)), memory_mb=self.map.memory_mb(), **self.map.counts)


def _leave_with_parent():
    """If the flight program is killed, this process must not stay behind and use the Pi's processor."""
    import multiprocessing
    import os
    multiprocessing.parent_process().join()
    os._exit(0)


def _start(threads, settings):
    global _mapper
    import os
    import threading
    threading.Thread(target=_leave_with_parent, daemon=True).start()
    import cv2
    cv2.setNumThreads(threads)
    if hasattr(os, "sched_setscheduler"):
        # Flow comes first: this process only gets processor time that nothing else wants.
        for thread in os.listdir("/proc/self/task"):
            os.sched_setscheduler(int(thread), os.SCHED_IDLE, os.sched_param(0))
    _mapper = FlightMapper(**settings)


def map_photo(*photo):
    return _mapper.add(*photo)


def save_map(folder):
    return _mapper.save(folder)


def slam_process(threads=1, **settings):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    pool = ProcessPoolExecutor(1, multiprocessing.get_context("spawn"), _start, (threads, settings))
    try:
        pool.submit(math.sqrt, 1).result(timeout=60)
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    return pool


def stop_process(pool):
    """Ends the SLAM process at once, even if it hangs. Never waits."""
    workers = list((getattr(pool, "_processes", None) or {}).values())
    pool.shutdown(wait=False, cancel_futures=True)
    for worker in workers:
        worker.kill()


# --- beside the flow ----------------------------------------------------------------------------

class SlamPipeline(FlowPipeline):
    def __init__(self, config=None, correction=None):
        super().__init__(config)
        self.corrector, self.raw = Corrector(correction), None

    def update(self, time, rectified, pose, mask=None):
        self.raw = super().update(time, rectified, pose, mask)
        return self.corrector.flow(self.raw)


class PhotoFeeder:
    """Picks the photos for SLAM and says how far flow moved between them."""

    def __init__(self, submit, every_s=.2, min_height_m=.5):
        self.submit, self.every_s, self.min_height_m = submit, every_s, min_height_m
        self.last, self.last_at = None, -math.inf

    def offer(self, seconds, jpeg, pose, raw):
        """Returns a future, or None if this photo isn't needed."""
        if seconds - self.last_at < self.every_s or pose.height is None or pose.height < self.min_height_m or pose.rotation is None:
            return None
        usable = raw is not None and raw.quality >= 0 and abs(raw.time - seconds) < 1e-6
        moved = None
        if usable and self.last is not None and self.last.reset_count == raw.reset_count:
            moved = tuple(map(float, raw.position - self.last.position))
        self.last, self.last_at = raw if usable else None, seconds
        return self.submit(seconds, jpeg, pose.height, pose.rotation, moved)


class SlamRuntime(FlowRuntime):
    """`submit(seconds, jpeg, height, rotation, moved)` starts one SLAM step and returns a future."""

    def __init__(self, pipeline, submit, *, every_s=.2, **options):
        super().__init__(pipeline, **options)
        self.feeder, self.job, self.ages = PhotoFeeder(submit, every_s), None, []
        self.stopped, self.photos, self.answered_at = False, 0, None

    def status(self, silent_s=3.):
        """For the pilot: is SLAM answering, and how far does it move the position?"""
        late = self.job is not None and self.clock() - self.job[0] > silent_s
        return dict(state="stopped" if self.stopped else "silent" if late else "working" if self.answered_at is not None else "waiting",
                    photos=self.photos, used=self.counts["slam_used"] + self.counts["slam_repeated"],
                    correction_m=float(np.linalg.norm(self.pipeline.corrector.sent)))

    async def process(self, frame):
        stamp = camera_arm_timestamp(frame) / 1e9
        self._collect()
        await super().process(frame)
        self._collect()
        if self.job is None and not self.stopped:
            try:
                future = self.feeder.offer(stamp, frame["jpeg"], self.pipeline.orientation(stamp), self.pipeline.raw)
            except Exception as error:      # Such as a process that has died. Flow carries on without it.
                self._fail(error)
                return
            self.job = (stamp, future) if future is not None else None

    def _fail(self, error):
        from concurrent.futures import BrokenExecutor
        self.counts["slam_errors"] += 1
        self.stopped = self.stopped or isinstance(error, (BrokenExecutor, RuntimeError)) and self.counts["slam_errors"] > 2
        if self.recorder:
            self.recorder.add("events", dict(t=self.clock(), event="slam_error", error=repr(error)))

    def _collect(self):
        if self.job is None or not self.job[1].done():
            return
        (stamp, future), self.job = self.job, None
        try:
            row = future.result()
        except Exception as error:
            return self._fail(error)
        self.photos, self.answered_at = row["photos"], self.clock()
        corrector = self.pipeline.corrector
        action = (corrector.place(stamp, (row["north"], row["east"]), row["piece"], row["sigma_m"])
                  if row["recognised"] else "not_recognised")
        self.counts[f"slam_{action}"] += 1
        self.ages.append(self.clock() - stamp)
        if self.recorder:
            self.recorder.add("events", dict(t=stamp, done_s=self.clock(), event="slam", action=action, **row,
                                             correction_m=corrector.target.tolist()))

    def summary(self):
        ages = sorted(self.ages)
        return super().summary() | dict(slam_photos=len(ages), slam_age_s_p50=ages[len(ages) // 2] if ages else None,
                                        slam_age_s_p95=ages[int(.95 * len(ages))] if ages else None)
