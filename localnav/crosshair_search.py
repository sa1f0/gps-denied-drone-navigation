"""Search an area nobody has mapped for a printed crosshair, then hover over it.

The drone flies lanes over the area on optical flow. SLAM draws a map on the way and corrects the drift.
A few photos a second are searched for the crosshair. When several of them put it in the same place, the
drone flies there. Nothing about the area is known beforehand except its size.

GPS is not used here. All places are metres north and east of where the search began.
"""
import asyncio
import json
import math

import cv2
import numpy as np

from .crosshair import CrosshairFinder, Sightings
from .dataset import camera_arm_timestamp
from .slam_runtime import SlamRuntime


def lanes(side_m, height_m, hfov_deg, aspect=9 / 16, overlap_m=.35):
    """Corners of a back-and-forth route (forward, right) that shows every part of a square, seen from its middle.

    The overlap is wider than the crosshair, so one lane always sees all of it.
    """
    wide = 2 * height_m * math.tan(math.radians(hfov_deg) / 2)
    if wide <= 2 * overlap_m:
        raise ValueError("Fly higher: the photo is too narrow for lanes.")
    outer = max(0., side_m / 2 - wide / 2 + overlap_m / 2)
    count = math.ceil(2 * outer / (wide - overlap_m)) + 1
    end = side_m / 2 - wide * aspect / 2 + overlap_m / 2
    corners = []
    for i, right in enumerate(np.linspace(outer, -outer, count) if count > 1 else [0.]):
        corners += [(end, right), (-end, right)][::1 if i % 2 == 0 else -1]
    return [(float(f), float(r)) for f, r in corners]


def view_angles(lens, camera_yaw_deg):
    """What the photo shows across and along the drone: (horizontal field of view in degrees, height / width).

    A camera mounted at an odd angle counts as its narrow side both ways.
    """
    (width, height), (fx, fy) = lens.size, (lens.full[0, 0], lens.full[1, 1])
    wide, tall = width / fx, height / fy        # Metres of ground per metre of height.
    turn = abs((camera_yaw_deg + 90) % 180 - 90)
    if turn > 70:
        wide, tall = tall, wide
    elif turn > 20:
        wide = tall = min(wide, tall)
    return math.degrees(2 * math.atan(wide / 2)), tall / wide


def longest_s(corners, side_m, *, speed_m_s=.5, pause_s=1., over_s=10., spare_s=30.):
    """Time for the whole search, with the way back from the furthest corner."""
    way = np.vstack([[0., 0.], corners])
    metres = np.linalg.norm(np.diff(way, axis=0), axis=1).sum() + 1.5 * side_m
    return float(metres / speed_m_s + pause_s * len(corners) + over_s + spare_s)


class CrosshairSearch:
    """Says where the drone should be at each moment. Give `path` to HandOver.

    SEARCHING -> GOING -> OVER -> DONE, or MISSING when the whole area shows nothing.
    With `map_all`, it finishes the lanes first and then returns to where the crosshair was.
    """

    def __init__(self, corners, *, speed_m_s=.5, pause_s=1., over_s=10., map_all=False, on_state=None):
        self.corners = [np.array(c, float) for c in corners]
        self.speed, self.pause, self.over_s, self.map_all = speed_m_s, pause_s, over_s, map_all
        self.on_state = on_state or (lambda state, place: None)
        self.state, self.place = "SEARCHING", None
        self.at, self.next, self.wait_until, self.last, self.over_at = np.zeros(2), 0, 0., None, None

    @property
    def finished(self):
        return self.state in ("DONE", "MISSING")

    def seen(self, place):
        """The agreed place of the crosshair. Newer answers replace older ones."""
        if self.finished:
            return
        first, self.place = self.place is None, np.asarray(place, float)
        if first:
            self.on_state("FOUND", self.place)
            if not self.map_all:
                self._enter("GOING")

    def _enter(self, state):
        self.state = state
        self.on_state(state, self.place)

    def _step(self, goal, far):
        gap = goal - self.at
        distance = np.linalg.norm(gap)
        self.at = goal.copy() if distance <= far else self.at + gap * far / distance
        return distance <= far

    def path(self, seconds):
        elapsed, self.last = (0. if self.last is None else max(0., seconds - self.last)), seconds
        far = self.speed * min(elapsed, .5)
        if self.state == "SEARCHING":
            if self.next == len(self.corners):
                if seconds >= self.wait_until:
                    self._enter("MISSING" if self.place is None else "GOING")
            elif seconds >= self.wait_until and self._step(self.corners[self.next], far):
                self.next, self.wait_until = self.next + 1, seconds + self.pause
        elif self.state == "GOING":
            if self._step(self.place, far):
                self.over_at = seconds + 2.     # Let the drone settle.
                self._enter("OVER")
        elif self.state == "OVER":
            self._step(self.place, far)
            if seconds >= self.over_at + self.over_s:
                self._enter("DONE")
        return self.at


class SearchRuntime(SlamRuntime):
    """Also looks for the crosshair, in a thread and only when the last look is finished."""

    def __init__(self, pipeline, submit, *, finder=None, look_every_s=.2, on_place=None, **options):
        super().__init__(pipeline, submit, **options)
        self.finder, self.look_every_s = finder or CrosshairFinder(), look_every_s
        self.on_place = on_place or (lambda place: None)
        self.sightings, self.looking, self.looked_at = Sightings(), None, -math.inf
        self.origin = None          # Camera position when the search began. Nothing counts before that.

    async def process(self, frame):
        await super().process(frame)
        stamp, estimate = camera_arm_timestamp(frame) / 1e9, self.estimate
        if (self.origin is None or self.looking and not self.looking.done() or stamp - self.looked_at < self.look_every_s
                or estimate.quality < 0 or abs(estimate.time - stamp) > 1e-6):
            return
        pose = self.pipeline.orientation(stamp)
        if pose.rotation is None or pose.height is None:
            return
        self.looked_at = stamp
        self.looking = asyncio.create_task(self._look(frame["jpeg"], stamp, pose, estimate))

    async def _look(self, jpeg, stamp, pose, estimate):
        def work():
            gray = self.pipeline.lens(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE))
            return self.finder.find(gray, self.pipeline.lens.full, pose.rotation, pose.height)
        try:
            found = await asyncio.to_thread(work)
        except Exception as error:              # A failed look must never stop the vision that holds the drone.
            self.counts["look_errors"] += 1
            if self.recorder:
                self.recorder.add("events", dict(t=stamp, event="look_error", error=repr(error)))
            return
        self.counts["looks"] += 1
        if not found:
            return
        spot, likeness = found
        self.counts["sightings"] += 1
        place = estimate.position + spot - self.origin
        agreed = self.sightings.add(place)
        if self.recorder:
            self.recorder.add("events", dict(t=stamp, event="crosshair", place=place.tolist(), likeness=likeness,
                                             agreed=agreed is not None))
        if agreed is not None:
            self.on_place(agreed)


def draw_result(folder, drawn, start, place):
    """The SLAM map with the flown path and the crosshair on it, saved as search_map.jpg. Returns (picture, scale)."""
    image = cv2.imread(str(folder / "slam_map.jpg"))
    if image is None:
        return None
    pixel = lambda spot: ((spot[1] - drawn["west"]) / drawn["metres_per_pixel"], (drawn["north"] - spot[0]) / drawn["metres_per_pixel"])
    rows = [json.loads(line) for line in (folder / "flow.jsonl").read_text(encoding="utf-8").splitlines()]
    way = np.array([pixel((r["north_m"] - start[0], r["east_m"] - start[1])) for r in rows if r["quality"] >= 0])
    if len(way) > 1:
        cv2.polylines(image, [np.round(way * 8).astype(np.int32)], False, (59, 134, 231), 2, cv2.LINE_AA, 3)
    if place is not None:
        x, y = (round(v) for v in pixel(np.asarray(place) - start))
        cv2.circle(image, (x, y), 26, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.circle(image, (x, y), 26, (60, 210, 255), 3, cv2.LINE_AA)
    scale = min(1., 1200 / max(image.shape[:2]))
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(folder / "search_map.jpg"), image)
    return image, scale
