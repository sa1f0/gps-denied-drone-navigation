"""Hand position control from GPS to vision, hold, and hand it back.

The caller flies there on GPS first. This never arms. It stops commanding for good as
soon as the FC leaves GUIDED, because that means the pilot has taken over.
"""
import asyncio
from collections import deque
from dataclasses import dataclass
import math

import numpy as np

from .flow_inputs import History
from .flow_odometry import LOST
from .geometry import body_to_ned
from .mavlink import position_target
from .x500_guided import MissionStopped, require_guided

SET_SOURCE = 42007   # MAV_CMD_SET_EKF_SOURCE_SET
GPS_SET, VISION_SET = 1, 2
NO_POSITION = 128 | 1024   # EKF constant-position mode or not initialised.


@dataclass(frozen=True)
class HoldSettings:
    hold_s: float = 60.
    steady_s: float = 5.
    agree_m: float = .3
    lost_grace_s: float = 0.     # Return to GPS at once unless a test says otherwise.
    timeout_s: float = 30.


def route_path(corners, speed, pause):
    """Metres from the start at each second: straight legs with a pause at every corner.

    Returns the path, its length in seconds, and when the pause at each corner ends."""
    legs, t = [], pause
    for a, b in zip(corners, corners[1:]):
        a, b = np.array(a, float), np.array(b, float)
        seconds = np.linalg.norm(b - a) / speed
        legs.append((t, seconds, a, b))
        t += seconds + pause

    def at(now):
        place = np.array(corners[0], float)
        for begin, seconds, a, b in legs:
            if now >= begin:
                place = a + (b - a) * min(1., (now - begin) / seconds)
        return place
    return at, t, [begin + seconds + pause for begin, seconds, _, _ in legs]


class VisionLost(MissionStopped):
    pass


class HandOver:
    """`position_at` only compares and aligns. The FC's position never enters the estimate."""

    def __init__(self, link, runtime, down, settings=None, result=None, camera_frd=(0., 0., 0.)):
        self.link, self.runtime, self.down = link, runtime, down
        self.settings = settings or HoldSettings()
        self.result = result if result is not None else {}
        self.camera = np.asarray(camera_frd, float)
        self.fc = History()
        self.pairs = deque()
        self.last_pair = None
        self.on_vision = False
        self.finish = False   # Set True to end the hold early and return to GPS.
        self.path = None      # Optional: seconds into the hold -> metres north, east of the hold point.
        self.yaw = None       # Optional: keep the nose this way. Otherwise the FC turns it along the path.

    def receive(self, name, fields, received_s):
        if name == "LOCAL_POSITION_NED":
            self.fc.add(received_s, (fields["x"], fields["y"]))

    def sample(self):
        """Offset between the FC's position and vision at the latest measured image."""
        estimate = self.runtime.estimate
        if estimate is None or estimate.quality < 0 or estimate.time == self.last_pair:
            return
        position = self.fc.at(estimate.time, .5)
        angles = self.runtime.pipeline.attitude.at(estimate.time, .5)
        if position is None or angles is None:
            return
        self.last_pair = estimate.time
        vehicle = estimate.position - (body_to_ned(*angles) @ self.camera)[:2]
        self.pairs.append((estimate.time, position - vehicle, estimate.reset_count))
        while self.pairs[0][0] < estimate.time - self.settings.steady_s:
            self.pairs.popleft()

    def agreement(self):
        """Largest change in the offset over the comparison window, or None while it is too short."""
        steady = self.settings.steady_s
        if (self.runtime.steady_for() < steady or len(self.pairs) < 10
                or self.pairs[-1][0] - self.pairs[0][0] < .8 * steady or self.pairs[0][2] != self.pairs[-1][2]):
            return None
        offsets = np.array([p[1] for p in self.pairs])
        return float(np.linalg.norm(offsets - offsets.mean(axis=0), axis=1).max())

    async def use(self, source):
        require_guided(self.link, armed=True)
        await self.select(source)

    async def select(self, source):
        # Count as on vision from the moment it is asked for, so a lost reply is never taken as GPS.
        self.on_vision = self.on_vision or source == VISION_SET
        await self.link.command(SET_SOURCE, [source, 0, 0, 0, 0, 0, 0], timeout=4)
        self.on_vision = source == VISION_SET

    async def restore_gps(self, attempts=3):
        """Put the position source back on GPS in any mode. This never moves the drone by itself."""
        for attempt in range(attempts):
            if not self.on_vision:
                return True
            try:
                await self.select(GPS_SET)
            except (RuntimeError, asyncio.TimeoutError) as error:
                self.result["restore_gps_error"] = str(error) or type(error).__name__
                await asyncio.sleep(.3)
        return not self.on_vision

    async def compare(self):
        clock = self.runtime.clock
        end = clock() + self.settings.timeout_s
        spread = None
        while clock() < end:
            require_guided(self.link, armed=True)
            self.sample()
            spread = self.agreement()
            if spread is not None and spread <= self.settings.agree_m:
                self.result["agreement_m"] = spread
                return
            await asyncio.sleep(.02)
        raise MissionStopped("Vision was not steady in time. Staying on GPS." if spread is None else
                             f"Vision and GPS disagree by {spread:.2f} m. Staying on GPS.")

    async def hold(self, started=None):
        """Hold on vision. Any failure except a pilot takeover puts the FC back on GPS."""
        await self.compare()
        clock, settings = self.runtime.clock, self.settings
        recent = [p[1] for p in self.pairs if p[0] >= self.pairs[-1][0] - 1.]
        self.runtime.output.offset = np.mean(recent, axis=0)
        self.result["sent_offset_m"] = self.runtime.output.offset.tolist()
        target = np.mean([v for v in self.fc.between(clock() - 1., clock())], axis=0)
        try:
            await self.use(VISION_SET)
            begun = clock()
            self.result.update(vision_started_s=begun, hold_target_ne_m=target.tolist())
            if started:
                started()
            lost_at = last_target = None
            while clock() - begun < settings.hold_s and not self.finish:
                require_guided(self.link, armed=True)
                now = clock()
                if self.runtime.state == LOST:
                    lost_at = lost_at if lost_at is not None else now
                    if now - lost_at >= settings.lost_grace_s:
                        raise VisionLost("Vision was lost during the hold.")
                else:
                    lost_at = None
                    if last_target is None or now - last_target >= (.1 if self.path else .5):
                        aim = target + self.path(now - begun) if self.path else target
                        await self.link.send("SET_POSITION_TARGET_LOCAL_NED",
                                             position_target(float(aim[0]), float(aim[1]), self.down, self.yaw))
                        last_target = now
                flags = (self.link.fresh("EKF_STATUS_REPORT", 3) or {}).get("flags", 0)
                if flags & NO_POSITION:
                    raise VisionLost("The FC stopped using the vision position.")
                await asyncio.sleep(.05)
            self.result["held_s"] = clock() - begun
        except MissionStopped as error:
            self.result.update(hold_error=str(error), held_s=clock() - self.result.get("vision_started_s", clock()))
            if isinstance(error, VisionLost):
                await self.use(GPS_SET)
                self.result["returned_to_gps_after_loss"] = True
            raise
        await self.use(GPS_SET)


def drift(points, begin, end):
    """Largest and p95 true distance from where the hold began."""
    window = np.array([(n, e) for t, n, e in points if begin <= t <= end])
    if len(window) < 2:
        return None
    distance = np.linalg.norm(window - window[0], axis=1)
    return dict(max_m=float(distance.max()), p95_m=float(np.percentile(distance, 95)), final_m=float(distance[-1]),
                samples=len(window), seconds=end - begin)
