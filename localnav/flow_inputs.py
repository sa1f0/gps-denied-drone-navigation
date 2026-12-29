"""Attitude and height at the moment an image was taken, for live flight and replay."""
from bisect import bisect_left, bisect_right
from collections import deque
import math

import numpy as np


def pressure_altitude(pressure_hpa):
    return 44330 * (1 - (pressure_hpa / 1013.25) ** .190295)


class History:
    """Recent timed samples. It never guesses beyond the newest one."""

    def __init__(self, angular=False, keep_s=10.):
        self.angular, self.keep_s = angular, keep_s
        self.times, self.values = [], []

    def add(self, time, value):
        if self.times and time <= self.times[-1]:
            return
        self.times.append(time)
        self.values.append(np.asarray(value, float))
        if self.times[-1] - self.times[0] > 2 * self.keep_s:
            cut = bisect_left(self.times, time - self.keep_s)
            del self.times[:cut], self.values[:cut]

    def at(self, time, max_gap):
        index = bisect_left(self.times, time)
        if index == len(self.times):
            return None
        if self.times[index] == time:
            return self.values[index]
        if index == 0 or self.times[index] - self.times[index - 1] > max_gap:
            return None
        start, end = self.times[index - 1], self.times[index]
        change = self.values[index] - self.values[index - 1]
        if self.angular:
            change = (change + math.pi) % (2 * math.pi) - math.pi
        return self.values[index - 1] + (time - start) / (end - start) * change

    def between(self, start, end):
        return self.values[bisect_left(self.times, start):bisect_right(self.times, end)]


class ClockMap:
    """Flight-controller time on the Pi clock, using the fastest recent delivery.

    This removes varying delay. The constant part of the delay has to be measured.
    """

    def __init__(self, window_s=30.):
        self.window_s = window_s
        self.offsets = deque()
        self.last = None

    def add(self, source_s, received_s):
        if self.last is not None and source_s < self.last - 1.:
            raise ValueError("The flight controller restarted. Start a new recording.")
        self.last = source_s
        offset = received_s - source_s
        while self.offsets and self.offsets[-1][1] >= offset:
            self.offsets.pop()
        self.offsets.append((received_s, offset))
        while self.offsets[0][0] < received_s - self.window_s:
            self.offsets.popleft()
        return source_s + self.offsets[0][1]


class HeightTracker:
    """Camera height above flat ground from a rangefinder, bridged briefly by pressure."""

    def __init__(self, range_frd=(0., 0., 0.), camera_frd=(0., 0., 0.), max_range_m=2., bridge_s=2.):
        self.offset = np.asarray(range_frd, float) - np.asarray(camera_frd, float)
        self.max_range_m, self.bridge_s = max_range_m, bridge_s
        self.ranges, self.pressures = History(), History()

    def add_range(self, time, slant_m):
        if math.isfinite(slant_m) and 0 < slant_m <= self.max_range_m:
            self.ranges.add(time, slant_m)

    def add_pressure(self, time, pressure_hpa):
        if math.isfinite(pressure_hpa) and pressure_hpa > 0:
            self.pressures.add(time, pressure_altitude(pressure_hpa))

    def at(self, time, body_rotation):
        slant, degraded = self.ranges.at(time, .35), False
        if slant is None:
            index = bisect_right(self.ranges.times, time) - 1
            if index < 0:
                return None
            age = time - self.ranges.times[index]
            slant = self.ranges.values[index]
            if age > .15:
                before = self.pressures.between(self.ranges.times[index] - .25, self.ranges.times[index] + .25)
                now = self.pressures.between(time - .25, time + .25)
                if age > self.bridge_s or not before or not now:
                    return None
                climb = float(np.mean(now) - np.mean(before))
                return float(slant * body_rotation[2, 2] + climb + (body_rotation @ self.offset)[2]), True
        return float(slant * body_rotation[2, 2] + (body_rotation @ self.offset)[2]), degraded
