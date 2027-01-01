"""Height from air pressure and a short-range laser together.

Measured on our own recordings (docs/results/pi_and_real_flight.md):
- Pressure jitters by 13 to 20 cm a reading. Outdoors it also wanders by 10 to 40 cm, parked or flying, at any height.
- The laser is right to 2 cm close to the ground. Higher up in daylight it reads too low, never too high.
So the laser says where the ground is, and pressure carries the height from there.
The accelerometer makes it smooth. Flow can't follow a height that jumps between pictures.
"""
import math

import numpy as np

from .flow_inputs import History, pressure_altitude


class HeightFilter:
    """Same use as HeightTracker.

    The state is height, climb rate, pressure drift, the
    gap between the two pressure sensors, and the accelerometer's error."""

    SURE_M, LIKELY_M = .45, .6       # Laser readings below SURE_M were right 85 times of 86, and up to LIKELY_M mostly.
    LASER_M, PRESSURE_M = .02, (.20, .15)
    ACCELERATION = 2.                # Without an accelerometer: how hard the drone may climb, in m/s2.
    FELT, FELT_DRIFT = .04, .01      # With one: climb rate error after one second, and drift of its zero.
    DRIFT = .1 / math.sqrt(30)
    GUST_M = .15                     # Pressure wander that comes and goes. The laser removes it only near the ground.
    ODD_S, ODD_GAP_S = .3, .25       # How long low readings must go on, without a gap, to overrule pressure.
    SILENCE_S = .5
    WEAK, USELESS = .25, .4          # Uncertainty as a share of the height.

    def __init__(self, range_frd=(0., 0., 0.), camera_frd=(0., 0., 0.), max_range_m=2.):
        self.range_frd, self.camera_frd = np.asarray(range_frd, float), np.asarray(camera_frd, float)
        self.max_range_m = max_range_m
        self.before = {}             # Pressure heights from before the first laser reading.
        self.state = self.cov = self.time = self.heard = None
        self.odd_since, self.odd_last = None, -math.inf
        self.felt = self.felt_at = None
        self.past = History(keep_s=2.)

    def add_range(self, time, slant_m, body_rotation):
        if not (math.isfinite(slant_m) and 0 < slant_m <= self.max_range_m):
            return
        reading = slant_m * body_rotation[2, 2]
        height = reading + (body_rotation @ self.range_frd)[2]
        if self.state is None:
            if reading < self.SURE_M:
                self._start(time, height)
            return
        self._predict(time)
        gap, sigma = height - self.state[0], math.sqrt(self.cov[0, 0])
        row = np.array([1., 0, 0, 0, 0])
        if reading < self.SURE_M:
            # Odd low readings happen at any height. Close to the ground the laser answers every time, so only an
            # unbroken run of them means that pressure is what went wrong.
            odd = abs(gap) > max(.15, 4 * sigma)
            if odd and (self.odd_since is None or time - self.odd_last > self.ODD_GAP_S):
                self.odd_since = time
            self.odd_last = time
            if not odd:
                self.odd_since = None
            if not odd or time - self.odd_since >= self.ODD_S:
                if odd:
                    self.cov[0, 0] += gap ** 2
                    self.cov[2, 2] += gap ** 2
                self._correct(row, gap, self.LASER_M)
        else:
            self.odd_since = None
            if reading < self.LIKELY_M and abs(gap) < max(.1, 2 * sigma) or gap > 0:
                self._correct(row, gap, 2 * self.LASER_M)
        self._keep()

    def add_acceleration(self, time, body_m_s2, body_rotation):
        """What the accelerometer feels, forward, right and down. Standing still it is (0, 0, -9.81)."""
        up = -(body_rotation @ np.asarray(body_m_s2, float))[2] - 9.80665
        if not math.isfinite(up):
            return
        if self.state is not None:
            self._predict(time)
            self._keep()
        self.felt, self.felt_at = up, time

    def add_pressure(self, time, pressure_hpa, sensor=0):
        if not (math.isfinite(pressure_hpa) and pressure_hpa > 0):
            return
        height = pressure_altitude(pressure_hpa)
        self.heard = time
        if self.state is None:
            self.before.setdefault(sensor, History(keep_s=2.)).add(time, height)
            return
        if sensor and not self.paired:
            self.state[3], self.cov[3, 3], self.paired = height - self.state[0] - self.state[2], .2 ** 2, True
        self._predict(time)
        row = np.array([1., 0, 1, 1 if sensor else 0, 0])
        self._correct(row, height - row @ self.state, self.PRESSURE_M[sensor])
        self._keep()

    def at(self, time, body_rotation):
        """Camera height above flat ground and whether it is weak, or None."""
        if self.state is None or self.heard is None or time - self.heard > self.SILENCE_S:
            return None
        known = self.past.at(time, self.SILENCE_S)
        if known is None:
            known = self.past.values[-1] if time > self.past.times[-1] else None
            if known is None:
                return None
            known = known + np.array([known[1] * (time - self.past.times[-1]), 0., 0.])
        height, _, sigma = known
        if height > self.LIKELY_M:
            sigma = math.hypot(sigma, self.GUST_M)
        if height <= 0 or sigma > max(.1, self.USELESS * height):
            return None
        return float(height - (body_rotation @ self.camera_frd)[2]), bool(sigma > max(.06, self.WEAK * height))

    def _start(self, time, height):
        recent = {s: h.between(time - 1., time) for s, h in self.before.items()}
        if not recent.get(0):
            return
        base = float(np.mean(recent[0]))
        self.paired = bool(recent.get(1))
        gap = float(np.mean(recent[1])) - base if self.paired else 0.
        self.state = np.array([height, 0., base - height, gap, 0.])
        self.cov = np.diag([self.LASER_M, .5, .15, .1, .3]) ** 2
        self.time = time
        self._keep()

    def _predict(self, time):
        dt = time - self.time
        if dt <= 0:
            return
        move = np.eye(5)
        move[0, 1] = dt
        felt = self.felt is not None and time - self.felt_at < .2
        if felt:
            move[0, 4], move[1, 4] = -dt ** 2 / 2, -dt
        push = np.array([dt ** 2 / 2, dt, 0., 0., 0.])
        self.state = move @ self.state + (push * self.felt if felt else 0.)
        strength = self.FELT ** 2 / dt if felt else self.ACCELERATION ** 2
        self.cov = move @ self.cov @ move.T + np.outer(push, push) * strength
        self.cov[4, 4] += self.FELT_DRIFT ** 2 * dt
        self.cov[2, 2] += self.DRIFT ** 2 * dt
        self.cov[3, 3] += (self.DRIFT / 4) ** 2 * dt
        self.time = time

    def _correct(self, row, error, noise):
        gain = self.cov @ row / (row @ self.cov @ row + noise ** 2)
        keep = np.eye(5) - np.outer(gain, row)
        self.state = self.state + gain * error
        self.cov = keep @ self.cov @ keep.T + np.outer(gain, gain) * noise ** 2

    def _keep(self):
        value = np.array([self.state[0], self.state[1], math.sqrt(self.cov[0, 0])])
        if self.past.times and self.time <= self.past.times[-1]:
            self.past.values[-1] = value
        else:
            self.past.add(self.time, value)
