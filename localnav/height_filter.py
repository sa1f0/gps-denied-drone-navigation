"""Height from air pressure and a short-range laser together.

Measured on our own recordings (docs/results/pi_and_real_flight.md):
- Pressure jitters by 13 to 20 cm a reading. Outdoors it also wanders by 10 to 40 cm, parked or flying, at any height.
- The laser is right to 2 cm close to the ground. Higher up in daylight it reads too low, never too high.
So the laser says where the ground is, and pressure carries the height from there.
The accelerometer makes it smooth. Flow can't follow a height that jumps between pictures.

The camera helps most. Between two pictures the ground grows or shrinks, which gives the change in height to about
1% on our real flight, and better in simulation (ground_motion.py). So the laser's height near the ground is carried up and along by the camera,
and pressure only has to stop slow drift.
"""
from bisect import insort
from itertools import count
import math

import numpy as np

from .flow_inputs import History, pressure_altitude


class HeightFilter:
    """Same use as HeightTracker.

    The state is height, climb rate, pressure drift, the gap between the two pressure sensors, the accelerometer's
    error, the camera's height at its reference picture, and the pressure wander that comes and goes.

    A picture is a little old by the time it has been worked on. So readings wait until `at` asks for a time past
    theirs, and what the camera saw is used at the moment the picture was taken."""

    SURE_M, LIKELY_M = .45, .6       # Laser readings below SURE_M were right 85 times of 86, and up to LIKELY_M mostly.
    LASER_M, PRESSURE_M = .02, (.20, .15)
    ACCELERATION = 2.                # Without an accelerometer: how hard the drone may climb, in m/s2.
    FELT, FELT_DRIFT = .04, .01      # With one: climb rate error after one second, and drift of its zero.
    DRIFT = .1 / math.sqrt(30)
    GUST_M = .15                     # Pressure wander that comes and goes. The laser removes it only near the ground.
    ODD_S, ODD_GAP_S = .3, .25       # How long low readings must go on, without a gap, to overrule pressure.
    SILENCE_S = .5
    WAIT_S = .5                      # Readings are used after this long even if no picture comes.
    SEEN_S = 1.                      # How long after the last picture the camera still counts as helping.
    GUST_S = 15.                     # While the camera helps, that wander is followed. It comes back in about this time.
    PER_PICTURE = .0015, .01, .04    # Error of one picture as a share of the height: least, at first, most.
    LEARN = .05                      # How quickly that error follows what the pictures show.
    WEAK, USELESS = .25, .4          # Uncertainty as a share of the height.

    def __init__(self, range_frd=(0., 0., 0.), camera_frd=(0., 0., 0.), max_range_m=2.):
        self.range_frd, self.camera_frd = np.asarray(range_frd, float), np.asarray(camera_frd, float)
        self.max_range_m = max_range_m
        self.before = {}             # Pressure heights from before the first laser reading.
        self.state = self.cov = self.time = self.heard = None
        self.odd_since, self.odd_last = None, -math.inf
        self.felt = self.felt_at = None
        self.past = History(keep_s=2.)
        self.waiting, self.order, self.newest = [], count(), -math.inf
        self.below = 0.              # Height of the Pixhawk over the camera, for the time last asked for.
        self.reference = None        # Time of the reference picture, or None.
        self.seen_at = -math.inf
        self.per_picture = self.PER_PICTURE[1]

    def _wait(self, time, use, *values):
        insort(self.waiting, (time, next(self.order), use, values))
        self.newest = max(self.newest, time)
        self._use_until(self.newest - self.WAIT_S)

    def _use_until(self, time):
        while self.waiting and self.waiting[0][0] <= time:
            at, _, use, values = self.waiting.pop(0)
            use(at, *values)

    def add_range(self, time, slant_m, body_rotation):
        self._wait(time, self._use_range, slant_m, body_rotation)

    def add_acceleration(self, time, body_m_s2, body_rotation):
        """What the accelerometer feels, forward, right and down. Standing still it is (0, 0, -9.81)."""
        self._wait(time, self._use_acceleration, body_m_s2, body_rotation)

    def add_pressure(self, time, pressure_hpa, sensor=0):
        self._wait(time, self._use_pressure, pressure_hpa, sensor)

    def mark(self):
        """The picture taken at the time last asked for becomes the camera's reference."""
        if self.state is None:
            return
        copy = np.eye(7)
        copy[5] = copy[0]
        self.state, self.cov = copy @ self.state, copy @ self.cov @ copy.T
        self.state[5] -= self.below
        self.cov[5, 5] += (self.per_picture * self.state[0]) ** 2
        self.reference = self.time

    def mark_known(self, height, sigma):
        """Go back to an older reference picture, taken at this height."""
        if self.state is None:
            return
        self.state[5], self.cov[5], self.cov[:, 5] = height, 0., 0.
        self.cov[5, 5], self.reference = sigma ** 2, self.time

    def seen(self, time, ratio, sigma):
        """How high the camera is, over its height at the reference. Returns both camera heights, or None."""
        if self.reference is None or self.state is None or abs(time - self.time) > 1e-6:
            self.reference = None    # Something newer was used already, so this picture can't be.
            return None
        if min(self.state[0] - self.below, self.state[5]) <= 0:
            self.reference = None
            return None
        gap = ratio * self.state[5] - (self.state[0] - self.below)
        # With the expected ratio here, not the measured one. Otherwise noise in the pictures always pulls the height down.
        row = np.array([1., 0, 0, 0, 0, -(self.state[0] - self.below) / self.state[5], 0])
        known = row @ self.cov @ row
        # Vibration and the rolling shutter bend real pictures a little, by how much depends on the flight. Between
        # two pictures the accelerometer knows the height to millimetres, so what is left over is the pictures' error.
        least, _, most = self.PER_PICTURE
        left = max(0., gap ** 2 - known) / self.state[5] ** 2
        self.per_picture = float(np.clip(math.sqrt(self.per_picture ** 2 + self.LEARN * (min(left, most ** 2) - self.per_picture ** 2)), least, most))
        high, rate, reference = self.state[0] - self.below, self.state[1], self.state[5]
        before = self.state, self.cov
        self._correct(row, gap, math.hypot(sigma, self.per_picture) * self.state[5])
        if min(self.state[0] - self.below, self.state[5]) <= 0:     # Under the ground: this picture is nonsense.
            (self.state, self.cov), self.reference = before, None
            return None
        # Pictures say nothing about the size of it all, only about ratios. So what was unsure by 10% before must still
        # be unsure by 10% now that the heights have changed a little. Without this step the noise pulls them one way.
        new = self.state[0] - self.below
        follow = np.eye(7)
        follow[0, 0] = follow[1, 1] = new / high
        follow[1, 0] = (self.state[1] - rate * new / high) / high
        follow[5, 5] = self.state[5] / reference
        self.cov = follow @ self.cov @ follow.T
        self.seen_at = time
        self._keep()
        return float(self.state[5]), float(self.state[0] - self.below)

    def sigma(self):
        return math.sqrt(self.cov[0, 0]) if self.state is not None else math.inf

    def _use_range(self, time, slant_m, body_rotation):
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
        row = np.array([1., 0, 0, 0, 0, 0, 0])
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
            # These read a little low. That helps when there is only pressure, but the camera does better.
            near = reading < self.LIKELY_M and abs(gap) < max(.1, 2 * sigma) and not self._helped(time)
            if near or gap > 0:
                self._correct(row, gap, 2 * self.LASER_M)
        self._keep()

    def _use_acceleration(self, time, body_m_s2, body_rotation):
        up = -(body_rotation @ np.asarray(body_m_s2, float))[2] - 9.80665
        if not math.isfinite(up):
            return
        if self.state is not None:
            self._predict(time)
            self._keep()
        self.felt, self.felt_at = up, time

    def _use_pressure(self, time, pressure_hpa, sensor):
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
        row = np.array([1., 0, 1, 1 if sensor else 0, 0, 0, 1])
        self._correct(row, height - row @ self.state, self.PRESSURE_M[sensor])
        self._keep()

    def at(self, time, body_rotation):
        """Camera height above flat ground and whether it is weak, or None. Ask with the pictures' times, in order."""
        self._use_until(time)
        if self.state is not None and time > self.time:
            self._predict(time)
            self._keep()
        self.below = float((body_rotation @ self.camera_frd)[2])
        return self.look(time, body_rotation)

    def look(self, time, body_rotation):
        """The same without moving on, for showing it to people."""
        if self.state is None or self.heard is None or time - self.heard > self.SILENCE_S:
            return None
        known = self.past.at(time, self.SILENCE_S)
        if known is None:
            known = self.past.values[-1] if time > self.past.times[-1] else None
            if known is None:
                return None
            known = known + np.array([known[1] * (time - self.past.times[-1]), 0., 0.])
        height, _, sigma = known
        if height > self.LIKELY_M and not self._helped(time):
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
        self.state = np.array([height, 0., base - height, gap, 0., height, 0.])
        self.cov = np.diag([self.LASER_M, .5, .15, .1, .3, self.LASER_M, 0.]) ** 2
        self.time = time
        self._keep()

    def _helped(self, time):
        return self.reference is not None and time - self.seen_at < self.SEEN_S

    def _predict(self, time):
        dt = time - self.time
        if dt <= 0:
            return
        move = np.eye(7)
        move[0, 1] = dt
        move[6, 6] = math.exp(-dt / self.GUST_S)
        felt = self.felt is not None and time - self.felt_at < .2
        if felt:
            move[0, 4], move[1, 4] = -dt ** 2 / 2, -dt
        push = np.array([dt ** 2 / 2, dt, 0., 0., 0., 0., 0.])
        self.state = move @ self.state + (push * self.felt if felt else 0.)
        strength = self.FELT ** 2 / dt if felt else self.ACCELERATION ** 2
        self.cov = move @ self.cov @ move.T + np.outer(push, push) * strength
        self.cov[4, 4] += self.FELT_DRIFT ** 2 * dt
        self.cov[2, 2] += self.DRIFT ** 2 * dt
        if self._helped(time):
            self.cov[6, 6] += self.GUST_M ** 2 * (1 - move[6, 6] ** 2)
        self.cov[3, 3] += (self.DRIFT / 4) ** 2 * dt
        self.time = time

    def _correct(self, row, error, noise):
        gain = self.cov @ row / (row @ self.cov @ row + noise ** 2)
        keep = np.eye(7) - np.outer(gain, row)
        self.state = self.state + gain * error
        self.cov = keep @ self.cov @ keep.T + np.outer(gain, gain) * noise ** 2

    def _keep(self):
        value = np.array([self.state[0], self.state[1], math.sqrt(self.cov[0, 0])])
        if self.past.times and self.time <= self.past.times[-1]:
            self.past.values[-1] = value
        else:
            self.past.add(self.time, value)
