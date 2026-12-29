"""Extended Kalman filter joining optical flow with late, occasional map matches.

Flow is smooth and quick but drifts, mostly from a small height error (wrong scale) and a small
heading error. A map match doesn't drift, but arrives a second late, and may be wrong. The state is

    north, east, heading error, scale error

Each flow movement moves the position. Each map match corrects all four, at the moment its photo
was taken, and the movements since then are replayed. The FC's position is never used here.

Position is in the frame flow started in, so nothing jumps when the map is first found.
`map_position` gives the same place in map coordinates.
"""
from collections import deque
from dataclasses import dataclass, replace
import math

import numpy as np


@dataclass(frozen=True)
class FusionConfig:
    heading_sigma: float = math.radians(3)
    scale_sigma: float = .05
    keyframe_noise_m: float = .01      # Each time flow moves to a new reference image.
    distance_noise: float = .01        # Error per metre that isn't heading or scale.
    wander_m: float = .01              # Per square root of a second.
    blind_m_s: float = .5              # While flow gives no measurement.
    gate: float = 13.8                 # A right match is refused once in a thousand.
    agree_to_lock: int = 2
    agree_to_relock: int = 3
    keep_s: float = 5.                 # Oldest match that can still be used.
    slew_m_s: float = .3               # Fastest the sent position moves towards a correction.


@dataclass
class Step:
    time: float
    moved: np.ndarray                  # Flow movement since the step before.
    noise: float                       # Added position variance.
    wander: float
    state: np.ndarray
    covariance: np.ndarray


class FlowMapFilter:
    def __init__(self, config=None):
        self.config = config or FusionConfig()
        c = self.config
        self.state = np.zeros(4)
        self.covariance = np.diag([1e-6, 1e-6, c.heading_sigma ** 2, c.scale_sigma ** 2])
        self.steps = deque()
        self.previous = None
        self.flow_position = np.zeros(2)
        self.origin = None             # Map coordinates of this filter's zero.
        self.waiting = []              # Matches that agree with each other but not yet with us.
        self.sent = np.zeros(2)
        self.counts = dict(used=0, refused=0, locks=0)

    @property
    def locked(self):
        return self.origin is not None

    @property
    def map_position(self):
        return self.state[:2] + self.origin if self.locked else None

    @property
    def guess(self):
        """Where to look on the map: our position, or what the last unconfirmed match suggests."""
        if self.locked:
            return self.map_position
        return self.state[:2] + self.waiting[-1] if self.waiting else None

    @property
    def sigma_m(self):
        return math.sqrt(max(0., np.linalg.eigvalsh(self.covariance[:2, :2])[-1]))

    @staticmethod
    def turn(state):
        c, s = math.cos(state[2]), math.sin(state[2])
        return (1 + state[3]) * np.array([[c, -s], [s, c]])

    def _move(self, state, covariance, moved, noise, wander):
        state = state.copy()
        turned = self.turn(state) @ moved
        state[:2] += turned
        # How the new position depends on the heading and scale errors.
        slope = np.eye(4)
        slope[:2, 2] = -turned[1], turned[0]
        slope[:2, 3] = turned / (1 + state[3])
        covariance = slope @ covariance @ slope.T
        covariance[[0, 1], [0, 1]] += noise + wander
        return state, covariance

    def flow(self, estimate):
        """Add one flow estimate and return it with this filter's position, velocity and error."""
        c, before = self.config, self.previous
        elapsed = estimate.time - before.time if before else 0.
        if before and elapsed <= 0:
            return replace(estimate, position=self.sent.copy())
        moved, noise = np.zeros(2), 0.
        if estimate.quality < 0:
            noise = (c.blind_m_s * elapsed) ** 2
        else:
            moved = estimate.position - self.flow_position
            self.flow_position = estimate.position.copy()
            if before and estimate.reset_count != before.reset_count:
                noise = max(0., estimate.sigma_m ** 2 - before.sigma_m ** 2)
            elif before and estimate.keyframe > before.keyframe:
                # Within one keyframe flow doesn't build up error, however long the hover.
                noise = c.keyframe_noise_m ** 2 + (c.distance_noise * np.linalg.norm(moved)) ** 2
        wander = c.wander_m ** 2 * elapsed
        self.state, self.covariance = self._move(self.state, self.covariance, moved, noise, wander)
        self.steps.append(Step(estimate.time, moved, noise, wander, self.state, self.covariance))
        while self.steps[0].time < estimate.time - c.keep_s:
            self.steps.popleft()
        self.previous = estimate
        turn = self.turn(self.state)
        self.sent = self.sent + turn @ moved
        gap = self.state[:2] - self.sent
        distance = np.linalg.norm(gap)
        if distance > 1e-9:
            self.sent = self.sent + gap * min(1., c.slew_m_s * elapsed / distance)
        # The part of the correction still being fed in counts as error.
        return replace(estimate, position=self.sent.copy(), velocity=turn @ estimate.velocity,
                       sigma_m=math.hypot(self.sigma_m, np.linalg.norm(self.state[:2] - self.sent)))

    def match(self, time, north, east, sigma_m):
        """Use a map match for the photo taken at `time`. Returns what was done with it."""
        index = min(range(len(self.steps)), key=lambda i: abs(self.steps[i].time - time), default=None)
        if index is None or abs(self.steps[index].time - time) > .1:
            return "too_old"
        step, measured = self.steps[index], np.array([north, east], float)
        if self.locked:
            covariance = step.covariance
            total = covariance[:2, :2] + sigma_m ** 2 * np.eye(2)
            miss = measured - self.origin - step.state[:2]
            if miss @ np.linalg.solve(total, miss) < self.config.gate:
                self.waiting = []
                gain = np.linalg.solve(total, covariance[:2]).T
                keep = np.eye(4) - gain @ np.eye(2, 4)
                self._replay(index, step.state + gain @ miss,
                             keep @ covariance @ keep.T + sigma_m ** 2 * gain @ gain.T)
                self.counts["used"] += 1
                return "used"
        # One surprising match may be wrong. Several that agree about where we are, are believed.
        offset = measured - step.state[:2]
        if self.waiting and np.linalg.norm(offset - np.mean(self.waiting, axis=0)) > 4 * sigma_m:
            self.waiting = []
        self.waiting.append(offset)
        needed = self.config.agree_to_relock if self.locked else self.config.agree_to_lock
        if len(self.waiting) < needed:
            self.counts["refused"] += 1
            return "refused" if self.locked else "waiting"
        offset, self.waiting = np.mean(self.waiting, axis=0), []
        state, covariance = step.state.copy(), step.covariance.copy()
        if self.locked:
            state[:2] += offset - self.origin
        else:
            self.origin = offset
        covariance[:2], covariance[:, :2] = 0., 0.
        covariance[[0, 1], [0, 1]] = sigma_m ** 2
        self._replay(index, state, covariance)
        self.counts["locks"] += 1
        return "locked"

    def _replay(self, index, state, covariance):
        self.steps[index].state, self.steps[index].covariance = state, covariance
        for i in range(index + 1, len(self.steps)):
            step = self.steps[i]
            state, covariance = self._move(state, covariance, step.moved, step.noise, step.wander)
            step.state, step.covariance = state, covariance
        self.state, self.covariance = state, covariance
