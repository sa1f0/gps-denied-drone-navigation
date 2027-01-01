"""How the camera moved between two pictures of flat ground: sideways, in height and in heading.

The ground grows when the camera sinks and turns when it turns. With a few hundred followed points both show far
more exactly than a pressure sensor or a compass can, but only from one picture to the other, never absolutely.

Small tilt errors are solved for as well. Without that, a camera that leans 1 degree more than we think would
seem to climb as it flies along.
"""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class GroundMotion:
    moved: np.ndarray        # North, east and down, as a share of the first height.
    ratio: float             # Second height over first height.
    turn: float              # Radians to add to the second view's heading.
    ratio_sigma: float
    turn_sigma: float


LEAN = math.radians(1.)      # Steady tilt error, and a mount that isn't quite straight.
WOBBLE = math.radians(.2)    # Tilt error that differs between the two pictures.
PIXEL = 1.5                  # Errors of nearby points go together, so this is more than one point's own error.
RATIO_FLOOR, TURN_FLOOR = .001, math.radians(.03)


def ground_motion(first, second, intrinsics, first_rotation, second_rotation, moved=(0., 0., 0.)):
    """Least squares over seven small numbers. None if the points don't settle it."""
    inverse = np.linalg.inv(intrinsics)
    lift = lambda points, rotation: np.column_stack((points.reshape(-1, 2), np.ones(len(points)))) @ inverse.T @ rotation.T
    a, b = lift(np.asarray(first, float), first_rotation), lift(np.asarray(second, float), second_rotation)
    if len(a) < 8 or (a[:, 2] < .25).any() or (b[:, 2] < .25).any():
        return None
    seen = b[:, :2] / b[:, 2:]
    focal, count = float(intrinsics[0][0]), len(a)
    # Lean (2), movement (3), wobble (2) and turn.
    state = np.array([0., 0., *moved, 0., 0., 0.])
    prior = np.diag([1 / LEAN, 1 / LEAN, 0., 0., 0., 1 / WOBBLE, 1 / WOBBLE, 0.])
    weight = np.ones(count)
    for _ in range(6):
        depth = a[:, 2] + a[:, 0] * state[0] + a[:, 1] * state[1]
        ground = a / depth[:, None]
        q = ground - state[2:5]
        ex, ey, angle = state[5:]
        c, s = math.cos(angle), math.sin(angle)
        x, y, z = (q @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])).T      # Turned exactly, because this can be large.
        turned = np.column_stack((x + ey * z, y - ex * z, z + ex * y - ey * x))
        slope = np.zeros((count, 3, 8))
        lean = np.array([[1, 0, ey], [0, 1, -ex], [-ey, ex, 1]])
        rotate = lean @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        slope[:, :, 0] = -(ground * (a[:, :1] / depth[:, None])) @ rotate.T
        slope[:, :, 1] = -(ground * (a[:, 1:2] / depth[:, None])) @ rotate.T
        slope[:, :, 2:5] = -rotate
        zero = np.zeros(count)
        slope[:, :, 5] = np.column_stack((zero, -z, y))
        slope[:, :, 6] = np.column_stack((z, zero, -x))
        slope[:, :, 7] = np.column_stack((-y, x, zero)) @ lean.T
        guess = turned[:, :2] / turned[:, 2:]
        flat = (slope[:, :2] - guess[:, :, None] * slope[:, 2:3]) / turned[:, 2, None, None]
        error = (seen - guess) * focal / PIXEL
        size = np.linalg.norm(error, axis=1)
        weight = 1 / np.maximum(1., size)
        rows = (flat * (focal / PIXEL) * np.sqrt(weight)[:, None, None]).reshape(-1, 8)
        normal = rows.T @ rows + prior.T @ prior
        try:
            step = np.linalg.solve(normal, rows.T @ (error * np.sqrt(weight)[:, None]).ravel() - prior.T @ prior @ state)
        except np.linalg.LinAlgError:
            return None
        state = state + step
        if abs(step).max() < 1e-7:
            break
    if not np.isfinite(state).all():
        return None
    cov = np.linalg.inv(normal)
    ratio = 1 - state[4] - state[0] * state[2] - state[1] * state[3]
    if not .1 < ratio < 10:
        return None
    by = np.array([-state[2], -state[3], -state[0], -state[1], -1., 0., 0., 0.])
    return GroundMotion(state[2:5], float(ratio), float(-state[7]),
                        math.hypot(math.sqrt(by @ cov @ by), RATIO_FLOOR * ratio), math.hypot(math.sqrt(cov[7, 7]), TURN_FLOOR))
