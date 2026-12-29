from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class MapGeometry:
    width_px: int
    height_px: int
    width_m: float
    height_m: float
    origin: str = "center"

    def __post_init__(self):
        if min(self.width_px, self.height_px, self.width_m, self.height_m) <= 0:
            raise ValueError("Map dimensions must be positive")
        if self.origin not in ("center", "north_west"):
            raise ValueError("origin must be center or north_west")

    def pixel_to_ne(self, u, v):
        # Pixel coordinates describe pixel centers; outer boundaries are -0.5 and W-0.5.
        east = (u + 0.5) * self.width_m / self.width_px
        north = -(v + 0.5) * self.height_m / self.height_px
        if self.origin == "center":
            east -= self.width_m / 2
            north += self.height_m / 2
        return float(north), float(east)


def similarity(source, target):
    """Least-squares proper 3D similarity. Requires noncollinear controls."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[0] < 3 or source.shape[1] != 3:
        raise ValueError("At least three paired 3D controls required")
    X, Y = source - source.mean(0), target - target.mean(0)
    if np.linalg.matrix_rank(X, tol=1e-8) < 2 or np.linalg.matrix_rank(Y, tol=1e-8) < 2:
        raise ValueError("Alignment controls must not be collinear")
    U, singular_values, Vt = np.linalg.svd(Y.T @ X / len(X))
    handedness = np.ones(3)
    handedness[-1] = np.linalg.det(U @ Vt)
    rotation = U @ np.diag(handedness) @ Vt
    scale = float(np.dot(singular_values, handedness) / np.mean(np.sum(X * X, axis=1)))
    translation = target.mean(0) - scale * rotation @ source.mean(0)
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("Invalid metric alignment")
    return scale, rotation, translation


def camera_gsd(agl_m, hfov_deg, width_px):
    if agl_m <= 0 or width_px <= 0 or not 0 < hfov_deg < 180:
        raise ValueError("GSD requires positive AGL/width and a valid horizontal FOV")
    return 2 * agl_m * math.tan(math.radians(hfov_deg) / 2) / width_px


def body_to_ned(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch),
                             math.sin(pitch), math.cos(yaw), math.sin(yaw))
    return np.array([[cp*cy, sr*sp*cy-cr*sy, cr*sp*cy+sr*sy],
                     [cp*sy, sr*sp*sy+cr*cy, cr*sp*sy-sr*cy],
                     [-sp, sr*cp, cr*cp]])


def ground_point_to_vehicle(north, east, agl_m, roll, pitch, yaw, lever_frd):
    rotation = body_to_ned(roll, pitch, yaw)
    ray = rotation[:, 2]  # fixed, nadir camera optical axis in body FRD
    if ray[2] < 0.85:
        raise ValueError("Camera exceeds supported planar tilt")
    lever = rotation @ np.asarray(lever_frd)
    offset = (agl_m - lever[2]) * ray[:2] / ray[2]
    return np.array([north, east]) - offset - lever[:2]
