"""Turn timed FC messages and images into motion estimates, for live runs and replay.

Only attitude, the downward rangefinder and raw pressure are read. GPS and the FC's
own position are ignored here on purpose.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .dataset import downward_range_m, finite
from .field_replay import NADIR_TO_BODY
from .flow_inputs import ClockMap, HeightTracker, History
from .flow_odometry import FlowOdometry
from .geometry import body_to_ned
from .height_filter import HeightFilter


# The Camera Module 3 zooms a little as it focuses: 1.4% from focus 2.99 to 0.67. Measured on our camera on
# 1 January 2027, seven times on a still scene, give or take 0.1%. A thin lens of 4.74 mm would give 1.1%.
ZOOM_PER_DIOPTRE = .00586


@dataclass(frozen=True)
class PipelineConfig:
    calibration: Path | None = None
    hfov_deg: float = 66.
    camera_yaw_deg: float = 0.
    stabilised: bool = False
    max_range_m: float = 2.
    constant_height_m: float | None = None
    attitude_delay_ms: float = 0.
    camera_frd: tuple = (0., 0., 0.)
    range_frd: tuple = (0., 0., 0.)
    use_pressure: bool = False            # Height from pressure and the rangefinder together, at any height.
    lens_position: float | None = None    # The camera's focus now. Corrects a calibration made at another focus.


    @property
    def reach_m(self):
        """How high the height can be known."""
        return math.inf if self.use_pressure else self.max_range_m


def recorded_mounting(session):
    """How the camera was mounted, as the app knew it when it recorded this. Empty for older recordings."""
    try:
        vision = json.loads((Path(session) / "session.json").read_text(encoding="utf-8-sig"))["settings"]["vision"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    return {k: vision[k] for k in ("camera_yaw_deg", "stabilised", "camera_frd", "range_frd") if (vision or {}).get(k) is not None}


@dataclass(frozen=True)
class Pose:
    angles: np.ndarray | None = None
    rotation: np.ndarray | None = None
    height: float | None = None
    degraded: bool = False


class Lens:
    """Undistorts full images and gives the estimator a 640-pixel copy."""

    def __init__(self, config, size):
        self.size, self.maps = size, None
        if config.calibration:
            data = json.loads(Path(config.calibration).read_text(encoding="utf-8-sig"))
            if tuple(data["image_size"]) != size:
                raise ValueError("The calibration must use the same image size as the recording.")
            self.full = np.asarray(data["camera_matrix"], float)
            distortion = np.asarray(data["distortion"], float)
            made_at = data.get("lens_position")
            if made_at is not None and config.lens_position is not None:
                self.full[[0, 1], [0, 1]] *= 1 - ZOOM_PER_DIOPTRE * (made_at - config.lens_position)
            if distortion.any():
                self.maps = cv2.initUndistortRectifyMap(self.full, distortion, None, self.full, size, cv2.CV_16SC2)
        else:
            focal = size[0] / (2 * math.tan(math.radians(config.hfov_deg) / 2))
            self.full = np.array([[focal, 0, (size[0] - 1) / 2], [0, focal, (size[1] - 1) / 2], [0, 0, 1.]])
        scale = min(1., 640 / size[0])
        self.small_size = round(size[0] * scale), round(size[1] * scale)
        sx, sy = self.small_size[0] / size[0], self.small_size[1] / size[1]
        self.small = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.]]) @ self.full

    def __call__(self, image):
        return cv2.remap(image, *self.maps, cv2.INTER_LINEAR) if self.maps else image


class FlowPipeline:
    def __init__(self, config=None):
        self.config = config or PipelineConfig()
        self.attitude, self.clock = History(angular=True), ClockMap()
        self.heights = (HeightFilter if self.config.use_pressure else HeightTracker)(self.config.range_frd, self.config.camera_frd, self.config.max_range_m)
        self.mount = body_to_ned(0, 0, math.radians(self.config.camera_yaw_deg)) @ NADIR_TO_BODY
        self.lens = self.flow = None

    def receive(self, name, fields, received_s):
        if name == "ATTITUDE" and all(finite(fields.get(k)) for k in ("roll", "pitch", "yaw", "time_boot_ms")):
            taken = self.clock.add(fields["time_boot_ms"] / 1000, received_s) - self.config.attitude_delay_ms / 1000
            self.attitude.add(taken, [fields[k] for k in ("roll", "pitch", "yaw")])
        elif name == "DISTANCE_SENSOR":
            slant = downward_range_m(fields)
            if slant is not None:
                if not self.config.use_pressure:
                    self.heights.add_range(received_s, slant)
                elif self.attitude.times:
                    self.heights.add_range(received_s, slant, body_to_ned(*self.attitude.values[-1]))
        elif name == "SCALED_PRESSURE" and finite(fields.get("press_abs")):
            self.heights.add_pressure(received_s, fields["press_abs"])
        elif name == "RAW_IMU" and self.config.use_pressure and self.attitude.times:
            if all(finite(fields.get(k)) for k in ("xacc", "yacc", "zacc")):
                self.heights.add_acceleration(received_s, [fields[k] * 9.80665e-3 for k in ("xacc", "yacc", "zacc")],
                                              body_to_ned(*self.attitude.values[-1]))
        elif name == "SCALED_PRESSURE2" and self.config.use_pressure and finite(fields.get("press_abs")):
            self.heights.add_pressure(received_s, fields["press_abs"], 1)

    def ready(self, time):
        """True once attitude from both sides of this capture time has arrived."""
        return bool(self.attitude.times) and self.attitude.times[-1] >= time

    def orientation(self, time):
        angles = self.attitude.at(time, .25)
        if angles is None:
            return Pose()
        body = body_to_ned(*angles)
        rotation = (body_to_ned(0, 0, angles[2]) if self.config.stabilised else body) @ self.mount
        if self.flow:
            rotation = body_to_ned(0, 0, self.flow.turn) @ rotation      # Heading as the camera has followed it.
        if self.config.constant_height_m:
            return Pose(angles, rotation, self.config.constant_height_m)
        measured = self.heights.at(time, body)
        return Pose(angles, rotation, *measured) if measured else Pose(angles, rotation)

    def rectify(self, gray):
        size = gray.shape[::-1]
        if self.lens is None:
            self.lens = Lens(self.config, size)
            self.flow = FlowOdometry(self.lens.small, heights=self.heights if self.config.use_pressure and not self.config.constant_height_m else None)
        if size != self.lens.size:
            raise ValueError("The image size changed during the recording.")
        return self.lens(gray)

    def update(self, time, rectified, pose, mask=None):
        small = rectified
        if self.lens.small_size != self.lens.size:
            small = cv2.resize(rectified, self.lens.small_size, interpolation=cv2.INTER_AREA)
        return self.flow.update(time, small, pose.rotation, pose.height, mask=mask, degraded=pose.degraded)
