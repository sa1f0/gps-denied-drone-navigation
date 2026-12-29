"""Offline optical flow and verified map correction for a flat test field."""

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .dataset import camera_arm_timestamp, downward_range_m, finite, gps_accuracy_m, gps_coordinates
from .field_registration import FieldMap
from .geometry import body_to_ned


# Camera X is right, Y is down in the image, and Z points at the ground.
NADIR_TO_BODY = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


@dataclass(frozen=True)
class ReplayOptions:
    start_s: float = 0.
    end_s: float | None = None
    max_fps: float = 15.
    include_disarmed: bool = False
    hfov_deg: float = 66.
    camera_yaw_deg: float = 0.
    attitude_offset_ms: float = 0.
    height_source: str = "range"
    agl_m: float | None = None
    ground_camera_height_m: float = .20
    range_id: int | None = None
    start_ne_m: tuple[float, float] | None = None
    fix_interval_s: float = 1.
    max_anchor_age_s: float = 5.
    map_search: str = "whole"
    tile_widths_m: tuple[float, ...] = (8., 16., 24.)
    top_k: int = 5
    robust_fit: str = "magsac"
    reuse_match_indexes: bool = True

    def __post_init__(self):
        limits = ((self.start_s, 0., math.inf), (self.max_fps, 1., 30.),
                  (self.hfov_deg, 10., 150.), (self.camera_yaw_deg, -180., 180.),
                  (self.attitude_offset_ms, -500., 500.), (self.ground_camera_height_m, 0., 2.),
                  (self.fix_interval_s, .25, 5.), (self.max_anchor_age_s, self.fix_interval_s, 60.))
        if any(not finite(value) or not low <= value <= high for value, low, high in limits):
            raise ValueError("Check replay interval, rate, camera settings and correction timing.")
        if self.end_s is not None and (not finite(self.end_s) or self.end_s <= self.start_s):
            raise ValueError("The end time must follow the start time.")
        if self.start_ne_m is not None and (len(self.start_ne_m) != 2 or not all(map(finite, self.start_ne_m))):
            raise ValueError("Use two measured north and east coordinates for the start.")
        if self.height_source not in ("range", "pressure", "constant"):
            raise ValueError("Height source must be range, pressure, or constant.")
        if self.height_source == "constant" and (not finite(self.agl_m) or self.agl_m < .25):
            raise ValueError("Enter a measured camera height of at least 0.25 m for constant height.")
        if self.map_search not in ("whole", "tiles", "cnn") or self.robust_fit not in ("magsac", "ransac"):
            raise ValueError("Select whole, tiles or CNN search and MAGSAC or RANSAC fitting.")
        if not self.tile_widths_m or any(not finite(width) or width <= 0 for width in self.tile_widths_m):
            raise ValueError("Use positive map window widths in metres.")
        if type(self.top_k) is not int or self.top_k < 1:
            raise ValueError("The CNN shortlist must contain at least one candidate.")


class Samples:
    def __init__(self, pairs):
        pairs = sorted(dict(pairs).items())
        self.times = [time for time, _ in pairs]
        self.values = [np.asarray(value, dtype=float) for _, value in pairs]

    def interpolate(self, seconds, max_distance, angular=False):
        index = bisect_left(self.times, seconds)
        if index < len(self.times) and self.times[index] == seconds:
            return self.values[index]
        if index == 0 or index == len(self.times):
            return None
        earlier, later = self.times[index - 1], self.times[index]
        if max(seconds - earlier, later - seconds) > max_distance:
            return None
        change = self.values[index] - self.values[index - 1]
        if angular:
            change = (change + np.pi) % (2 * np.pi) - np.pi
        return self.values[index - 1] + (seconds - earlier) / (later - earlier) * change


def read_rows(path, skipped=None):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except ValueError:
                row = None
            if isinstance(row, dict):
                yield row
            elif skipped is not None:
                skipped["invalid_json_lines"] += 1


def load_sensors(session, zero, options):
    attitudes, pressures, baseline = [], [], []
    ranges = defaultdict(list)
    attitude_boot = None
    first_arm_s = math.inf
    for row in read_rows(session / "telemetry.jsonl"):
        received = row.get("received_monotonic_ns")
        fields = row.get("fields")
        if type(received) is not int or not isinstance(fields, dict):
            continue
        seconds = (received - zero) / 1e9
        message = row.get("message")
        if message == "ATTITUDE":
            boot = fields.get("time_boot_ms")
            if finite(boot) and attitude_boot is not None and boot < attitude_boot - 1000:
                raise ValueError("Pixhawk reboot detected. Replay each uninterrupted recording separately.")
            if finite(boot):
                attitude_boot = boot
            angles = tuple(fields.get(axis) for axis in ("roll", "pitch", "yaw"))
            if all(map(finite, angles)):
                attitudes.append((seconds, angles))
        elif message == "DISTANCE_SENSOR":
            slant = downward_range_m(fields)
            sensor_id = fields.get("id", 0)
            if slant is not None and type(sensor_id) is int:
                ranges[sensor_id].append((seconds, slant))
        elif message == "HEARTBEAT" and fields.get("autopilot") == 3 and fields.get("type") == 2:
            if int(fields.get("base_mode") or 0) & 128:
                first_arm_s = min(seconds, first_arm_s)
        elif message == "SCALED_PRESSURE" and finite(fields.get("press_abs")) and fields["press_abs"] > 0:
            pressures.append((seconds, fields["press_abs"]))
            if seconds < min(5., first_arm_s):
                baseline.append(fields["press_abs"])
    if options.height_source == "range" and options.range_id is None and len(ranges) > 1:
        raise ValueError(f"Select a downward range sensor ID from {sorted(ranges)}.")
    samples = ranges.get(options.range_id, []) if options.range_id is not None else next(iter(ranges.values()), [])
    diagnostic = session / "diagnostics.json"
    reference_hpa = None
    if options.height_source == "pressure":
        if diagnostic.is_file():
            diagnostics = json.loads(diagnostic.read_text(encoding="utf-8-sig"))
            reference_hpa = diagnostics.get("pressure_reference_hpa", {}).get("SCALED_PRESSURE")
        if not finite(reference_hpa) and len(baseline) >= 5:
            reference_hpa = float(np.median(baseline))
        if not finite(reference_hpa) or reference_hpa <= 0:
            raise ValueError("Pressure height needs a stationary pressure baseline before the aircraft was armed.")
    return Samples(attitudes), Samples(samples), Samples(pressures), reference_hpa


class ReplayCamera:
    def __init__(self, calibration, hfov):
        self.calibration = json.loads(Path(calibration).read_text(encoding="utf-8-sig")) if calibration else None
        self.hfov = hfov
        self.size = self.intrinsics = self.remap = None

    def load(self, path):
        if not path.is_file():
            return None
        frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return None
        height, width = frame.shape[:2]
        if self.size is None:
            self.size = [width, height]
            scale = min(1., 640 / width)
            self.processing_size = (round(width * scale), round(height * scale))
            width_out, height_out = self.processing_size
            focal_px = width_out / (2 * math.tan(math.radians(self.hfov / 2)))
            self.intrinsics = np.array([[focal_px, 0, (width_out - 1) / 2],
                                        [0, focal_px, (height_out - 1) / 2], [0, 0, 1.]])
            if self.calibration:
                if self.calibration.get("image_size") != self.size:
                    raise ValueError("Camera calibration image size must match the saved frames.")
                original = np.asarray(self.calibration["camera_matrix"], dtype=float)
                distortion = np.asarray(self.calibration["distortion"], dtype=float)
                if (original.shape != (3, 3) or original[0, 0] <= 0 or original[1, 1] <= 0
                        or not np.isfinite(original).all() or not np.isfinite(distortion).all()):
                    raise ValueError("Invalid camera intrinsics or distortion.")
                sx, sy = width_out / width, height_out / height
                resize = np.array([[sx, 0., (sx - 1) / 2], [0., sy, (sy - 1) / 2], [0., 0., 1.]])
                self.intrinsics = resize @ original
                self.remap = cv2.initUndistortRectifyMap(original, distortion, None, self.intrinsics,
                                                         self.processing_size, cv2.CV_16SC2)
        if [width, height] != self.size:
            raise ValueError("Frame dimensions changed within the selected recording.")
        if self.remap is not None:
            return cv2.remap(frame, *self.remap, cv2.INTER_LINEAR)
        return cv2.resize(frame, self.processing_size, interpolation=cv2.INTER_AREA)


def ground_offsets(points, intrinsics, camera_rotation, height):
    rays = cv2.undistortPoints(points.reshape(-1, 1, 2), intrinsics, None).reshape(-1, 2)
    rays = np.column_stack((rays, np.ones(len(rays)))) @ camera_rotation.T
    usable = rays[:, 2] > .25
    offsets = np.full_like(rays[:, :2], np.nan)
    offsets[usable] = rays[usable, :2] * (height / rays[usable, 2, None])
    return offsets


def compensated_motion(pair, intrinsics, old_rotation, rotation, old_height, height):
    before = ground_offsets(pair["source"], intrinsics, old_rotation, old_height)
    after = ground_offsets(pair["destination"], intrinsics, rotation, height)
    displacements = before - after
    displacements = displacements[np.isfinite(displacements).all(axis=1)]
    if len(displacements) < 20:
        return None
    median = np.median(displacements, axis=0)
    tolerance = max(.05, 4 * max(height, old_height) / min(intrinsics[0, 0], intrinsics[1, 1]))
    keep = np.linalg.norm(displacements - median, axis=1) <= tolerance
    if keep.sum() < 20 or keep.mean() < .65:
        return None
    return np.median(displacements[keep], axis=0)


class RelativePath:
    def __init__(self, start):
        self.position = np.array(start if start is not None else (0., 0.), dtype=float)
        self.segment = 0
        self.active = False

    def advance(self, step, ready):
        if step is None and (self.segment or not ready):
            self.active = False
            return None
        if not self.active:
            self.segment += 1
            self.active = True
        if step is not None:
            self.position += step
        return self.position.copy()


class MapCorrection:
    """An offline translation correction confirmed by agreement along the motion track."""

    def __init__(self, options):
        self.options = options
        self.segment = None
        self.clear_anchor()

    def clear_anchor(self):
        self.offset = self.pending = self.confirmed_at = self.source = None

    def update(self, time, path_position, segment, measured_pose, map_attempted):
        if path_position is None:
            self.clear_anchor()
            return None, "tracking_gap", None
        if segment != self.segment:
            self.segment = segment
            self.clear_anchor()
            if segment == 1 and self.options.start_ne_m is not None:
                self.offset, self.confirmed_at = np.zeros(2), time
                self.source = "measured_start"
        if self.offset is not None and time - self.confirmed_at > self.options.max_anchor_age_s:
            self.clear_anchor()
        if self.pending is not None and time - self.pending[0] > 2.5 * self.options.fix_interval_s:
            self.pending = None
        status, innovation = ("geometry_rejected" if map_attempted else "no_attempt"), None
        if measured_pose is not None:
            new_offset = measured_pose - path_position
            innovation = float(np.linalg.norm(new_offset - self.offset)) if self.offset is not None else None
            if innovation is not None and innovation > 2.:
                self.pending = None
                status = "innovation_rejected"
            elif self.pending is not None and np.linalg.norm(new_offset - self.pending[1]) <= 1.:
                agreed_offset = (self.pending[1] + new_offset) / 2
                self.offset = agreed_offset if self.offset is None else (self.offset + agreed_offset) / 2
                self.confirmed_at, self.pending = time, None
                self.source = "visual_map"
                status = "confirmed_correction"
            else:
                self.pending = (time, new_offset)
                status = "waiting_for_confirmation"
        position = path_position + self.offset if self.offset is not None else None
        return position, status, innovation


def frame_height(options, time, attitude, ranges, pressures, reference):
    if options.height_source == "constant":
        return options.agl_m
    if options.height_source == "pressure":
        pressure = pressures.interpolate(time, .4)
        return float(options.ground_camera_height_m + 44330 * (1 - (pressure / reference) ** .190295)
                     ) if pressure is not None else None
    slant = ranges.interpolate(time, .35)
    if slant is not None and attitude is not None:
        return float(slant * math.cos(attitude[0]) * math.cos(attitude[1]))
    return None


def armed_frame(frame):
    if "armed_at_capture" in frame:
        return frame["armed_at_capture"] is True
    sample = frame.get("telemetry", {}).get("HEARTBEAT", {})
    return not sample.get("stale", True) and bool(int(sample["fields"].get("base_mode") or 0) & 128)


def estimate_session(session, options, estimate_flow, map_path=None, calibration=None, *, encoders=None):
    session = Path(session).resolve()
    metadata = json.loads((session / "session.json").read_text(encoding="utf-8-sig"))
    zero = metadata.get("host_start_monotonic_ns")
    if type(zero) is not int:
        raise ValueError("The recording has no Pi monotonic start timestamp.")
    attitudes, ranges, pressures, reference = load_sensors(session, zero, options)
    if map_path is None and options.map_search != "whole":
        raise ValueError("Select a measured map for tiled or CNN search.")
    field = (FieldMap(map_path, search=options.map_search, widths_m=options.tile_widths_m,
                      top_k=options.top_k, encoders=encoders, estimator=options.robust_fit,
                      reuse_match_indexes=options.reuse_match_indexes)
             if map_path is not None else None)
    camera = ReplayCamera(calibration, options.hfov_deg)
    mount = body_to_ned(0, 0, math.radians(options.camera_yaw_deg)) @ NADIR_TO_BODY
    raw_path = RelativePath(options.start_ne_m)
    projected_path = RelativePath(options.start_ne_m)
    corrector = MapCorrection(options)
    stats, rows = Counter(), []
    previous, last_bucket, next_fix = None, -1, options.start_s

    for frame in read_rows(session / "frames.jsonl", stats):
        received = frame.get("host_received_monotonic_ns")
        if type(received) is not int:
            stats["missing_frame_timestamps"] += 1
            previous = None
            continue
        if not options.include_disarmed and not armed_frame(frame):
            previous = None
            continue
        stamp = camera_arm_timestamp(frame | {"sensor_timestamp_ns": frame.get("sensor_timestamp_ns")})
        seconds = (stamp - zero) / 1e9
        if seconds < options.start_s or options.end_s is not None and seconds >= options.end_s:
            continue
        bucket = math.floor((seconds - options.start_s) * options.max_fps + 1e-8)
        if bucket <= last_bucket:
            continue
        last_bucket = bucket
        started = perf_counter()
        row = {"seconds": seconds, "sequence": frame.get("sequence"),
               "timestamp_basis": "camera_sensor" if stamp != received else "camera_receipt"}
        sample_time = seconds + options.attitude_offset_ms / 1000
        angles = attitudes.interpolate(sample_time, .16, angular=True)
        rotation = body_to_ned(*angles) @ mount if angles is not None else None
        height = frame_height(options, seconds, angles, ranges, pressures, reference)
        row.update(roll_deg=math.degrees(angles[0]) if angles is not None else None,
                   pitch_deg=math.degrees(angles[1]) if angles is not None else None,
                   yaw_deg=math.degrees(angles[2]) if angles is not None else None,
                   agl_m=height)
        image_path = (session / frame.get("image", "")).resolve()
        image = camera.load(image_path) if session in image_path.parents else None
        ready = image is not None and rotation is not None and rotation[2, 2] > .75 and height is not None and height >= .25
        raw_step, projected_step = None, None
        row["flow_status"] = "waiting_for_previous_frame"
        if image is None:
            row["flow_status"] = "missing_image"
        elif previous is not None and seconds - previous["seconds"] <= max(.25, 2.5 / options.max_fps):
            pair = estimate_flow(previous["image"], image)
            row.update(flow_inliers=pair["inliers"], flow_coverage=pair["coverage"])
            row["flow_status"] = "flow_rejected"
            if pair["accepted"]:
                shift = pair["scene_shift_px"]
                row.update(flow_dx_px=float(shift[0]), flow_dy_px=float(shift[1]))
                row["flow_status"] = "missing_or_invalid_attitude_or_height"
                if ready and previous["ready"]:
                    k = camera.intrinsics
                    yaw_only = body_to_ned(0, 0, previous["yaw"]) @ mount
                    raw_step = -yaw_only[:2, :2] @ (shift / np.array([k[0, 0], k[1, 1]])) * previous["height"]
                    projected_step = compensated_motion(pair, k, previous["rotation"], rotation,
                                                        previous["height"], height)
                    row["flow_status"] = "tracked" if projected_step is not None else "inconsistent_metric_motion"
        elif previous is not None:
            row["flow_status"] = "frame_time_gap"

        raw_position = raw_path.advance(raw_step, ready)
        flow_position = projected_path.advance(projected_step, ready)
        row.update(raw=raw_position, flow=flow_position, raw_segment=raw_path.segment, flow_segment=projected_path.segment)
        observation = {"reason": "not_attempted"}
        if field is not None and image is not None and seconds >= next_fix:
            next_fix = seconds + options.fix_interval_s
            tick = perf_counter()
            observation = field.match(image, camera.intrinsics, rotation, height if height is not None and height >= .25 else None)
            row["map_ms"] = (perf_counter() - tick) * 1000
        position, correction, residual = (corrector.update(seconds, flow_position, projected_path.segment,
                                          observation.get("position"), observation["reason"] != "not_attempted")
                                          if field is not None else (None, "map_unavailable", None))
        row.update(map=observation.get("position"), map_status=observation["reason"],
                   map_inliers=observation.get("inliers"), map_coverage=observation.get("coverage"),
                   map_reprojection_px=observation.get("reprojection_px"), map_agl_m=observation.get("map_agl_m"),
                   map_window=observation.get("window"), map_windows_checked=observation.get("candidates"),
                   map_candidate_ids=json.dumps(observation["candidate_ids"]) if "candidate_ids" in observation else None,
                   map_candidate_scores=json.dumps(observation["candidate_scores"]) if "candidate_scores" in observation else None,
                   map_candidate_statuses=json.dumps(observation["candidate_statuses"]) if "candidate_statuses" in observation else None,
                   retrieval_ms=observation.get("retrieval_ms"),
                   fused=position, correction_status=correction, correction_innovation_m=residual,
                   anchor_source=corrector.source,
                   anchor_age_s=(seconds - corrector.confirmed_at) if corrector.confirmed_at is not None else None,
                   processing_ms=(perf_counter() - started) * 1000)
        rows.append(row)
        previous = (dict(seconds=seconds, image=image, ready=ready, rotation=rotation,
                         yaw=angles[2] if angles is not None else None, height=height) if image is not None else None)
    if not rows:
        raise ValueError("No frames in this interval. Enable disarmed frames for a bench recording.")
    return rows, field, zero, dict(stats)


def raw_gps_samples(session, zero):
    """Read GPS only after estimation so replay cannot initialize or steer from it."""
    last_stamp = None
    for row in read_rows(Path(session) / "telemetry.jsonl"):
        received, fields = row.get("received_monotonic_ns"), row.get("fields")
        if row.get("message") != "GPS_RAW_INT" or type(received) is not int or not isinstance(fields, dict):
            continue
        location = gps_coordinates(fields)
        stamp = fields.get("time_usec")
        if location is None or (finite(stamp) and stamp > 0 and stamp == last_stamp):
            continue
        last_stamp = stamp
        yield (received - zero) / 1e9, location, gps_accuracy_m(fields), fields.get("fix_type")
