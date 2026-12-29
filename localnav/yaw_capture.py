"""Capture an X500 yaw dataset on an existing flight-controller connection."""

import asyncio
from collections import deque
from datetime import datetime, timezone
import json
from types import SimpleNamespace
import time

from .dataset import (
    TelemetryStore, camera_arm_timestamp, clean, downward_range_m, finite, frame_record, gps_coordinates,
)
from .dataset_camera import PiCapture


FLOW_STREAMS = ((30, 20), (31, 20), (27, 25), (26, 10), (132, 5))
IMU_STREAMS = ("RAW_IMU", "SCALED_IMU")
IMU_FIELDS = ("xacc", "yacc", "zacc", "xgyro", "ygyro", "zgyro")
FRAME_RATE = 20


def fresh_fields(snapshot, name):
    row = snapshot.get(name, {})
    return row.get("fields", {}) if row.get("stale") is False else {}


def imu_present(snapshot):
    return any(all(finite(fields.get(key)) for key in IMU_FIELDS)
               for fields in (fresh_fields(snapshot, name) for name in IMU_STREAMS))


def write_batch(raw, manifest, folder, samples, frame, jpeg):
    raw.writelines(json.dumps(clean(sample), allow_nan=False) + "\n" for sample in samples)
    if frame is not None:
        (folder / frame["image"]).write_bytes(jpeg)
        manifest.write(json.dumps(clean(frame), allow_nan=False) + "\n")


class YawCapture:
    def __init__(self, folder, focus, camera_factory=PiCapture, *, streams=FLOW_STREAMS):
        self.folder = folder
        self.settings = SimpleNamespace(width=1280, height=720, fps=FRAME_RATE, lens_position=focus)
        self.camera_factory = camera_factory
        self.streams = streams
        self.store = TelemetryStore(max_age_ms=250)
        self.pending = deque(maxlen=2048)
        self.queue = asyncio.Queue(maxsize=2)
        self.camera = self.writer = None
        self.stopping = False
        self.last_frame = None
        self.counts = dict(frames_saved=0, frames_armed=0, armed_frames_with_data=0,
                           frames_reported_in_air=0, in_air_frames_with_data=0,
                           frames_with_yaw=0, frames_with_imu=0, frames_with_sensor_timestamp=0,
                           frames_with_raw_gps_fix=0, frames_with_downward_range=0,
                           telemetry_queue_dropped=0)

    def receive(self, name, fields, received_ns):
        if self.writer is None or self.writer.done() or self.stopping:
            return
        self.store.observe(name, fields, received_ns)
        self.counts["telemetry_queue_dropped"] += len(self.pending) == self.pending.maxlen
        self.pending.append(dict(message=name, fields=fields, received_monotonic_ns=received_ns,
                                 received_unix_ns=time.time_ns()))

    def write_json(self, filename, data):
        (self.folder / filename).write_text(json.dumps(clean(data), indent=2, allow_nan=False) + "\n",
                                            encoding="utf-8")

    async def start(self):
        (self.folder / "frames").mkdir()
        self.write_json("session.json", dict(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(),
            host_start_monotonic_ns=time.monotonic_ns(), host_start_unix_ns=time.time_ns(),
            mission="gps_backed_guided_square_yaw_capture", arguments=vars(self.settings),
            camera_armed_only=False, frame_association="Latest preceding FC telemetry by Pi host receipt time",
            clocks="Camera SensorTimestamp, Pi monotonic and FC boot timestamps retained in original clocks",
            requested_stream_hz={str(message): rate for message, rate in self.streams},
            gps_role="Raw receiver fixes saved for offline comparison with the visual estimate",
            time_alignment_verified=False, vio_ready=False))
        self.camera = self.camera_factory(self.settings, asyncio.get_running_loop(), self.queue)
        self.writer = asyncio.create_task(self.collect())
        self.camera.start()
        deadline = time.monotonic() + 12
        while self.last_frame is None:
            self.check_capture()
            if time.monotonic() >= deadline:
                raise RuntimeError("Yaw capture received no camera frames before arming.")
            await asyncio.sleep(.05)
        self.write_json("camera_configuration.json", self.camera.configuration)

    def check_capture(self):
        if self.writer.done():
            self.writer.result()
            raise RuntimeError("Yaw dataset writer stopped.")
        if self.camera.error:
            raise RuntimeError(self.camera.error)

    def require_ready(self):
        self.check_capture()
        now = time.monotonic_ns()
        if self.last_frame is None or now - self.last_frame["host_received_monotonic_ns"] > 500_000_000:
            raise RuntimeError("Yaw capture has no recent saved camera frame.")
        if type(self.last_frame["sensor_timestamp_ns"]) is not int:
            raise RuntimeError("The saved camera frame has no sensor timestamp.")
        snapshot = self.store.snapshot(now)
        if not finite(fresh_fields(snapshot, "ATTITUDE").get("yaw")):
            raise RuntimeError("Yaw capture has no recent Pixhawk heading sample.")
        if not imu_present(snapshot):
            raise RuntimeError("Yaw capture has no recent Pixhawk accelerometer and gyro sample.")
        if self.counts["telemetry_queue_dropped"]:
            raise RuntimeError("Yaw capture could not keep up with the telemetry stream.")

    async def collect(self):
        with (self.folder / "telemetry.jsonl").open("w", encoding="utf-8", buffering=1) as raw, \
             (self.folder / "frames.jsonl").open("w", encoding="utf-8", buffering=1) as manifest:
            while not self.stopping or not self.queue.empty() or self.pending:
                frame, jpeg = None, None
                try:
                    if self.stopping:
                        item = self.queue.get_nowait()
                    else:
                        item = await asyncio.wait_for(self.queue.get(), .10)
                except (asyncio.TimeoutError, asyncio.QueueEmpty):
                    pass
                else:
                    jpeg = item.pop("jpeg")
                    armed = self.store.armed_at(camera_arm_timestamp(item))
                    frame = frame_record(self.store, item, f'frames/{self.counts["frames_saved"]:06d}.jpg', armed)
                batch = list(self.pending)
                self.pending.clear()
                if batch or frame:
                    await asyncio.to_thread(write_batch, raw, manifest, self.folder, batch, frame, jpeg)
                if frame:
                    self.last_frame = frame
                    telemetry = frame["telemetry"]
                    armed = frame["armed_at_capture"] is True
                    state = telemetry.get("EXTENDED_SYS_STATE", {})
                    in_air = armed and state.get("age_ms", 600) < 600 and state["fields"].get("landed_state") == 2
                    yaw = finite(fresh_fields(telemetry, "ATTITUDE").get("yaw"))
                    imu = imu_present(telemetry)
                    timed = type(frame["sensor_timestamp_ns"]) is int
                    usable = yaw and imu and timed
                    self.counts["frames_saved"] += 1
                    self.counts["frames_armed"] += armed
                    self.counts["armed_frames_with_data"] += armed and usable
                    self.counts["frames_reported_in_air"] += in_air
                    self.counts["in_air_frames_with_data"] += in_air and usable
                    self.counts["frames_with_yaw"] += yaw
                    self.counts["frames_with_imu"] += imu
                    self.counts["frames_with_sensor_timestamp"] += timed
                    self.counts["frames_with_raw_gps_fix"] += gps_coordinates(
                        fresh_fields(telemetry, "GPS_RAW_INT")) is not None
                    self.counts["frames_with_downward_range"] += any(
                        downward_range_m(fresh_fields(telemetry, key)) is not None
                        for key in telemetry if key.startswith("DISTANCE_SENSOR:"))

    async def close(self):
        if self.camera is None:
            return None
        error = None
        camera_stopped = False
        try:
            camera_stopped = await asyncio.to_thread(self.camera.close)
        except Exception as exc:
            error = repr(exc)
        finally:
            self.stopping = True
            try:
                await self.writer
            except Exception as exc:
                error = error or repr(exc)
        error = error or self.camera.error
        if not camera_stopped and error is None:
            error = "Camera shutdown did not complete."
        summary = dict(**self.counts, frame_data="Camera timestamp and fresh attitude yaw and IMU by Pi receipt time",
                       camera_queue_dropped=self.camera.dropped, observed=self.store.rates(),
                       reboot_events=self.store.reboots, error=error, completed=error is None,
                       time_alignment_verified=False, vio_ready=False)
        self.write_json("summary.json", summary)
        return summary
