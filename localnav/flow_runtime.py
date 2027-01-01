"""Run mapless flow live: images and FC messages in, motion out.

It records everything needed to replay the run. It sends to the FC only with --send,
and never arms, changes mode or changes parameters.
"""
import argparse
import asyncio
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import queue
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np

from .dataset import camera_arm_timestamp, clean
from .flow_odometry import DEGRADED, LOST, TRACKING, WAITING
from .flow_pipeline import FlowPipeline, PipelineConfig
from .geometry import body_to_ned
from .mavlink import odometry_fields

# message ID, Hz: heartbeat, status, accelerometer, two pressure sensors, attitude, rangefinder.
STREAMS = ((0, 1), (1, 2), (27, 50), (29, 10), (137, 10), (30, 50), (132, 20))
# Read from ArduPilot 4.7.2. Source set 1 stays on GPS and set 2 is vision.
VISION_PARAMETERS = {"AHRS_EKF_TYPE": 3, "EK3_ENABLE": 1, "EK3_SRC2_POSXY": 6, "EK3_SRC2_VELXY": 6,
                     "EK3_SRC2_POSZ": 1, "EK3_SRC2_VELZ": 0, "EK3_SRC2_YAW": 1, "VISO_TYPE": 1}
QUALITY_MIN = 50
SILENCE_S = .15   # The FC refuses to arm after 0.3 s without a vision message.
SYNC_S = 1.


class Output:
    """Builds the FC message. The offset only moves what is sent, never the estimate."""

    def __init__(self):
        self.offset = np.zeros(2)

    def message(self, stamp, angles, estimate=None, height=0.):
        usable = estimate is not None and estimate.quality >= 0 and estimate.velocity_known
        angles = tuple(float(a) for a in angles) if angles is not None else (0., 0., 0.)
        if not usable:
            reset = estimate.reset_count if estimate is not None else 0
            return odometry_fields(0., 0., 0., angles, 1., stamp, reset, -1)
        north, east = estimate.position + self.offset
        # The FC adds the three position variances together.
        fields = odometry_fields(north, east, -height, angles, estimate.sigma_m / math.sqrt(3), stamp,
                                 estimate.reset_count, max(QUALITY_MIN, estimate.quality))
        body = body_to_ned(*angles).T @ np.array([*estimate.velocity, 0.])
        fields.update(vx=float(body[0]), vy=float(body[1]), vz=float(body[2]))
        return fields


class Recorder:
    """Saves a session that tools/flow/flow_bench.py can replay. Disk work stays off the live loop."""

    def __init__(self, folder, started_s, details=None):
        self.folder = Path(folder)
        (self.folder / "frames").mkdir(parents=True)
        (self.folder / "session.json").write_text(json.dumps(
            dict(host_start_monotonic_ns=round(started_s * 1e9), kind="flow_runtime", **(details or {})), indent=2))
        self.queue, self.dropped, self.error = queue.Queue(maxsize=600), 0, None
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def add(self, stream, row, jpeg=None):
        try:
            self.queue.put_nowait((stream, row, jpeg))
        except queue.Full:
            self.dropped += 1

    def _write(self):
        files = {name: (self.folder / f"{name}.jsonl").open("w", encoding="utf-8")
                 for name in ("frames", "telemetry", "flow", "events")}
        try:
            while (item := self.queue.get()) is not None:
                stream, row, jpeg = item
                if self.error:
                    continue
                try:
                    if jpeg is not None:
                        (self.folder / row["image"]).write_bytes(jpeg)
                    files[stream].write(json.dumps(row) + "\n")
                except (OSError, TypeError, ValueError) as error:
                    self.error = repr(error)
        finally:
            for file in files.values():
                file.close()

    def close(self):
        self.queue.put(None)
        self.thread.join(timeout=30)
        return not self.thread.is_alive()


class FlowRuntime:
    """`clock` returns seconds on the same clock as the image capture times."""

    def __init__(self, pipeline, *, send=None, recorder=None, clock=time.monotonic, wait_s=.06):
        self.pipeline, self.send, self.recorder = pipeline, send, recorder
        self.clock, self.wait_s = clock, wait_s
        self.output = Output()
        self.frames = asyncio.Queue(maxsize=2)
        self.counts, self.latency, self.done_at = Counter(), [], []
        self.estimate = self.armed = None
        self.steady_since = None
        self.last_sent = self.last_sync = self.last_stamp = -math.inf

    def receive(self, name, fields, received_s):
        if name == "HEARTBEAT" and fields.get("autopilot") == 3:
            self.armed = bool(int(fields.get("base_mode") or 0) & 128)
        self.pipeline.receive(name, fields, received_s)
        if self.recorder:
            self.recorder.add("telemetry", dict(message=name, fields=clean(fields),
                                                received_monotonic_ns=round(received_s * 1e9)))

    def add_frame(self, frame):
        """Keep only the newest images, so a slow moment never builds up delay."""
        if self.frames.full():
            self.frames.get_nowait()
            self.counts["frames_skipped"] += 1
        self.frames.put_nowait(frame)

    @property
    def state(self):
        """The state now, even if no new image has arrived to report a loss."""
        if self.estimate is None:
            return WAITING
        limit = self.pipeline.flow.config.lost_after_s
        if self.estimate.state in (TRACKING, DEGRADED) and self.clock() - self.pipeline.flow.last_valid > limit + .2:
            return LOST
        return self.estimate.state

    def steady_for(self):
        return self.clock() - self.steady_since if self.steady_since is not None and self.state == TRACKING else 0.

    async def _transmit(self, fields):
        if self.send:
            await self.send("ODOMETRY", fields)
        self.last_sent = self.clock()

    async def keep_alive(self):
        """Never go silent, and show the FC once a second what a message without camera delay looks like.

        The FC takes its least-delayed recent message as the zero of the Pi clock. Without
        these it would count the constant camera delay as zero.
        """
        while True:
            now = self.clock()
            if now - self.last_sent > SILENCE_S or now - self.last_sync > SYNC_S:
                angles = self.pipeline.attitude.values[-1] if self.pipeline.attitude.values else None
                quiet = SimpleNamespace(quality=-1, reset_count=self.estimate.reset_count) if self.estimate else None
                await self._transmit(self.output.message(now, angles, quiet))
                self.last_sync = now
                self.counts["sync_messages"] += 1
            await asyncio.sleep(.02)

    async def process(self, frame):
        stamp = camera_arm_timestamp(frame) / 1e9
        received = frame["host_received_monotonic_ns"] / 1e9
        while not self.pipeline.ready(stamp) and self.clock() < received + self.wait_s:
            await asyncio.sleep(.002)
        pose = self.pipeline.orientation(stamp)

        def work():
            image = cv2.imdecode(np.frombuffer(frame["jpeg"], np.uint8), cv2.IMREAD_GRAYSCALE)
            return self.pipeline.update(stamp, self.pipeline.rectify(image), pose)

        estimate = await asyncio.to_thread(work)
        fields = self.output.message(stamp, pose.angles, estimate, pose.height or 0.)
        await self._transmit(fields)
        now = self.clock()
        self.estimate = estimate
        self.counts["frames"] += 1
        self.counts["measured"] += fields["quality"] >= 0
        self.counts[f"reason_{estimate.reason}"] += 1
        self.latency.append(now - stamp)
        self.done_at.append(now)
        steady = estimate.quality >= 0 and estimate.state == TRACKING
        self.steady_since = (self.steady_since if self.steady_since is not None else stamp) if steady else None
        if self.recorder:
            name = f"frames/{frame['sequence']:06d}.jpg"
            self.recorder.add("frames", {k: v for k, v in frame.items() if k != "jpeg"} |
                              dict(image=name, armed_at_capture=self.armed), frame["jpeg"])
            self.recorder.add("flow", dict(seconds=stamp, done_s=now, state=estimate.state, reason=estimate.reason,
                quality=fields["quality"], north_m=float(estimate.position[0]), east_m=float(estimate.position[1]),
                north_m_s=float(estimate.velocity[0]), east_m_s=float(estimate.velocity[1]),
                sigma_m=estimate.sigma_m, height_m=pose.height, resets=estimate.reset_count,
                offset_m=self.output.offset.tolist(), sent=bool(self.send)))

    async def run(self):
        alive = asyncio.create_task(self.keep_alive())
        try:
            while True:
                getter = asyncio.create_task(self.frames.get())
                done, _ = await asyncio.wait((getter, alive), return_when=asyncio.FIRST_COMPLETED)
                if alive in done:
                    getter.cancel()
                    alive.result()
                await self.process(getter.result())
        finally:
            alive.cancel()
            await asyncio.gather(alive, return_exceptions=True)

    def summary(self):
        result = dict(self.counts)
        if len(self.latency) > 1:
            result.update(rate_hz=(len(self.done_at) - 1) / (self.done_at[-1] - self.done_at[0]),
                capture_to_send_ms_p50=1000 * float(np.percentile(self.latency, 50)),
                capture_to_send_ms_p95=1000 * float(np.percentile(self.latency, 95)))
        if self.recorder:
            result.update(records_dropped=self.recorder.dropped, record_error=self.recorder.error)
        return result


async def check_vision_parameters(link, camera_frd):
    """Read only. Wrong settings stop the run before anything is sent."""
    from .x500_preflight import read_parameters
    found = await read_parameters(link, (*VISION_PARAMETERS, "VISO_QUAL_MIN"))
    # The FC removes the camera's offset, so it has to know the same position we do.
    offsets = await read_parameters(link, ("VISO_POS_X", "VISO_POS_Y", "VISO_POS_Z"), floats=True)
    wrong = [f"{name} is {found[name]}, needs {value}" for name, value in VISION_PARAMETERS.items() if found[name] != value]
    if found["VISO_QUAL_MIN"] != QUALITY_MIN:
        wrong.append(f"VISO_QUAL_MIN is {found['VISO_QUAL_MIN']}, needs {QUALITY_MIN}")
    wrong += [f"{name} is {value}, needs {expected}" for (name, value), expected in zip(offsets.items(), camera_frd)
              if value is None or abs(value - expected) > .005]
    if wrong:
        raise RuntimeError("The FC is not set up for vision: " + "; ".join(wrong))
    return found | offsets


async def live(args):
    from .dataset_camera import PiCapture
    from .mavlink import Link
    from .x500_preflight import observe
    config = PipelineConfig(calibration=args.calibration, hfov_deg=args.hfov_deg, camera_yaw_deg=args.camera_yaw_deg,
        max_range_m=args.max_range_m, use_pressure=args.use_pressure, camera_frd=tuple(args.camera_frd), range_frd=tuple(args.range_frd))
    folder = args.output or Path("output") / f"flow_live_{datetime.now():%Y%m%d_%H%M%S}"
    recorder = Recorder(folder, time.monotonic(), dict(settings=clean(vars(args) | {"output": str(folder)})))
    runtime = FlowRuntime(FlowPipeline(config), recorder=recorder)
    link = Link(message_callback=lambda name, fields, ns: runtime.receive(name, fields, ns / 1e9))
    camera = task = pump = None
    try:
        await link.connect(args.address, request_streams=False)
        await observe(link, STREAMS)
        if args.send:
            await check_vision_parameters(link, config.camera_frd)
            runtime.send = link.send
        incoming = asyncio.Queue(maxsize=2)
        camera = PiCapture(args, asyncio.get_running_loop(), incoming)

        async def feed():
            while True:
                runtime.add_frame(await incoming.get())

        task, pump = asyncio.create_task(runtime.run()), asyncio.create_task(feed())
        camera.start()
        print(f"Recording to {folder}. " + ("Sending vision to the FC." if args.send else "Not sending to the FC."), flush=True)
        end = time.monotonic() + args.seconds
        while time.monotonic() < end:
            await asyncio.sleep(1)
            if camera.error:
                raise RuntimeError(f"Camera stopped: {camera.error}")
            if task.done():
                task.result()
            e = runtime.estimate
            print(f"{runtime.state:9s}" + (f" N {e.position[0]:+.2f} E {e.position[1]:+.2f} m  {e.reason}" if e else
                                           " waiting for images"), flush=True)
    finally:
        for job in (pump, task):
            if job:
                job.cancel()
        await asyncio.gather(*(j for j in (pump, task) if j), return_exceptions=True)
        if camera:
            await asyncio.to_thread(camera.close)
        link.close()
        await asyncio.to_thread(recorder.close)
        (folder / "summary.json").write_text(json.dumps(runtime.summary(), indent=2))
        print(json.dumps(runtime.summary(), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", default="serial:///dev/ttyAMA0:921600")
    parser.add_argument("--seconds", type=float, default=60.)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--send", action="store_true", help="Send vision position to the FC")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--hfov-deg", type=float, default=66.)
    parser.add_argument("--camera-yaw-deg", type=float, default=0.)
    parser.add_argument("--camera-frd", type=float, nargs=3, default=(0., 0., 0.), metavar=("F", "R", "D"),
                        help="Camera position from the Pixhawk in metres: forward, right, down")
    parser.add_argument("--range-frd", type=float, nargs=3, default=(0., 0., 0.), metavar=("F", "R", "D"))
    parser.add_argument("--max-range-m", type=float, default=2.)
    parser.add_argument("--use-pressure", action="store_true", help="height from air pressure and the rangefinder together")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=float, default=20.)
    parser.add_argument("--lens-position", type=float, required=True, help="Your measured fixed focus")
    parser.add_argument("--exposure-us", type=int, help="Fixed exposure, for example 2000 in daylight")
    parser.add_argument("--analogue-gain", type=float, default=1.)
    asyncio.run(live(parser.parse_args()))


if __name__ == "__main__":
    main()
