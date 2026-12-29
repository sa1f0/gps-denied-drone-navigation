"""Time the live flow loop with the real camera and no FC.

Attitude and height are made up, so this measures speed and delay, never accuracy.
Nothing here opens a flight-controller connection.
"""
import argparse
import asyncio
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from localnav.dataset_camera import PiCapture
from localnav.flow_pipeline import FlowPipeline, PipelineConfig
from localnav.flow_runtime import FlowRuntime, Recorder


async def main(args):
    recorder = Recorder(args.output, time.monotonic(), dict(note="Made-up attitude and height. Timing only."))
    runtime = FlowRuntime(FlowPipeline(PipelineConfig(constant_height_m=args.height_m)), recorder=recorder)
    incoming = asyncio.Queue(maxsize=2)
    camera = PiCapture(args, asyncio.get_running_loop(), incoming)
    ages, stamps, exposures = [], [], []

    async def fake_attitude():
        while True:
            now = time.monotonic()
            runtime.receive("ATTITUDE", dict(roll=0., pitch=0., yaw=0., time_boot_ms=now * 1000), now)
            await asyncio.sleep(.02)

    async def feed():
        while True:
            frame = await incoming.get()
            stamps.append(frame["sensor_timestamp_ns"] / 1e6)
            ages.append(frame["host_received_monotonic_ns"] / 1e6 - stamps[-1])
            exposures.append(frame["metadata"].get("ExposureTime"))
            runtime.add_frame(frame)

    jobs = [asyncio.create_task(j) for j in (fake_attitude(), runtime.run(), feed())]
    camera.start()
    begun, cpu = time.monotonic(), time.process_time()
    try:
        done, _ = await asyncio.wait(jobs, timeout=args.seconds, return_when=asyncio.FIRST_EXCEPTION)
        for job in done:
            job.result()
    finally:
        cpu = (time.process_time() - cpu) / (time.monotonic() - begun)
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        await asyncio.to_thread(camera.close)
        await asyncio.to_thread(recorder.close)
    gaps = np.diff(stamps)
    result = runtime.summary() | dict(camera_error=camera.error, camera_frames=len(stamps), camera_dropped=camera.dropped,
        cpu_cores_used=cpu, median_exposure_us=float(np.median(exposures)) if exposures else None)
    if len(gaps):
        result.update(frame_gap_ms=[float(x) for x in np.percentile(gaps, [0, 50, 100])],
                      capture_to_python_ms=[float(x) for x in np.percentile(ages, [0, 50, 95, 100])])
    (args.output / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=30.)
    parser.add_argument("--height-m", type=float, default=1.5)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=float, default=20.)
    parser.add_argument("--lens-position", type=float, default=1.)
    parser.add_argument("--exposure-us", type=int)
    parser.add_argument("--analogue-gain", type=float, default=1.)
    asyncio.run(main(parser.parse_args()))
