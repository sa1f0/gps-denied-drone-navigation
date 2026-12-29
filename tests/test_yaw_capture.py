import json
from pathlib import Path
import tempfile
import time
import unittest

from localnav.yaw_capture import YawCapture


class YawCaptureTest(unittest.IsolatedAsyncioTestCase):
    async def capture_frame(self, folder, imu):
        class Camera:
            configuration = {"source": "test"}
            error = None
            dropped = 0

            def __init__(self, settings, loop, queue):
                self.queue = queue

            def start(self):
                stamp = time.monotonic_ns()
                capture.receive("HEARTBEAT", {"autopilot": 3, "type": 2, "base_mode": 128}, stamp - 100)
                capture.receive("EXTENDED_SYS_STATE", {"landed_state": 2}, stamp - 80)
                capture.receive("ATTITUDE", {"yaw": .25, "roll": 0, "pitch": 0, "time_boot_ms": 7}, stamp - 50)
                if imu:
                    capture.receive("RAW_IMU", dict(xacc=11, yacc=5, zacc=-900, xgyro=0, ygyro=0, zgyro=50,
                                                    time_usec=7000), stamp - 40)
                capture.receive("ATTITUDE", {"yaw": .5, "roll": 0, "pitch": 0, "time_boot_ms": 8}, stamp + 50)
                self.queue.put_nowait(dict(sequence=0, host_received_monotonic_ns=stamp,
                    sensor_timestamp_ns=stamp-20, metadata={"ExposureTime": 1000}, jpeg=b"example"))

            def close(self):
                return True

        capture = YawCapture(folder, 1.0, camera_factory=Camera)
        await capture.start()
        return capture

    async def test_saves_armed_frame_and_all_raw_samples_without_attaching_future_yaw(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            capture = await self.capture_frame(folder, imu=True)
            try:
                capture.require_ready()
            finally:
                summary = await capture.close()
            row = json.loads((folder / "frames.jsonl").read_text())
            raw = [json.loads(line) for line in (folder / "telemetry.jsonl").read_text().splitlines()]
            self.assertEqual((folder / row["image"]).read_bytes(), b"example")
            self.assertEqual(row["telemetry"]["ATTITUDE"]["fields"]["yaw"], .25)
            self.assertEqual(row["telemetry"]["RAW_IMU"]["fields"]["time_usec"], 7000)
            self.assertEqual(raw[-1]["fields"]["yaw"], .5)
            self.assertTrue(row["armed_at_capture"])
            self.assertEqual(summary["frames_armed"], 1)
            self.assertEqual(summary["frames_with_imu"], 1)
            self.assertEqual(summary["frames_reported_in_air"], 1)
            self.assertEqual(summary["in_air_frames_with_data"], 1)
            self.assertFalse(summary["time_alignment_verified"])

    async def test_missing_raw_imu_blocks_launch_readiness(self):
        with tempfile.TemporaryDirectory() as path:
            capture = await self.capture_frame(Path(path), imu=False)
            try:
                with self.assertRaisesRegex(RuntimeError, "accelerometer and gyro"):
                    capture.require_ready()
            finally:
                summary = await capture.close()
            self.assertEqual(summary["frames_reported_in_air"], 1)
            self.assertEqual(summary["in_air_frames_with_data"], 0)
