"""Replay a rendered recording end to end and score it against printed targets."""
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.flow.flow_bench import Options, replay, run, score
from localnav.field_replay import NADIR_TO_BODY
from localnav.geometry import body_to_ned
from localnav.ground_targets import path_layout, save_layout
from tests.test_flow_inputs import pressure_at
from tests.test_ground_targets import CAMERA, SIZE, make_path_ground, render_path

BEARING = math.radians(70)


def make_session(folder, length=8., speed=1., fps=10, height=1.5, mislead_gps=False):
    """A flight down the tape, heading 70 degrees, with realistic message timing."""
    layout = path_layout(length)
    ground = make_path_ground(layout)
    session = folder / "session"
    (session / "frames").mkdir(parents=True)
    save_layout(layout, folder / "layout.json")
    (folder / "camera.json").write_text(json.dumps(dict(model="pinhole", image_size=list(SIZE),
                                        camera_matrix=CAMERA.tolist(), distortion=[0.] * 5)))
    zero = 50_000_000_000
    (session / "session.json").write_text(json.dumps(dict(host_start_monotonic_ns=zero)))
    hold, total = 1.5, 3. + length / speed

    def pose(t):
        x = min(length, max(0., (t - hold) * speed))
        angles = (.04 * math.sin(2.1 * t), -.03 + .04 * math.sin(1.7 * t), BEARING + .1 * math.sin(.8 * t))
        return x, .05 * math.sin(t), angles

    messages, rng = [], np.random.default_rng(0)
    for i in range(int(total * 20) + 6):
        t = i / 20
        x, y, angles = pose(t)
        late = .005 + abs(rng.normal(0, .01))
        messages.append((t + late, "ATTITUDE", dict(zip(("roll", "pitch", "yaw"), angles)) | {"time_boot_ms": 7000 + t * 1000}))
        if i % 2 == 0:
            body = body_to_ned(*angles)
            messages.append((t + .001, "DISTANCE_SENSOR", dict(orientation=25, current_distance=100 * height / body[2, 2],
                             min_distance=20, max_distance=300)))
            messages.append((t + .001, "SCALED_PRESSURE", dict(press_abs=pressure_at(height))))
        if mislead_gps:
            messages.append((t, "LOCAL_POSITION_NED", dict(x=1e3 * t, y=-1e3, z=9., vx=50., vy=50., vz=0.)))
            messages.append((t, "GPS_RAW_INT", dict(fix_type=6, lat=int(1e7 + 1e5 * i), lon=0)))
    with (session / "telemetry.jsonl").open("w") as stream:
        for t, name, fields in sorted(messages, key=lambda m: m[0]):
            print(json.dumps(dict(message=name, fields=fields, received_monotonic_ns=zero + int(t * 1e9))), file=stream)
    with (session / "frames.jsonl").open("w") as stream:
        for i in range(int(total * fps)):
            t = i / fps + .013
            x, y, (roll, pitch, yaw) = pose(t)
            rotation = body_to_ned(roll, pitch, yaw - BEARING) @ NADIR_TO_BODY
            name = f"frames/{i:06d}.jpg"
            cv2.imwrite(str(session / name), render_path(ground, x, y, height, rotation))
            stamp = zero + int(t * 1e9)
            print(json.dumps(dict(image=name, sequence=i, sensor_timestamp_ns=stamp, armed_at_capture=True,
                                  host_received_monotonic_ns=stamp + 45_000_000)), file=stream)
    return session


class FlowBenchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = TemporaryDirectory()
        cls.folder = Path(cls.temporary.name)
        cls.session = make_session(cls.folder)
        cls.options = Options(calibration=cls.folder / "camera.json", layout=cls.folder / "layout.json")

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_eight_metre_path_passes_and_report_is_saved(self):
        summary = run(self.session, self.options, self.folder / "report")
        result = summary["score"]
        self.assertTrue(result["passed"], result)
        self.assertLess(result["max_error_m"], .04)
        self.assertGreater(result["path_length_m"], 7.5)
        self.assertGreater(result["tracked_share"], .95)
        self.assertTrue((self.folder / "report" / "trajectory.csv").is_file())
        with self.assertRaises(FileExistsError):
            run(self.session, self.options, self.folder / "report")

    def test_attitude_delay_correction_does_not_lose_frames(self):
        rows, _ = replay(self.session, Options(calibration=self.options.calibration, layout=self.options.layout,
                                               attitude_delay_ms=80, end_s=4.))
        self.assertTrue(all(r["reason"] != "missing_attitude" for r in rows[2:]))

    def test_ten_percent_height_error_fails(self):
        rows, _ = replay(self.session, Options(calibration=self.options.calibration, layout=self.options.layout,
                                               constant_height_m=1.65))
        result = score(rows)
        self.assertFalse(result["passed"])
        self.assertAlmostEqual(result["max_error_m"], .8, delta=.12)

    def test_gps_and_fused_position_cannot_change_the_estimate(self):
        with TemporaryDirectory() as folder:
            short = make_session(Path(folder), length=1.)
            plain, _ = replay(short, Options(calibration=self.options.calibration, layout=self.options.layout))
        with TemporaryDirectory() as folder:
            short = make_session(Path(folder), length=1., mislead_gps=True)
            misled, _ = replay(short, Options(calibration=self.options.calibration, layout=self.options.layout))
        np.testing.assert_array_equal([r["north_m"] for r in plain], [r["north_m"] for r in misled])


class ScoreTest(unittest.TestCase):
    def rows(self, error=0., lose=()):
        return [dict(seconds=i / 10, state="tracking", quality=-1 if i in lose else 90, north_m=i / 10, east_m=0., camera_yaw=0.,
                     truth_forward_m=i / 10 + (error if i == 40 else 0), truth_right_m=0., truth_yaw=0.) for i in range(81)]

    def test_one_bad_moment_fails_the_whole_path(self):
        self.assertTrue(score(self.rows())["passed"])
        self.assertFalse(score(self.rows(error=.6))["passed"])

    def test_lost_frames_reduce_coverage_and_are_not_scored(self):
        result = score(self.rows(lose=range(30, 40)))
        self.assertFalse(result["passed"])
        self.assertEqual(result["sightings_without_estimate"], 10)

    def test_no_targets_means_no_score(self):
        rows = [r | dict(truth_forward_m=None, truth_right_m=None, truth_yaw=None) for r in self.rows()]
        self.assertIsNone(score(rows))


if __name__ == "__main__":
    unittest.main()
