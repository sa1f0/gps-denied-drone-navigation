"""Check the flat-ground geometry, gap handling and independent offline scoring."""

import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.field.prepare_field_map import prepare_map
from tools.field.review_x500_navigation import review, score_positions
from localnav.dataset_camera import manual_exposure_controls
from localnav.field_registration import ENU_TO_NED, FieldMap, MapWindow, overlapping_windows
from localnav.field_replay import MapCorrection, NADIR_TO_BODY, RelativePath, ReplayOptions, Samples
from localnav.geometry import MapGeometry, body_to_ned


def make_recording(directory):
    """Render a camera path from a measured plane and give the replay biased GPS."""
    width = height = 1400
    extent, agl = 16., 5.
    rng = np.random.default_rng(18)
    map_image = np.full((height, width, 3), 165, np.uint8)
    for _ in range(2600):
        east_px, north_px = rng.integers(10, height - 10, size=2)
        size, level = int(rng.integers(3, 16)), int(rng.integers(20, 220))
        cv2.circle(map_image, (int(east_px), int(north_px)), size, (level,) * 3, int(rng.integers(1, 6)))
    image_path = directory / "reference.png"
    cv2.imwrite(str(image_path), map_image)
    latitude, longitude = 31.94, 35.91
    map_file = prepare_map(image_path, directory / "map", width_m=extent, height_m=extent,
                           origin=(latitude, longitude, 800.))
    session = directory / "recording"
    (session / "frames").mkdir(parents=True)
    zero = 99_000_000_000
    (session / "session.json").write_text(json.dumps({"host_start_monotonic_ns": zero}))
    focal = 640 / (2 * np.tan(np.deg2rad(33)))
    camera = np.array([[focal, 0., 319.5], [0., focal, 179.5], [0., 0., 1.]])
    calibration = directory / "camera.json"
    calibration.write_text(json.dumps({"camera_matrix": camera.tolist(), "distortion": [0.] * 5,
                                       "image_size": [640, 360]}))
    gsd = extent / width
    map_to_ground = np.array([[gsd, 0., gsd / 2 - extent / 2],
                              [0., -gsd, extent / 2 - gsd / 2], [0., 0., 1.]])
    truth = directory / "reference_positions.csv"
    with (session / "frames.jsonl").open("w") as manifest, (session / "telemetry.jsonl").open("w") as telemetry, \
            truth.open("w", newline="") as measured:
        writer = csv.writer(measured)
        writer.writerow(("seconds", "north_m", "east_m"))
        for index in range(61):
            seconds = index / 10
            stamp = zero + index * 100_000_000
            north = -.9 + .25 * seconds
            east = -1.25 + .27 * seconds
            angles = (0.045 * np.sin(seconds * 1.9), 0.035 * np.cos(seconds * 2), .16 * seconds)
            camera_rotation = ENU_TO_NED @ body_to_ned(*angles) @ NADIR_TO_BODY
            rotation = camera_rotation.T
            translation = -rotation @ [east, north, agl]
            plane_to_image = camera @ np.column_stack((rotation[:, :2], translation))
            frame = cv2.warpPerspective(map_image, plane_to_image @ map_to_ground, (640, 360))
            relative = f"frames/{index:04d}.jpg"
            if index in (27, 28):
                frame[:] = 127
            cv2.imwrite(str(session / relative), frame)
            print(json.dumps(dict(image=relative, host_received_monotonic_ns=stamp + 15000,
                                  sensor_timestamp_ns=stamp, armed_at_capture=True, sequence=index)), file=manifest)
            fields = dict(zip(("roll", "pitch", "yaw"), angles)) | {"time_boot_ms": index * 100}
            print(json.dumps(dict(message="ATTITUDE", fields=fields, received_monotonic_ns=stamp)), file=telemetry)
            if index % 2 == 0:
                writer.writerow((seconds, north, east))
                gps = dict(fix_type=3, h_acc=2500, time_usec=stamp // 1000,
                           lat=round((latitude + (north + 22) / 111319.5) * 1e7),
                           lon=round((longitude + east / 111319.5 / np.cos(np.deg2rad(latitude))) * 1e7))
                print(json.dumps(dict(message="GPS_RAW_INT", fields=gps, received_monotonic_ns=stamp)),
                      file=telemetry)
    return session, map_file, calibration, truth


class FieldReplayTest(unittest.TestCase):
    def test_capture_controls_allow_auto_and_check_manual_exposure(self):
        self.assertEqual(manual_exposure_controls(None, 1., 20), {})
        self.assertEqual(manual_exposure_controls(2000, 2., 20),
                         {"AeEnable": False, "ExposureTime": 2000, "AnalogueGain": 2.})
        with self.assertRaises(ValueError):
            manual_exposure_controls(50_000, 2., 20)

    def test_tile_search_covers_edges_and_deduplicates_full_map(self):
        geometry = MapGeometry(120, 100, 12., 10.)
        windows = overlapping_windows(geometry, (6., 14., 20.))
        self.assertIn(MapWindow(60, 40, 60, 60), windows)
        self.assertEqual(windows.count(MapWindow(0, 0, 120, 100)), 1)
        self.assertTrue(all(window.x + window.width <= 120 and window.y + window.height <= 100 for window in windows))

    def test_cnn_search_shortlists_by_similarity(self):
        field = FieldMap.__new__(FieldMap)
        field.windows = [MapWindow(0, 0, 2, 2), MapWindow(2, 0, 2, 2), MapWindow(4, 0, 2, 2)]
        field.top_k = 2
        field.embeddings = np.array([[0., 1.], [1., 0.], [.8, .6]])
        field.query_encoder = lambda frame: np.array([[1., 0.]])
        self.assertEqual(field.candidate_windows(None), [(field.windows[1], 1.), (field.windows[2], .8)])

    def test_yaw_wrap_and_flow_gap(self):
        samples = Samples([(0., [0., 0., np.deg2rad(179)]), (.1, [0., 0., np.deg2rad(-179)])])
        self.assertAlmostEqual(float(samples.interpolate(.05, .2, angular=True)[2]), np.pi)
        self.assertIsNone(samples.interpolate(.05, .01, angular=True))
        path = RelativePath(None)
        np.testing.assert_equal(path.advance(None, True), [0., 0.])
        np.testing.assert_equal(path.advance(np.array([2., 3.]), True), [2., 3.])
        self.assertIsNone(path.advance(None, False))
        np.testing.assert_equal(path.advance(np.array([1., 1.]), True), [3., 4.])
        self.assertEqual(path.segment, 2)

    def test_correction_needs_agreement_and_does_not_cross_a_gap(self):
        corrector = MapCorrection(ReplayOptions(fix_interval_s=.5))
        first, reason, _ = corrector.update(0., np.zeros(2), 1, np.array([2., 1.]), True)
        self.assertIsNone(first)
        self.assertEqual(reason, "waiting_for_confirmation")
        pose, reason, _ = corrector.update(.5, np.ones(2), 1, np.array([3., 2.]), True)
        np.testing.assert_allclose(pose, [3., 2.])
        self.assertEqual(reason, "confirmed_correction")
        self.assertEqual(corrector.source, "visual_map")
        pose, reason, _ = corrector.update(1., np.ones(2), 1, np.array([20., 1.]), True)
        self.assertEqual(reason, "innovation_rejected")
        np.testing.assert_allclose(pose, [3., 2.])
        self.assertIsNone(corrector.update(1.2, None, 1, None, False)[0])
        self.assertIsNone(corrector.source)
        self.assertIsNone(corrector.update(1.5, np.ones(2), 2, np.array([3., 2.]), True)[0])

    def test_absolute_scoring_never_bridges_tracking_segments(self):
        rows = [{"seconds": 0., "flow": np.zeros(2), "flow_segment": 1},
                {"seconds": 1., "flow": np.ones(2), "flow_segment": 2}]
        _, _, scores = score_positions(rows, [(0.5, np.ones(2), None, None)], False, ["flow"])
        self.assertEqual(scores["flow"]["samples"], 0)

    def test_estimates_against_independent_pose_with_biased_gps_and_missing_frames(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            session, field, calibration, truth = make_recording(directory)
            report, summary = review(session, directory / "result",
                options=ReplayOptions(height_source="constant", agl_m=5., fix_interval_s=.5),
                map_path=field, calibration=calibration, truth=truth)
            self.assertTrue(report.is_file())
            self.assertGreaterEqual(summary["corrections"]["confirmed_correction"], 2)
            position = summary["scores"]["survey_absolute"]["methods"]["fused"]
            gps = summary["scores"]["gps_absolute"]["methods"]["fused"]
            self.assertGreaterEqual(position["samples"], 15)
            self.assertLess(position["p95_m"], .75)
            self.assertGreater(gps["median_m"], 15.)
            with (report.parent / "trajectory.csv").open(newline="") as stream:
                data = {int(row["sequence"]): row for row in csv.DictReader(stream)}
            self.assertEqual(data[27]["fused_north_m"], "")
            self.assertNotEqual(data[60]["fused_north_m"], "")


if __name__ == "__main__":
    unittest.main()
