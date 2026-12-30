"""Check what the ground station tells the pilot. No Qt or Pi needed."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools/station"), str(ROOT)]
from station_ui import logic

READY = dict(heartbeat_age_s=.4, mode="GUIDED", armed=False, gps_fix=3, sats=14, ekf_ok=True, prearm=True, rc_ok=True)
CAMERA = dict(camera=True, camera_settings=dict(lens_position=.67))


def status(telemetry, age=.1, state=CAMERA, mission="flow_hold", connected=True):
    return logic.headline(telemetry, age, connected, logic.checks(telemetry, age, state, mission))


class LogicTest(unittest.TestCase):
    def test_ready_needs_every_check(self):
        self.assertEqual(status(READY), ("Ready to fly", "good"))
        for change in (dict(mode="LOITER"), dict(gps_fix=2), dict(ekf_ok=False), dict(prearm=None), dict(rc_ok=False)):
            self.assertEqual(status(READY | change)[1], "warn", change)
        self.assertIn("focus", status(READY, state=dict(camera=True, camera_settings={}))[0])
        self.assertEqual(status(READY, state={}, mission="hover")[0], "Ready to fly")

    def test_old_data_is_never_shown_as_good(self):
        self.assertEqual(status(READY, age=4.), ("No data from the Pi", "bad"))
        self.assertEqual(status(READY | dict(heartbeat_age_s=5.)), ("Pixhawk link lost", "bad"))
        self.assertTrue(all(not ok for name, ok, _ in logic.checks(READY, 4., CAMERA, "hover")))
        self.assertEqual(status(READY, connected=False)[1], "idle")

    def test_vision_words(self):
        self.assertEqual(logic.vision_note(dict(state="tracking", rate_hz=20))[1], "good")
        self.assertEqual(logic.vision_note(dict(state="lost", rate_hz=20, reason="too_little_texture")),
                         ("Lost: Too little ground texture", "bad"))

    def test_slam_words(self):
        self.assertIsNone(logic.slam_note(dict(state="tracking")))
        self.assertEqual(logic.slam_note(dict(slam=dict(state="working", photos=9, correction_m=.031))), ("SLAM: 9 photos, corrects 3 cm", "good"))
        self.assertEqual(logic.slam_note(dict(slam=dict(state="silent", photos=9, correction_m=None)))[1], "warn")

    def test_plan_and_focus_words(self):
        self.assertEqual(logic.plan_words(dict(pattern="flow_hold", height_m=1.5, distance_m=2, hold_s=60)),
                         "Vision hold: 1.5 m high, 2.0 m forward, 60 s hold")
        self.assertIn("SLAM corrects", logic.plan_words(dict(pattern="flow_hold", height_m=1.5, distance_m=2, hold_s=60, slam=True)))
        self.assertIn("only watches", logic.plan_words(dict(pattern="hover", height_m=1.5, distance_m=2, hold_s=60, slam=True)))
        self.assertEqual(logic.focus_distance(.67), "1.49 m")


if __name__ == "__main__":
    unittest.main()
