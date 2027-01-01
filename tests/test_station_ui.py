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
        self.assertEqual(logic.plan_words(dict(pattern="flow_square", height_m=3, distance_m=5, hold_s=5)),
                         "Vision square: 3.0 m high, 5.0 m on each side, 5 s hover at the end")
        self.assertIn("5.0 m forward", logic.plan_words(dict(pattern="flow_line", height_m=3, distance_m=5, hold_s=5)))

    def test_the_app_and_the_pi_know_the_same_flights(self):
        from localnav.flow_mission import ON_VISION, PATTERNS
        self.assertEqual((set(logic.MISSIONS), logic.ON_VISION), (set(PATTERNS), ON_VISION))


    def test_search_words_and_checks(self):
        words = logic.plan_words(dict(pattern="search", height_m=1.5, distance_m=2, hold_s=10, side_m=5, map_all=True, slam=True))
        self.assertEqual(words, "Find crosshair: 1.5 m high, 5 × 5 m around the start, the whole area first, 10 s over the crosshair, SLAM corrects the drift")
        self.assertIn("camera", status(READY, state={}, mission="search")[0])

    def test_pixhawk_setup_words(self):
        plan = dict(board="Pixhawk6X", rescue=False, settings_read=1400, firmware=dict(now="4.7.2", to="4.7.3", needed=True, problem=None), script=dict(now=None, to=2),
                    groups=dict(safety=[], script=[("SCR_ENABLE", 0., 1, "Scripts")], vision=[("VISO_TYPE", None, 1, "Camera")]))
        self.assertEqual(logic.setup_choices(plan), dict(firmware=("Firmware 4.7.2 → 4.7.3", True, True), safety=("Safety settings: already right", False, False),
                         script=("Stick takeover on the Pixhawk: 1 change and copy the script", True, True), vision=("Flying on vision: 1 change", True, False)))
        self.assertIn("VISO_TYPE  missing → 1", logic.setup_details(plan, ["firmware", "vision"]))
        self.assertIn("only arms while the Pi", logic.setup_details(plan, ["vision"]))
        self.assertIn("Don't unplug", logic.setup_question(plan, ["firmware"]))
        self.assertNotIn("Don't unplug", logic.setup_question(plan, ["script"]))
        other = plan | dict(firmware=dict(now="4.7.2", to="4.7.3", needed=True, problem="Not a Pixhawk 6X."))
        self.assertFalse(logic.setup_choices(other)["firmware"][1])

    def test_problems_come_first(self):
        row = lambda group, level: dict(group=group, name=level, level=level, detail="", fix="")
        groups = logic.check_groups([row("a", "good"), row("b", "warn"), row("c", "good"), row("c", "bad"), row("d", "none")])
        self.assertEqual([g for g, _ in groups], ["c", "b", "d", "a"])
        self.assertEqual(groups[0][1][0]["level"], "bad")

    def test_the_summary_never_hides_anything(self):
        summary = lambda **c: logic.check_summary(dict(counts=dict(good=5, warn=0, bad=0, none=0) | c, seconds=6))
        self.assertEqual(summary()[2], "good")
        self.assertEqual(summary(none=1)[2], "warn")
        self.assertEqual(summary(warn=1, bad=2)[::2], ("2 problems to fix", "bad"))


if __name__ == "__main__":
    unittest.main()
