"""The Debug page: what stops arming, the motor test's safety rules, recording by hand, and the video. No hardware."""
import asyncio
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import time
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools/station"), str(ROOT), str(ROOT / "tests")]
from localnav import flow_station, guided_bench, quick_check, takeoff_debug
from localnav.flow_station import Station
from localnav.x500_guided import MissionStopped, preflight
from station_ui import logic
from station_ui.video import make_video
from test_quick_check import GOOD, FakeLink, connected
try:
    import PySide6
except ImportError:
    PySide6 = None

VALUES = GOOD | dict(GPS_HDOP_GOOD=140, BATT_MONITOR=4)


def ready_link():
    link = FakeLink()
    link.put("HEARTBEAT", custom_mode=4, type=2)
    link.put("SYS_STATUS", voltage_battery=16500)
    link.put("HOME_POSITION", latitude=1)
    link.put("EXTENDED_SYS_STATE", landed_state=1)
    link.put("GLOBAL_POSITION_INT", relative_alt=100)
    return link


def lines(watcher, link):
    return {r["name"]: r for r in watcher.update(link)["rows"]}


class WatcherTest(unittest.TestCase):
    def setUp(self):
        self.now, self.link = 100., ready_link()
        self.watcher = takeoff_debug.Watcher(VALUES, clock=lambda: self.now)

    def test_ready_agrees_with_the_missions_own_check(self):
        params = dict(AHRS_EKF_TYPE=3, EK3_ENABLE=1, EK3_SRC1_POSXY=3, GPS_HDOP_GOOD=140)
        self.assertTrue(self.watcher.update(self.link)["ready"])
        preflight(self.link, params)
        for name, change, line in (("HEARTBEAT", dict(custom_mode=5), "Guided mode"), ("GPS_RAW_INT", dict(fix_type=2), "GPS lock"), ("GPS_RAW_INT", dict(eph=200), "GPS quality"),
                                   ("EKF_STATUS_REPORT", dict(flags=1), "Position estimate"), ("EXTENDED_SYS_STATE", dict(landed_state=2), "On the ground"),
                                   ("GLOBAL_POSITION_INT", dict(relative_alt=900), "Stands still"), ("RC_CHANNELS", dict(chancount=0), "Transmitter"),
                                   ("SYS_STATUS", dict(onboard_control_sensors_health=0xFFFFFFF), "Pixhawk's own checks")):
            self.link = ready_link()
            self.link.put(name, **change)
            found = self.watcher.update(self.link)
            self.assertFalse(found["ready"], line)
            self.assertEqual(next(r for r in found["rows"] if r["name"] == line)["level"], "bad")
            with self.assertRaises(MissionStopped):
                preflight(self.link, params)
        self.link = ready_link()
        del self.link.latest["HOME_POSITION"]
        self.assertEqual(lines(self.watcher, self.link)["Home position"]["level"], "bad")

    def test_nothing_received_is_never_good(self):
        self.link.latest.clear()
        found = self.watcher.update(self.link)
        self.assertFalse(found["ready"])
        self.assertEqual([r["name"] for r in found["rows"] if r["level"] == "good"], [])
        logic.gps_words(found["gps"])

    def test_gps_lock_time_and_losses(self):
        self.link.put("GPS_RAW_INT", fix_type=1, eph=9999)
        self.assertIsNone(self.watcher.update(self.link)["gps"]["locked_after_s"])
        self.now = 142.
        self.link.put("GPS_RAW_INT", fix_type=3, eph=90, h_acc=1300)
        gps = self.watcher.update(self.link)["gps"]
        self.assertEqual((gps["locked"], gps["locked_after_s"], gps["losses"], gps["accuracy_m"]), (True, 42, 0, 1.3))
        self.link.put("GPS_RAW_INT", fix_type=1)
        self.watcher.update(self.link)
        gps = self.watcher.update(self.link)["gps"]
        self.assertEqual((gps["losses"], gps["locked_after_s"]), (1, 42))
        self.assertIn("Lost 1 time since", logic.gps_words(gps)[1])

    def test_sticks_reasons_and_battery(self):
        self.watcher.reasons = ["GPS 1: Bad fix", "Compass not calibrated"]
        self.link.put("RC_CHANNELS", chan3_raw=1500, chan1_raw=1700)
        self.link.put("SYS_STATUS", voltage_battery=14000, onboard_control_sensors_health=0xFFFFFFF)
        found = lines(self.watcher, self.link)
        self.assertEqual([found[n]["level"] for n in ("Throttle down", "Other sticks centred", "Battery")], ["bad", "bad", "warn"])
        self.assertEqual(found["Pixhawk's own checks"]["fix"], "GPS 1: Bad fix · Compass not calibrated")
        self.watcher.values = VALUES | dict(BATT_MONITOR=0)
        self.assertEqual(lines(self.watcher, self.link)["Battery"]["detail"], "Not measured")

    def test_transmitter_off_and_on_again(self):
        name = "Losing the transmitter is noticed"
        self.assertEqual(lines(self.watcher, self.link)[name]["detail"], "Not tried")
        self.link.put("RC_CHANNELS", chancount=0)
        self.assertEqual(lines(self.watcher, self.link)[name]["detail"], "Lost now")
        self.link.put("RC_CHANNELS", chancount=8)
        self.assertEqual(lines(self.watcher, self.link)[name]["level"], "good")


class Pixhawk(FakeLink):
    """Arms, turns a motor and disarms like the real firmware. Its heartbeat comes 50 times a second here."""

    def __init__(self, refuse_arm=False, never_disarms=False):
        super().__init__()
        self.latest, self.numbers = ready_link().latest, []
        self.refuse_arm, self.never_disarms, self.on, self.ends = refuse_arm, never_disarms, False, None

    async def command(self, number, params=None, timeout=None):
        self.numbers.append((number, params))
        if number == 400:
            if params[0] and self.refuse_arm:
                raise RuntimeError("Command 400 was refused")
            self.on = bool(params[0]) or self.never_disarms
        if number == 209:
            self.on, self.ends = True, time.monotonic() + params[3]

    async def beat(self):
        while True:
            if self.ends and time.monotonic() > self.ends:
                self.on, self.ends = self.never_disarms, None
            self.put("HEARTBEAT", base_mode=128 if self.on else 0)
            self.put("SERVO_OUTPUT_RAW", **{f"servo{i}_raw": 1150 if self.on else 1000 for i in range(1, 5)})
            await asyncio.sleep(.02)


class MotorTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.told = []
        self.station = Station(lambda kind, **f: self.told.append((kind, f)), folder.name)
        async def stable(link, params, **_):
            preflight(link, params)
        async def nothing(*_, **__):
            pass
        good = dict(AHRS_EKF_TYPE=3, EK3_ENABLE=1, EK3_SRC1_POSXY=3, GPS_HDOP_GOOD=140, ARMING_SKIPCHK=0, FS_THR_ENABLE=1, DISARM_DELAY=10)
        async def params(*_):
            return good
        self.params = good
        for name, value in (("stable_preflight", stable), ("observe", nothing), ("read_parameters", params)):
            patch = mock.patch.object(flow_station, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.use(Pixhawk())

    def use(self, link):
        self.link = self.station.link = link
        job = asyncio.create_task(link.beat())
        self.addCleanup(job.cancel)

    def motor(self, stage):
        return next((f for k, f in reversed(self.told) if k == "motor" and f["stage"] == stage), None)

    def sent(self, number):
        return [p for n, p in self.link.numbers if n == number]

    async def wait(self, condition, seconds=12):
        end = time.monotonic() + seconds
        while not condition():
            self.assertLess(time.monotonic(), end, "took too long")
            await asyncio.sleep(.01)

    async def begin_armed(self):
        await self.station.handle(dict(do="motor", arm=True, props_off=True))
        await self.wait(lambda: self.motor("ready"))
        self.assertEqual(self.sent(400), [])

    async def test_one_motor_without_arming_or_gps(self):
        self.link.put("GPS_RAW_INT", fix_type=0)
        await self.station.handle(dict(do="motor", motor=3, props_off=True))
        await self.wait(lambda: self.motor("done"))
        done = self.motor("done")
        self.assertEqual((done.get("error"), done["disarm_confirmed"], done["still_armed"], self.sent(209)), (None, True, False, [[3, 0, 8, .8, 1, 0, 0]]))
        self.assertIsNone(self.station.motor_task)

    async def test_what_it_refuses(self):
        for message, words in ((dict(motor=1), "propellers"), (dict(motor=1, props_off="yes"), "propellers"), (dict(motor=5, props_off=True), "four motors")):
            await self.station.handle(dict(do="motor", **message))
            self.assertIn(words, self.told[-1][1]["text"])
        self.link.put("SYS_STATUS", voltage_battery=4900)
        await self.station.handle(dict(do="motor", motor=1, props_off=True))
        self.assertIn("flight battery", self.told[-1][1]["text"])
        self.link.on = True
        await asyncio.sleep(.05)
        await self.station.handle(dict(do="motor", motor=1, props_off=True))
        self.assertIn("armed", self.told[-1][1]["text"])
        self.assertEqual(self.link.numbers, [])

    async def test_arming_needs_the_second_confirmation(self):
        await self.begin_armed()
        await self.station.handle(dict(do="motor_go", token="wrong"))
        self.assertEqual(self.sent(400), [])
        await self.station.handle(dict(do="mode", name="LAND"))
        self.assertIn("motor test", self.told[-1][1]["text"])
        await self.station.handle(dict(do="motor_go", token=self.motor("ready")["token"]))
        await self.wait(lambda: self.motor("done"))
        self.assertIsNone(self.motor("done").get("error"))
        self.assertEqual(([p[0] for p in self.sent(400)], self.sent(209), self.motor("done")["normal_arm_confirmed"], self.motor("done")["motors_idled"]), ([1, 0], [], True, 4))

    async def test_nobody_confirms(self):
        with mock.patch.object(flow_station, "CONFIRM_S", .1):
            await self.begin_armed()
            await self.wait(lambda: self.motor("done"))
        self.assertEqual((self.sent(400), "Nobody" in self.motor("done")["error"]), ([], True))

    async def armed_then(self, act):
        await self.begin_armed()
        await self.station.handle(dict(do="motor_go", token=self.motor("ready")["token"]))
        await self.wait(lambda: self.link.on)
        await act()
        await self.wait(lambda: self.motor("done"))
        self.assertFalse(self.link.on)
        self.assertEqual((self.sent(400)[-1][0], self.sent(209), self.motor("done")["still_armed"]), (0, [], False))

    async def test_stop_twice_still_disarms(self):
        async def act():
            await self.station.handle(dict(do="motor_stop"))
            await self.station.handle(dict(do="motor_stop"))
        await self.armed_then(act)

    async def test_land_stops_it(self):
        await self.armed_then(lambda: self.station.handle(dict(do="land")))

    async def test_a_lost_laptop_disarms(self):
        await self.armed_then(self.station.close)

    async def test_any_stick_or_switch_stops_it(self):
        async def act():
            self.link.put("RC_CHANNELS", chan5_raw=1500)
        await self.armed_then(act)
        self.assertIn("transmitter", self.motor("done")["error"])

    async def test_refused_arming_and_skipped_checks(self):
        self.use(Pixhawk(refuse_arm=True))
        await self.begin_armed()
        await self.station.handle(dict(do="motor_go", token=self.motor("ready")["token"]))
        await self.wait(lambda: self.motor("done"))
        self.assertIn("refused", self.motor("done")["error"])
        self.told.clear()
        for name, value in (("DISARM_DELAY", 0), ("ARMING_SKIPCHK", 1)):
            self.params[name] = value
        await self.station.handle(dict(do="motor", arm=True, props_off=True))
        await self.wait(lambda: self.motor("done"))
        self.assertIsNone(self.motor("ready"))

    async def test_a_pixhawk_that_stays_armed_is_said_loudly(self):
        self.use(Pixhawk(never_disarms=True))
        await self.station.handle(dict(do="motor", motor=1, props_off=True))
        await self.wait(lambda: self.motor("done"), 15)
        self.assertTrue(self.motor("done")["still_armed"])
        self.assertIn("MAY STILL BE ARMED", logic.motor_words(self.motor("done"))[0])


class PiTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.told = []
        self.station = Station(lambda kind, **f: self.told.append((kind, f)), folder.name)

    async def test_debug_only_reads_and_ends(self):
        await self.station.handle(dict(do="debug", on=True))
        self.assertIn("Connect the Pixhawk", self.told[-1][1]["text"])
        self.station.link, self.station.parameters = connected(values=VALUES)
        await self.station.handle(dict(do="debug", on=True))
        await asyncio.sleep(.1)
        self.assertEqual(self.told[-1][0], "debug")
        json.dumps(self.told[-1][1])
        await self.station.handle(dict(do="debug", on=False))
        self.assertIsNone(self.station.debug_task)
        self.assertLessEqual(set(self.station.link.sent), {"PARAM_REQUEST_READ", 401})

    async def test_a_full_card_ends_a_recording_by_hand_but_never_a_mission(self):
        stopped = []
        async def stop():
            stopped.append(1)
            self.station.recorder = None
        self.station.stop_vision, self.station.telemetry = stop, dict
        with mock.patch.object(flow_station.shutil, "disk_usage", lambda _: SimpleNamespace(free=1e9)):
            for mission, expected in ((SimpleNamespace(), 0), (None, 1)):
                self.station.recorder, self.station.mission = object(), mission
                job = asyncio.create_task(self.station.report())
                await asyncio.sleep(.1)
                job.cancel()
                await asyncio.gather(job, return_exceptions=True)
                self.assertEqual(len(stopped), expected)
        self.assertTrue(any(k == "error" and "almost full" in f["text"] for k, f in self.told))


class WordsTest(unittest.TestCase):
    def test_room(self):
        self.assertEqual(logic.room_words(21500, 600, 60), "22 GB free on the Pi, enough for about 33 more minutes.")
        self.assertEqual(logic.room_words(21500, None, 60), "22 GB free on the Pi.")
        self.assertEqual(logic.room_words(None, None, 0), "")
        self.assertIn("about 0 more", logic.room_words(1000, 600, 60))


class VideoTest(unittest.TestCase):
    def test_video_has_every_picture_at_the_right_speed(self):
        with TemporaryDirectory() as name:
            folder = Path(name) / "über 1"
            self.assertIsNone(make_video(folder))
            (folder / "frames").mkdir(parents=True)
            rows = []
            for i in range(20):
                cv2.imencode(".jpg", np.full((120, 160, 3), 10 * i, np.uint8))[1].tofile(folder / f"frames/{i}.jpg")
                rows.append(json.dumps(dict(image=f"frames/{i}.jpg", host_received_monotonic_ns=i * 100_000_000)))
            (folder / "frames/7.jpg").write_bytes(b"broken")
            (folder / "frames.jsonl").write_text("\n".join(rows) + '\n{"image": "fra')
            video = cv2.VideoCapture(str(make_video(folder)))
            self.assertEqual((video.get(cv2.CAP_PROP_FRAME_COUNT), round(video.get(cv2.CAP_PROP_FPS), 1)), (19, 10.))
            video.release()
            self.assertEqual([p.name for p in folder.glob("*.mp4")], ["video.mp4"])


@unittest.skipUnless(PySide6, "needs PySide6")
class PageTest(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from station_ui.debug_page import DebugPage
        self.app, self.sent = QApplication.instance() or QApplication([]), []
        self.page = DebugPage(lambda action, **f: self.sent.append((action, f)), lambda on: self.sent.append(("record", on)), lambda name: self.sent.append(("copy", name)))

    def show(self, state=dict(fc=True), connected=True, visible=True, **telemetry):
        self.page.refresh(connected, state, visible, telemetry, telemetry, True)

    def test_reads_only_while_shown(self):
        self.show(visible=False)
        self.assertEqual(self.sent, [])
        self.show()
        self.show()
        self.show(visible=False)
        self.assertEqual(self.sent, [("debug", dict(on=True)), ("debug", dict(on=False))])

    def test_motors_need_the_box_and_a_disarmed_drone(self):
        self.show()
        self.assertFalse(self.page.motor_buttons[1].isEnabled())
        self.page.props.setChecked(True)
        self.assertTrue(self.page.motor_buttons[1].isEnabled())
        self.show(armed=True)
        self.assertFalse(self.page.arm_button.isEnabled())
        self.show(visible=False)
        self.assertFalse(self.page.props.isChecked())

    def test_arming_from_the_button_to_the_end(self):
        self.show()
        self.page.props.setChecked(True)
        watcher, link = takeoff_debug.Watcher(VALUES), ready_link()
        link.put("GPS_RAW_INT", fix_type=1)
        self.page.on_event(dict(kind="debug", **watcher.update(link)))
        self.show()
        self.assertFalse(self.page.arm_button.isEnabled())
        self.assertIn("still stop arming", self.page.title.text())
        self.page.on_event(dict(kind="debug", **watcher.update(ready_link())))
        self.show()
        self.assertEqual(self.page.title.text(), "Ready to arm in Guided")
        self.page.arm_button.click()
        self.assertEqual(self.sent[-1], ("motor", dict(motor=None, arm=True, props_off=True)))
        self.assertTrue(self.page.go_button.isHidden())
        self.page.on_event(dict(kind="motor", stage="ready", token="abc", seconds=60))
        self.assertFalse(self.page.go_button.isHidden())
        self.page.go_button.click()
        self.page.go_button.click()
        self.assertEqual(self.sent[-1], ("motor_go", dict(token="abc")))
        self.assertEqual(sum(a == "motor_go" for a, _ in self.sent), 1)
        self.page.on_event(dict(kind="motor", stage="done", motor=None, arm=True, still_armed=False, motors_idled=4))
        self.assertIn("all four motors", self.page.motor_words.text())
        self.assertTrue(self.page.stop_button.isHidden() and self.page.arm_button.isEnabled())

    def test_recording_start_stop_copy(self):
        self.show({})
        self.page.record_button.click()
        self.show({})
        self.assertFalse(self.page.record_button.isEnabled())
        self.show(dict(recording=True, camera=True), recording_s=65, free_mb=20000)
        self.assertIn("1:05", self.page.record_words.text())
        self.assertIn("Without the Pixhawk", self.page.record_words.text())
        self.page.record_button.click()
        self.page.on_event(dict(kind="recorded", folder="20270102_1", summary=dict(frames=900)))
        self.show({})
        self.page.copy_button.click()
        self.show({})
        self.assertFalse(self.page.copy_button.isEnabled())
        self.assertEqual([s for s in self.sent if s[0] in ("record", "copy")], [("record", True), ("record", False), ("copy", "20270102_1")])

    def test_a_mission_recording_is_not_stopped_here(self):
        self.show(dict(fc=True, recording=True, mission=True))
        self.assertFalse(self.page.record_button.isEnabled())


if __name__ == "__main__":
    unittest.main()
