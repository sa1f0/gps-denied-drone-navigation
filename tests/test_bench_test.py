"""The Pixhawk bench test: its verdict, its files, the Pi's part, and the button in the app."""
import asyncio
from datetime import datetime
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools/station"), str(ROOT), str(ROOT / "tests")]
from localnav import quick_check
from localnav.flow_station import Emitter, Station
from station_ui import bench_report
from test_quick_check import GOOD, connected
try:
    import PySide6
except ImportError:
    PySide6 = None


def row(group, name, level, detail="", fix=""):
    return dict(group=group, name=name, level=level, detail=detail, fix=fix)


ROWS = [row("Sensors", "Compass", "good", "Working"), row("Camera", "Camera", "warn", "Off")]
MOVED = [dict(name="Tilt it to the right", ok=True, detail="+20°")]


class ReportTest(unittest.TestCase):
    def test_indoors_without_gps_is_not_a_fault_and_not_a_pass(self):
        rows = ROWS + [row("GPS", "Reception", "bad"), row("Pixhawk's own checks", "GPS 1: Bad fix", "bad")]
        title, words, level = bench_report.verdict(rows, MOVED)
        self.assertEqual(level, "good")
        self.assertIn("2 more need open sky", words)
        self.assertEqual(len(bench_report.sort_rows(rows)[1]), 2)

    def test_real_faults_and_missing_parts_show(self):
        for bad in (row("Pixhawk's own checks", "Compass not calibrated", "bad"), row("Sensors", "GPS receiver", "bad"), row("Pixhawk", "Connection", "bad")):
            self.assertEqual(bench_report.verdict(ROWS + [bad], MOVED)[::2], ("1 problem to fix", "bad"))
        self.assertEqual(bench_report.verdict(ROWS, [])[2], "warn")
        _, words, level = bench_report.verdict(ROWS, MOVED + [dict(name="Lift it", ok=False, detail="")])
        self.assertEqual((level, "Lift it" in words), ("warn", True))
        self.assertEqual(bench_report.verdict(ROWS + [row("At rest", "Level", "none")], MOVED)[2], "warn")

    def test_files(self):
        with TemporaryDirectory() as folder:
            result = dict(rows=ROWS + [row("Pixhawk's own checks", "<b>odd</b>", "bad")], changed=[("WP_SPD", 5., None)])
            path = bench_report.save(Path(folder) / "new", result, MOVED, {"B": .1, "A": 3.}, datetime(2027, 1, 2, 10))
            text = path.read_text(encoding="utf-8")
            self.assertIn("&lt;b&gt;odd", text)
            self.assertIn("WP_SPD: 5 → missing", text)
            self.assertEqual(path.with_suffix(".param").read_text(), "A,3\nB,0.1\n")
            none = bench_report.save(folder, result, [], {}, datetime(2027, 1, 2, 11))
            self.assertFalse(none.with_suffix(".param").exists())
            self.assertIn("could not be read", none.read_text(encoding="utf-8"))


class PiTest(unittest.IsolatedAsyncioTestCase):
    async def test_settings_are_sent_only_after_a_check_and_nothing_is_written(self):
        with TemporaryDirectory() as folder:
            told = []
            station = Station(lambda kind, **f: told.append((kind, f)), folder)
            await station.handle(dict(do="bench_settings"))
            self.assertEqual((told[-1][0], told[-1][1]["action"]), ("error", "bench_settings"))
            station.link, station.parameters = connected()
            station.all_values = dict(GOOD)
            await station.handle(dict(do="hands_on", on=True))
            await asyncio.sleep(.15)
            await station.handle(dict(do="bench_settings"))
            self.assertEqual(next(f for k, f in told if k == "bench_settings")["values"], GOOD)
            self.assertIsNone(station.hands_task)
            self.assertEqual(station.link.sent, [])


@unittest.skipUnless(PySide6, "needs PySide6")
class ButtonTest(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from station_ui.check_page import CheckPage
        self.app = QApplication.instance() or QApplication([])
        self.sent, folder = [], TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.page = CheckPage(lambda action, **f: self.sent.append(action), dict, self.folder)
        self.page.ask_ready = lambda: True
        self.result = dict(kind="check", rows=ROWS, counts=dict(good=1, warn=1, bad=0, none=0), seconds=4., settings_read=2, changed=None, good_saved=None)

    def reports(self):
        return list(self.folder.glob("*.html"))

    def begin(self):
        self.page.toggle_bench()
        self.page.refresh(True, dict(fc=True))
        self.page.on_event(self.result)

    def test_the_whole_way_with_an_unconnected_pixhawk(self):
        self.page.refresh(True, {})
        self.page.toggle_bench()
        self.assertEqual(self.sent, ["devices"])
        self.page.on_devices(["pixhawk"])
        self.page.refresh(True, {})
        self.assertEqual(self.sent, ["devices"])
        self.page.refresh(True, dict(fc=True))
        self.page.refresh(True, dict(fc=True))
        self.page.on_event(self.result)
        self.assertEqual(self.sent, ["devices", "check", "hands_on"])
        for _ in range(2):
            self.page.on_event(dict(kind="hands_on", rows=MOVED, finished=True))
        self.assertEqual(self.sent, ["devices", "check", "hands_on", "bench_settings"])
        self.page.on_event(dict(kind="bench_settings", values={"A": 1., "B": 2.}))
        self.assertEqual(len(self.reports()), 1)
        self.assertEqual(len(list(self.folder.glob("*.param"))), 1)
        self.assertIsNone(self.page.bench)

    def test_finishing_early_says_what_is_missing(self):
        self.page.refresh(True, dict(fc=True))
        self.begin()
        self.page.on_event(dict(kind="hands_on", rows=[dict(name="Lift it", ok=False, detail="")], finished=False))
        self.page.toggle_bench()
        self.page.on_event(dict(kind="bench_settings", values={"A": 1.}))
        self.assertIn("Movements not done: Lift it", self.reports()[0].read_text(encoding="utf-8"))

    def test_no_pixhawk_no_report(self):
        self.page.refresh(True, {})
        self.page.toggle_bench()
        self.page.on_devices([])
        self.assertIsNone(self.page.bench)
        self.page.refresh(True, {})
        self.assertIn("USB cable", self.page.words.text())
        self.assertEqual(self.reports(), [])

    def test_failures_end_it_and_an_old_report_is_not_reused(self):
        self.page.refresh(True, dict(fc=True))
        self.begin()
        self.page.on_event(dict(kind="hands_on", rows=MOVED, finished=False))
        self.page.forget()                              # The Pi left.
        self.assertIsNone(self.page.bench)
        self.begin()
        self.assertEqual(self.page.hands, [])
        self.page.failed("hands_on", "The drone is armed.")
        self.assertIsNone(self.page.bench)
        self.page.refresh(True, dict(fc=True))
        self.assertIn("armed", self.page.words.text())
        self.assertEqual(self.reports(), [])

    def test_unread_settings_still_give_a_report(self):
        self.page.refresh(True, dict(fc=True))
        self.result["settings_read"] = 0
        self.begin()
        self.assertEqual(len(self.reports()), 1)
        self.assertEqual(list(self.folder.glob("*.param")), [])

    def test_the_demo_saves_nothing(self):
        self.page.folder = None
        self.page.refresh(True, dict(fc=True))
        self.begin()
        self.page.on_event(dict(kind="hands_on", rows=MOVED, finished=True))
        self.page.on_event(dict(kind="bench_settings", values={"A": 1.}))
        self.assertEqual(self.reports(), [])

    def test_a_state_that_arrives_at_once_starts_only_one_check(self):
        def send(action, **_):
            self.sent.append(action)
            if len(self.sent) < 9:
                self.page.refresh(True, dict(fc=True))
        self.page.send = send
        self.page.refresh(True, dict(fc=True))
        self.page.toggle_bench()
        self.assertEqual(self.sent, ["check"])

    def test_saying_no_to_the_question_does_nothing(self):
        self.page.ask_ready = lambda: False
        self.page.refresh(True, dict(fc=True))
        self.page.toggle_bench()
        self.assertEqual((self.sent, self.page.bench), ([], None))


@unittest.skipUnless(PySide6, "needs PySide6")
class WholeWayTest(unittest.IsolatedAsyncioTestCase):
    async def test_button_pi_program_and_files_together(self):
        """Every message goes through JSON, as over Wi-Fi. Only the Pixhawk is made up."""
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from station_ui.check_page import CheckPage
        app, sent, lines = QApplication.instance() or QApplication([]), [], []
        watch = quick_check.watch
        with TemporaryDirectory() as folder, mock.patch.object(quick_check, "watch", lambda link: watch(link, 1.)), mock.patch.object(quick_check, "power_state", lambda: 0):
            emit = Emitter(lines.append)
            self.addCleanup(emit.close)
            station = Station(emit, Path(folder) / "pi")
            station.link, station.parameters = connected()
            page = CheckPage(lambda action, **f: sent.append(json.dumps(dict(do=action, **f))), dict, Path(folder) / "laptop")
            page.ask_ready = lambda: True
            page.refresh(True, dict(fc=True))
            page.toggle_bench()
            end, early = time.monotonic() + 20, False
            while page.bench and time.monotonic() < end:
                station.link.put("ATTITUDE")
                while sent:
                    asyncio.create_task(station.handle(json.loads(sent.pop(0))))
                while lines:
                    event = json.loads(lines.pop(0))
                    if event["kind"] in ("check", "hands_on", "bench_settings"):
                        page.on_event(event)
                if page.bench == "moving" and page.hands and not early:
                    early = True
                    page.toggle_bench()
                await asyncio.sleep(.02)
            self.assertIsNone(page.bench)
            self.assertIn("Movements not done", page.saved.read_text(encoding="utf-8"))
            saved = dict(line.split(",") for line in page.saved.with_suffix(".param").read_text().splitlines())
            self.assertEqual({n: float(v) for n, v in saved.items()}, {n: float(v) for n, v in GOOD.items()})
            self.assertLessEqual(set(station.link.sent), {"PARAM_REQUEST_LIST", "PARAM_REQUEST_READ", 401, 512})
        del app


if __name__ == "__main__":
    unittest.main()
