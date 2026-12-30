"""Check the flight mode settings: limits, saving, and that nothing changes on an armed drone."""
import asyncio
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from localnav import flight_modes as fm
from localnav.flow_station import Station

START = {n: float(max(s.low, min(s.high, 2))) / s.scale for n, s in fm.SETTINGS.items()} | dict(
    FLTMODE1=0., FLTMODE2=2., FLTMODE3=5., FLTMODE4=4., FLTMODE5=9., FLTMODE6=6., FLTMODE_CH=5.,
    **{f"RC{i}_OPTION": 0. for i in range(5, 13) if i != 7})     # RC7_OPTION is missing on purpose.


class FakePixhawk:
    """Answers settings messages like ArduCopter. `locked` settings are ignored when written."""
    system_id = component_id = 1

    def __init__(self, armed=False, locked=(), beating=True):
        self.values, self.armed, self.locked, self.beating = dict(START), armed, locked, beating
        self.latest, self.writes, self.lost, self.arm_after = {}, [], 0, None

    def fresh(self, name, age=.5):
        return dict(base_mode=128 if self.armed else 0, custom_mode=0) if name == "HEARTBEAT" and self.beating else None

    async def send(self, name, fields):
        key = fields["param_id"]
        if self.lost:
            self.lost -= 1
            return
        if name == "PARAM_SET" and key in self.values:
            self.writes.append((key, fields["param_value"]))
            if key not in self.locked:
                self.values[key] = fields["param_value"]
            if self.arm_after == len(self.writes):
                self.armed = True
        if key in self.values:
            message = dict(param_id=key, param_value=self.values[key], param_type=9)
            asyncio.get_running_loop().call_soon(self.parameters.receive, "PARAM_VALUE", message)

    def close(self):
        pass


class SavingTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.events = []
        self.station = Station(lambda kind, **f: self.events.append((kind, f)), self.folder.name)
        self.connect(FakePixhawk())

    def connect(self, link):
        self.link = self.station.link = link
        self.station.parameters = link.parameters = fm.Parameters(link)

    def last(self, kind):
        return next((f for k, f in reversed(self.events) if k == kind), None)

    async def save(self, changes, expected=None):
        self.events.clear()
        await self.station.handle(dict(do="save_mode_settings", changes=changes, expected=expected or {n: START.get(n) for n in changes}))
        return (self.last("error") or {}).get("text", "")

    async def test_reading_changes_nothing_and_survives_lost_messages(self):
        self.link.lost = 1
        await self.station.handle(dict(do="mode_settings"))
        values = self.last("mode_settings")["values"]
        self.assertEqual((values["LOIT_SPEED_MS"], values["RC7_OPTION"]), (2., None))
        self.assertEqual(self.link.writes, [])

    async def test_saving_writes_reads_back_and_keeps_the_old_values(self):
        self.assertEqual(await self.save(dict(LOIT_SPEED_MS=1.5, FLTMODE6=16)), "")
        self.assertEqual((self.link.values["LOIT_SPEED_MS"], self.link.values["FLTMODE6"]), (1.5, 16.))
        backup = next(Path(self.folder.name).glob("pixhawk_settings/*.json"))
        self.assertEqual(json.loads(backup.read_text())["before"], dict(LOIT_SPEED_MS=2., FLTMODE6=6.))

    async def test_an_armed_or_silent_drone_is_never_changed(self):
        for link, words in ((FakePixhawk(armed=True), "armed"), (FakePixhawk(beating=False), "heartbeat")):
            self.connect(link)
            self.assertIn(words, await self.save(dict(LOIT_SPEED_MS=1.5)))
            self.assertEqual(link.writes, [])

    async def test_arming_part_way_stops_the_rest(self):
        self.link.arm_after = 1
        self.assertIn("1 of 2", await self.save(dict(LOIT_SPEED_MS=1.5, WP_SPD=1.)))
        self.assertEqual(self.link.writes, [("LOIT_SPEED_MS", 1.5)])
        self.assertEqual(self.last("mode_saved")["saved"], dict(LOIT_SPEED_MS=1.5))

    async def test_only_listed_settings_inside_their_limits(self):
        for changes in (dict(ARMING_SKIPCHK=1), dict(FLTMODE_CH=7), dict(LOIT_SPEED_MS=50), dict(LOIT_SPEED_MS=float("nan")),
                        dict(LOIT_SPEED_MS=True), dict(LOIT_SPEED_MS="2"), dict(FLTMODE1=3), dict(LOIT_SPEED_MS=1.5, FS_THR_ENABLE=0)):
            self.assertTrue(await self.save(changes), changes)
        self.assertEqual(self.link.writes, [])

    async def test_a_value_changed_elsewhere_is_not_overwritten(self):
        self.assertIn("meantime", await self.save(dict(LOIT_SPEED_MS=1.5), dict(LOIT_SPEED_MS=9.)))
        self.assertEqual(self.link.writes, [])

    async def test_the_pilot_keeps_a_mode_to_fly_by_hand(self):
        self.assertIn("take over", await self.save(dict(FLTMODE1=4)))
        self.assertEqual(self.link.writes, [])

    async def test_a_setting_that_does_not_stick_is_reported(self):
        self.connect(FakePixhawk(locked=("WP_SPD",)))
        self.assertIn("not saved", await self.save(dict(WP_SPD=1.)))


class WordsTest(unittest.TestCase):
    def test_every_mode_only_names_known_settings(self):
        for mode in fm.MODES.values():
            self.assertLessEqual(set(mode.settings), set(fm.SETTINGS), mode.name)

    def test_switch_positions(self):
        self.assertEqual([fm.switch_position(v) for v in (1000, 1300, 1425, 1555, 1685, 2000)], [1, 2, 3, 4, 5, 6])
        self.assertEqual([fm.switch_position(v) for v in (None, 0, 65535)], [None] * 3)

    def test_special_zero(self):
        self.assertIsNone(fm.problem("RTL_SPEED_MS", 0))
        self.assertIsNotNone(fm.problem("WP_SPD", 0))
        self.assertIsNotNone(fm.problem("RTL_SPEED_MS", .1))
        self.assertIsNone(fm.problem("RTL_LOIT_TIME", 60000))


try:
    import PySide6
except ImportError:
    PySide6 = None


@unittest.skipUnless(PySide6, "needs PySide6")
class PageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/station"))
        from PySide6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        from station_ui.modes import ModesPage
        self.sent = []
        self.page = ModesPage(lambda action, **fields: self.sent.append((action, fields)))
        self.page.update_state(True, False, False, 3, True)
        self.assertEqual(self.sent, [("mode_settings", {})])
        self.page.set_values(dict(START, LOIT_SPEED_MS=20., WP_SPD=1.2345))

    def test_showing_values_never_makes_a_change(self):
        for name in fm.MODES:
            self.page.choose(name)
        self.assertEqual(self.page.edits, {})
        self.assertEqual(self.page.rows["LOIT_SPEED_MS"].box.value(), 20.)     # Shown as it is, though above the limit.

    def test_a_three_position_switch_shows_three_positions(self):
        self.page.seen = set(fm.THREE)
        self.page.update_state(True, False, False, 4, False)
        shown = lambda: [n for n, box in self.page.switches.items() if not box.isHidden()]
        self.assertEqual(shown(), ["FLTMODE1", "FLTMODE4", "FLTMODE6"])
        self.page.update_state(True, False, False, 2, False)     # The switch lands somewhere unexpected.
        self.assertEqual(shown(), ["FLTMODE1", "FLTMODE2", "FLTMODE4", "FLTMODE6"])

    def test_an_edit_can_be_taken_back(self):
        box = self.page.rows["LOIT_SPEED_MS"].box
        box.setValue(1.5)
        self.assertEqual(self.page.edits, dict(LOIT_SPEED_MS=1.5))
        self.assertTrue(self.page.save_button.isEnabled())
        box.setValue(20.)
        self.assertEqual(self.page.edits, {})
        box.setValue(15.)
        self.assertFalse(self.page.save_button.isEnabled())

    def test_special_zero_skips_values_that_are_not_allowed(self):
        self.page.set_values(dict(START, RTL_SPEED_MS=0.))
        box = self.page.rows["RTL_SPEED_MS"].box
        box.stepUp()
        self.assertEqual(self.page.edits, dict(RTL_SPEED_MS=.3))
        box.stepDown()
        self.assertEqual((box.value(), self.page.edits), (0., {}))

    def test_my_defaults_are_kept_and_can_be_put_back(self):
        from station_ui.modes import ModesPage
        with TemporaryDirectory() as folder:
            store = Path(folder) / "app/defaults.json"
            page = ModesPage(lambda *a, **k: None, store)
            page.update_state(True, False, False, 1, False)
            page.set_values(dict(START))
            page.keep()
            page = ModesPage(lambda *a, **k: None, store)          # The app is opened again another day.
            page.update_state(True, False, False, 1, False)
            page.set_values(dict(START, WP_SPD=5., FLTMODE1=20.))
            self.assertIn("Different now", page.default_words.text())
            page.restore()
            self.assertEqual(page.edits, dict(WP_SPD=START["WP_SPD"], FLTMODE1=0.))

    def test_nothing_can_be_saved_while_armed(self):
        self.page.rows["LOIT_SPEED_MS"].box.setValue(1.5)
        self.page.update_state(True, True, False, 3, True)
        self.assertFalse(self.page.save_button.isEnabled() or self.page.use.isEnabled())


if __name__ == "__main__":
    unittest.main()
