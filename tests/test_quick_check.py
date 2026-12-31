"""The one-button check, against a made-up Pixhawk."""
import asyncio
import math
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from localnav import flight_modes, quick_check
from localnav.flow_runtime import QUALITY_MIN, VISION_PARAMETERS
from localnav.flow_station import Station
from localnav.x500_preflight import EKF_REQUIRED, X500_EKF

GOOD = {**VISION_PARAMETERS, **X500_EKF, "VISO_QUAL_MIN": QUALITY_MIN, "VISO_POS_X": 0., "VISO_POS_Y": 0., "VISO_POS_Z": 0., "ARMING_SKIPCHK": 0, "FS_THR_ENABLE": 1,
        "FS_EKF_ACTION": 1, "INS_ACCOFFS_X": .1, "COMPASS_OFS_X": 20., "STKT_VERSION": 2, "FLTMODE_CH": 5, "FLTMODE1": 2, "FLTMODE4": 5, "FLTMODE6": 4,
        "STAT_RUNTIME": 100., **{f"RCMAP_{f}": i for i, f in enumerate(("ROLL", "PITCH", "THROTTLE", "YAW"), 1)},
        **{f"RC{i}_{part}": v for i in range(1, 5) for part, v in (("MIN", 1000), ("TRIM", 1500), ("MAX", 2000), ("REVERSED", 0))},
        **{f"EXTRA_{i}": float(i) for i in range(300)}}


class FakeLink:
    """Answers like a Pixhawk. `loss` is the share of settings that get lost on the way."""
    system_id = component_id = 1

    def __init__(self, values=None, loss=0.):
        self.values, self.loss, self.latest, self.status_text, self.sent, self.random = dict(values or GOOD), loss, {}, [], [], random.Random(3)
        self.receive, self.prearm = lambda *_: None, []
        everything = 0xFFFFFFF | 1 << 28
        self.put("HEARTBEAT", custom_mode=2, base_mode=0, autopilot=3, system_status=3)
        self.put("SYS_STATUS", onboard_control_sensors_present=everything, onboard_control_sensors_health=everything, voltage_battery=65535)
        self.put("ATTITUDE", roll=.01, pitch=.01, yaw=1.)
        self.put("LOCAL_POSITION_NED", x=0., y=0., z=0., vx=0., vy=0., vz=0.)
        self.put("GPS_RAW_INT", fix_type=3, satellites_visible=15, eph=80)
        self.put("EKF_STATUS_REPORT", flags=EKF_REQUIRED)
        self.put("DISTANCE_SENSOR", orientation=25, signal_quality=100, min_distance=5, max_distance=1200, current_distance=20)
        self.put("RC_CHANNELS", chancount=8, chan1_raw=1500, chan2_raw=1500, chan3_raw=1000, chan4_raw=1500, chan5_raw=1000)
        self.put("AUTOPILOT_VERSION", flight_sw_version=4 << 24 | 7 << 16 | 3 << 8 | 255, flight_custom_version=list(b"d9c5097c"))

    def put(self, name, **fields):
        self.latest[name] = (time.monotonic(), dict((self.latest.get(name) or (0, {}))[1], **fields))

    def fresh(self, name, _age=1.):
        return self.latest[name][1] if name in self.latest else None

    async def command(self, number, *_, **__):
        self.sent.append(number)
        if number == 401:
            self.status_text += self.prearm

    async def send(self, name, fields):
        self.sent.append(name)
        names = sorted(self.values)
        wanted = range(len(names)) if name == "PARAM_REQUEST_LIST" else [fields["param_index"]] if fields["param_index"] >= 0 else [names.index(fields["param_id"])]
        for i in wanted:
            if self.random.random() >= self.loss:
                self.receive("PARAM_VALUE", dict(param_id=names[i], param_value=self.values[names[i]], param_type=9, param_index=i, param_count=len(names)))

    def close(self):
        pass


def connected(**options):
    link = FakeLink(**options)
    parameters = flight_modes.Parameters(link)
    link.receive = parameters.receive
    return link, parameters


async def check(link, parameters, output):
    async def beat():
        while True:
            link.put("ATTITUDE")
            await asyncio.sleep(.02)
    beating = asyncio.create_task(beat())
    try:
        return await quick_check.run_check(link, parameters, Path(output), camera=lambda: None, temperature=lambda: 50.)
    finally:
        beating.cancel()


def levels(result):
    return {r["name"]: r["level"] for r in result["rows"]}


class QuickCheckTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        watch = quick_check.watch
        for name, value in (("watch", lambda link: watch(link, 1.5)), ("power_state", lambda: 0)):
            patch = mock.patch.object(quick_check, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    async def test_all_settings_arrive_even_when_a_third_gets_lost(self):
        for loss in (0., .33):
            link, parameters = connected(loss=loss)
            self.assertEqual(await parameters.read_all(), GOOD)
            self.assertIsNone(parameters.listing)

    async def test_half_a_list_is_never_used(self):
        link, parameters = connected(loss=1.)
        self.assertEqual(await parameters.read_all(timeout=1.), {})

    async def test_a_good_drone(self):
        link, parameters = connected()
        with TemporaryDirectory() as folder:
            result, values = await check(link, parameters, folder)
            self.assertEqual([r["name"] for r in result["rows"] if r["level"] == "bad"], [])
            self.assertEqual({n for n, l in levels(result).items() if l in ("warn", "none")}, {"Camera", "Same as your saved good state"})
            for patch, commit, level in ((3, b"d9c5097c", "good"), (3, b"12345678", "warn"), (2, b"fb773567", "bad"), (0, b"12345678", "bad"), (4, b"12345678", "warn")):
                link.put("AUTOPILOT_VERSION", flight_sw_version=4 << 24 | 7 << 16 | patch << 8 | 255, flight_custom_version=list(commit))
                found = {r["name"]: r["level"] for r in quick_check.pixhawk_rows(link, dict(gap_s=.1, range_m=None, prearm=[]))}
                self.assertEqual(found["Firmware"], level, (patch, commit))
            self.assertLess(result["seconds"], 5)
            quick_check.save_good(Path(folder), values, "4.7.3")
            link.values |= {"STAT_RUNTIME": 900., "EXTRA_7": 8.}
            del link.values["EXTRA_9"]
            result, _ = await check(link, parameters, folder)
            self.assertEqual(result["changed"], [("EXTRA_7", 7., 8.), ("EXTRA_9", 9., None)])
            quick_check.save_good(Path(folder), values, "4.7.3")
            self.assertEqual(len(list((Path(folder) / "pixhawk_settings").iterdir())), 2)
        # Only questions were sent. Nothing that arms, moves or writes.
        self.assertLessEqual(set(link.sent), {"PARAM_REQUEST_LIST", "PARAM_REQUEST_READ", 401, 512})

    async def test_every_fault_is_found(self):
        def fault(name, level="bad", values=None, message=None, prearm=(), **fields):
            return name, level, values or {}, message, fields, prearm
        healthy = 0xFFFFFFF | 1 << 28
        faults = [fault("Compass", message="SYS_STATUS", onboard_control_sensors_health=healthy & ~4), fault("Signal", message="SYS_STATUS", onboard_control_sensors_health=healthy & ~(1 << 16)),
                  fault("Reception", message="GPS_RAW_INT", fix_type=1), fault("Reception", "warn", message="GPS_RAW_INT", satellites_visible=6), fault("Position estimate", message="EKF_STATUS_REPORT", flags=EKF_REQUIRED | 1024),
                  fault("Calibration", values={"RC2_MAX": 1100}), fault("Sticks at rest", "warn", message="RC_CHANNELS", chan3_raw=1500), fault("Mode switch", values={"FLTMODE1": 4, "FLTMODE4": 9, "FLTMODE6": 6}),
                  fault("Frame and GPS", values={"EK3_SRC1_POSXY": 6}), fault("Checks before arming", values={"ARMING_SKIPCHK": 4}), fault("Lost transmitter", values={"FS_THR_ENABLE": 0}),
                  fault("Lost position", values={"FS_EKF_ACTION": 0}), fault("Sensor calibrations", values={"COMPASS_OFS_X": 0.}), fault("Flying on vision", "warn", values={"VISO_POS_X": .1}),
                  fault("Level", "warn", message="ATTITUDE", roll=.2), fault("Height sensor", "warn", message="DISTANCE_SENSOR", current_distance=0),
                  fault("Compass not calibrated", prearm=["PreArm: Compass not calibrated"])]

        async def one(name, level, values, message, fields, prearm):
            link, parameters = connected(values=GOOD | values)
            link.prearm = list(prearm)
            if message:
                link.put(message, **fields)
            with TemporaryDirectory() as folder:
                return name, level, levels((await check(link, parameters, folder))[0]).get(name)
        for start in range(0, len(faults), 5):      # Few at a time, so that a busy computer still sees enough samples.
            for name, level, found in await asyncio.gather(*(one(*f) for f in faults[start:start + 5])):
                self.assertEqual(found, level, name)

    async def test_movement_during_the_check_is_noticed(self):
        link, parameters = connected()

        async def push():
            await asyncio.sleep(.4)
            link.put("ATTITUDE", yaw=1.1)
        with TemporaryDirectory() as folder:
            (result, _), _ = await asyncio.gather(check(link, parameters, folder), push())
        self.assertEqual(levels(result)["Angles steady"], "bad")

    async def test_without_a_pixhawk_only_the_rest_is_checked(self):
        with TemporaryDirectory() as folder:
            result, values = await check_nothing(folder)
        self.assertEqual((levels(result)["Connection"], values), ("bad", {}))

    async def test_station_refuses_in_the_air_and_saves_only_what_it_read(self):
        with TemporaryDirectory() as folder:
            told = []
            station = Station(lambda kind, **f: told.append((kind, f)), folder)
            await station.handle(dict(do="save_good"))
            self.assertIn("Run the check first", told[0][1]["text"])
            station.link, station.parameters = connected()
            station.link.put("HEARTBEAT", base_mode=128)
            await station.handle(dict(do="check"))
            self.assertIn("armed", told[-1][1]["text"])
            self.assertEqual(station.link.sent, [])


async def check_nothing(folder):
    return await quick_check.run_check(None, None, Path(folder), camera=lambda: None)


class CameraRowsTest(unittest.TestCase):
    def test_noise_in_the_dark_is_not_detail(self):
        camera = dict(error=None, rate_hz=20., wanted_hz=20., points=360, brightness=.7, lens_position=.67, calibrated=True)
        found = lambda **change: {r["name"]: (r["level"], r["detail"]) for r in quick_check.camera_rows(camera | change)}
        self.assertEqual(found()["Detail in the picture"], ("warn", "Too dark"))
        self.assertEqual({level for level, _ in found(brightness=110.).values()}, {"good"})
        self.assertEqual(found(rate_hz=5., brightness=110.)["Pictures"][0], "bad")


class HandsOnTest(unittest.TestCase):
    def setUp(self):
        self.link, self.hands = FakeLink(), quick_check.HandsOn(GOOD)

    def state(self):
        rows, finished = self.hands.update(self.link)
        return {r["name"]: r["ok"] for r in rows}, finished

    def test_nothing_is_ticked_at_rest(self):
        for _ in range(20):
            found, finished = self.state()
        self.assertFalse(any(found.values()) or finished)

    def test_a_full_round(self):
        names = ["chan1_raw", "chan2_raw", "chan4_raw", "chan3_raw"]
        for channel in names:
            for pwm in (1000, 1500, 2000):
                self.link.put("RC_CHANNELS", **{channel: pwm})
                self.state()
        for pwm in (1000, 1500, 2000):
            self.link.put("RC_CHANNELS", chan5_raw=pwm)
            self.state()
        self.link.put("ATTITUDE", roll=.4)
        self.state()
        self.link.put("ATTITUDE", roll=0., pitch=-.4)
        self.assertFalse(self.state()[0]["Turn it to the right, kept level"])
        for step in range(12):
            self.link.put("ATTITUDE", pitch=0., yaw=math.remainder(3 + .1 * step, 2 * math.pi))
            self.state()
        for lift in (0, 20, 50):
            self.link.put("DISTANCE_SENSOR", current_distance=20 + lift)
            self.link.put("LOCAL_POSITION_NED", z=-lift / 100)
            found, finished = self.state()
        self.assertTrue(finished, found)

    def test_wrong_directions_and_a_barometer_that_disagrees_are_not_ticked(self):
        self.link.put("ATTITUDE", roll=-.4, pitch=.4)
        self.state()
        self.link.put("ATTITUDE", roll=0., pitch=0.)
        self.state()
        self.link.put("DISTANCE_SENSOR", current_distance=80)
        found, _ = self.state()
        self.assertFalse(any(found.values()), found)


if __name__ == "__main__":
    unittest.main()
