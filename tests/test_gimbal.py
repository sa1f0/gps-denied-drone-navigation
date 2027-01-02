"""The two-servo gimbal: its settings must keep the camera straight down when the drone leans either way."""
import math
from tempfile import TemporaryDirectory
import unittest

from localnav import gimbal
from localnav.flow_pipeline import FlowPipeline, PipelineConfig, recorded_mounting
from localnav.flow_runtime import Recorder
from localnav.flow_station import Station

STOCK = {n: 0. for n in gimbal.READ} | {f"SERVO{i}_FUNCTION": 32. + i for i in range(1, 5)}
STOCK |= {f"SERVO{i}_{end}": value for i in range(1, 17) for end, value in (("MIN", 1100.), ("MAX", 1900.))}
STOCK |= dict(MNT1_ROLL_MIN=-30., MNT1_ROLL_MAX=30., MNT1_PITCH_MIN=-90., MNT1_PITCH_MAX=20., MNT1_DEFLT_MODE=3.)


def pwm(values, axis, lean_deg):
    """What ArduPilot sends to the servo, from AP_Mount_Servo.cpp and SRV_Channels::move_servo."""
    a, output = gimbal.AXES[axis], gimbal.find(values, axis)
    low, high = values[f"{a.angle}_MIN"], values[f"{a.angle}_MAX"]
    share = min(1, max(0, ((low + high) / 2 - lean_deg - low) / (high - low)))
    share = 1 - share if values[f"SERVO{output}_REVERSED"] else share
    low, high = values[f"SERVO{output}_MIN"], values[f"SERVO{output}_MAX"]
    return low + share * (high - low)


class GimbalTest(unittest.TestCase):
    def test_it_corrects_both_ways_from_straight_down(self):
        values = STOCK | gimbal.first_settings(STOCK, 9, 10)
        for axis in gimbal.AXES:
            level = pwm(values, axis, 0)
            self.assertAlmostEqual(level, 1500)
            for lean in (-20, 20):
                self.assertAlmostEqual(abs(pwm(values, axis, lean) - level), 20 * gimbal.US_PER_DEGREE, delta=1)
        self.assertEqual((values["MNT1_PITCH_MIN"] + values["MNT1_PITCH_MAX"]) / 2, -90)

    def test_levelling_moves_the_middle_and_nothing_else(self):
        values = STOCK | gimbal.first_settings(STOCK, 9, 10)
        before = gimbal.look(values)["axes"]["pitch"]
        values |= gimbal.turn(values, "pitch", middle=1534, per_degree=before["per_degree"], reverse=True)
        after = gimbal.look(values)["axes"]
        self.assertEqual((after["pitch"]["middle"], after["pitch"]["reverse"]), (1534, True))
        self.assertAlmostEqual(after["pitch"]["per_degree"], before["per_degree"], delta=.02)
        self.assertEqual(after["roll"]["middle"], 1500)
        self.assertAlmostEqual(pwm(values, "pitch", 0), 1534)

    def test_a_gimbal_that_was_already_set_up_keeps_its_position(self):
        values = STOCK | dict(SERVO9_FUNCTION=8., SERVO10_FUNCTION=7., SERVO10_MIN=1000., SERVO10_MAX=2100., MNT1_TYPE=1.)
        self.assertFalse(gimbal.look(values)["ready"])       # It can't lean past straight down.
        down = 1000.                                         # -90 degrees is the end of its range.
        values |= gimbal.first_settings(values, 9, 10)
        self.assertTrue(gimbal.look(values)["ready"])
        self.assertAlmostEqual(pwm(values, "pitch", 0), down, delta=1)

    def test_motors_and_their_neighbours_are_never_used(self):
        self.assertEqual(gimbal.free_outputs(STOCK), [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
        motors = STOCK | {f"SERVO{i}_FUNCTION": 0. for i in range(1, 5)} | {f"SERVO{i}_FUNCTION": 24. + i for i in range(9, 11)}
        self.assertEqual(gimbal.free_outputs(motors), [1, 2, 3, 4, 5, 6, 7, 8, 13, 14, 15, 16])
        for wrong in ((1, 9), (9, 9), (9, 99)):
            with self.assertRaises(ValueError):
                gimbal.first_settings(STOCK, *wrong)

    def test_a_servo_is_never_sent_out_of_its_range(self):
        values = STOCK | gimbal.first_settings(STOCK, 9, 10)
        for middle, per_degree in ((700, 10), (1500, 40), (float("nan"), 10)):
            with self.assertRaises(ValueError):
                gimbal.turn(values, "roll", middle, per_degree, False)

    def test_vision_takes_a_gimbal_as_level(self):
        for stabilised, tilt in ((False, .2), (True, 0.)):
            pipeline = FlowPipeline(PipelineConfig(stabilised=stabilised))
            for t in (0., .1):
                pipeline.receive("ATTITUDE", dict(roll=0., pitch=.2, yaw=1., time_boot_ms=t * 1000), t)
            self.assertAlmostEqual(abs(pipeline.orientation(.05).rotation[2, 2]), float(math.cos(tilt)), places=4)


class RecordingTest(unittest.TestCase):
    def test_a_recording_remembers_how_the_camera_was_mounted(self):
        with TemporaryDirectory() as folder:
            self.assertEqual(recorded_mounting(folder), {})
            Recorder(folder + "/new", 0., dict(settings=dict(vision=dict(camera_yaw_deg=180., stabilised=True, slam=True)))).close()
            self.assertEqual(recorded_mounting(folder + "/new"), dict(camera_yaw_deg=180., stabilised=True))


class Settings:
    def __init__(self, values):
        self.values, self.types = dict(values), dict.fromkeys(values, 9)

    async def read(self, names):
        return {n: self.values.get(n) for n in names}

    async def write(self, name, value):
        self.values[name] = float(value)
        return value


class Pixhawk:
    def __init__(self, armed=False):
        self.armed, self.latest, self.commands = armed, {}, []

    def fresh(self, name, age=.5):
        return dict(base_mode=128 if self.armed else 0) if name == "HEARTBEAT" else None

    async def command(self, number, params=None, timeout=None):
        self.commands.append((number, params))

    def close(self):
        pass


class StationGimbalTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.events = []
        self.station = Station(lambda kind, **f: self.events.append((kind, f)), folder.name)
        self.station.link, self.station.parameters = Pixhawk(), Settings(STOCK)
        self.restarted = []

        async def restart():
            self.restarted.append(1)
        self.station.restart_pixhawk = restart

    def last(self, kind):
        return next(f for k, f in reversed(self.events) if k == kind)

    async def test_setting_up_then_levelling(self):
        await self.station.handle(dict(do="gimbal"))
        self.assertFalse(self.last("gimbal")["ready"])
        await self.station.handle(dict(do="gimbal_setup", roll=9, pitch=10))
        self.assertTrue(self.last("gimbal")["ready"])
        self.assertEqual(len(self.restarted), 1)
        self.assertEqual(len(list(self.station.output.glob("pixhawk_settings/*.json"))), 1)
        await self.station.handle(dict(do="gimbal_turn", axis="roll", middle=1520, per_degree=10, reverse=False))
        self.assertEqual(self.station.parameters.values["SERVO9_MIN"], 1220)
        self.assertEqual(self.last("gimbal")["axes"]["roll"]["middle"], 1520)
        self.assertEqual(len(self.restarted), 1)             # Levelling needs no restart.

    async def test_nothing_moves_on_an_armed_drone(self):
        self.station.link.armed = True
        for request in (dict(do="gimbal_setup", roll=9, pitch=10), dict(do="gimbal_turn", axis="roll", middle=1520, per_degree=10, reverse=False)):
            await self.station.handle(request)
            self.assertIn("armed", self.last("error")["text"])
        self.assertEqual(self.station.parameters.values, STOCK)


if __name__ == "__main__":
    unittest.main()
