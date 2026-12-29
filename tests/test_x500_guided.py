import asyncio
import csv
import io
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from localnav import x500_guided as guided
from localnav.guided_camera import load_ok


class Vehicle:
    def __init__(self):
        self.base = 0
        self.mode = guided.GUIDED
        self.height = 0
        self.north, self.east = 10, -2
        self.commands = []
        self.setpoints = []
        self.takeover_after_send = False

    def fresh(self, name, _age):
        return {
            "HEARTBEAT": dict(base_mode=self.base, custom_mode=self.mode, autopilot=3, type=2, system_status=4),
            "GPS_RAW_INT": dict(fix_type=3, eph=84, satellites_visible=17),
            "EKF_STATUS_REPORT": dict(flags=guided.snapshot.__globals__["EKF_REQUIRED"]),
            "SYS_STATUS": dict(onboard_control_sensors_health=1 << 28),
            "LOCAL_POSITION_NED": dict(x=self.north, y=self.east, z=0.3-self.height, vx=0, vy=0, vz=0),
            "GLOBAL_POSITION_INT": dict(relative_alt=round(self.height*1000)),
            "HOME_POSITION": dict(latitude=1),
            "EXTENDED_SYS_STATE": dict(landed_state=2 if self.height else 1),
            "RC_CHANNELS": dict(chancount=8),
            "ATTITUDE": dict(yaw=math.pi / 2),
        }.get(name)

    async def command(self, command, params=None, **_):
        self.commands.append(command)
        if command == 400:
            assert params[0:2] == [1, 0]
            self.base = guided.ARMED
        elif command == 22:
            self.height = params[-1]
        elif command == 21:
            self.mode, self.height, self.base = guided.LAND, 0, 0

    async def send(self, message, fields):
        assert message == "SET_POSITION_TARGET_LOCAL_NED"
        self.setpoints.append(fields)
        self.north, self.east = fields["x"], fields["y"]
        self.height = 0.3 - fields["z"]
        if self.takeover_after_send:
            self.mode = 2


ARGS = {"AHRS_EKF_TYPE": 3, "EK3_ENABLE": 1, "EK3_SRC1_POSXY": 3, "GPS_HDOP_GOOD": 140}


class GuidedTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.clock = 0.0
        self.vehicle = Vehicle()
        self.stream = io.StringIO()
        self.result = {"legs": []}
        self.enterContext(patch.object(guided, "time", SimpleNamespace(monotonic=lambda: self.clock)))
        self.enterContext(patch.object(guided.asyncio, "sleep", self.advance))
        self.flight = guided.Flight(self.vehicle, ARGS, csv.DictWriter(self.stream, guided.FIELDS), self.result)

    async def advance(self, interval):
        self.clock += interval

    async def test_square_and_out_and_back_finish_at_home(self):
        for pattern, count in (("square", 4), ("line", 2)):
            with self.subTest(pattern=pattern):
                self.vehicle.__init__()
                self.result["legs"].clear()
                yaw, down = await self.flight.arm_and_takeoff(2.5)
                self.assertAlmostEqual(down, -2.2)
                start = (0.0, 0.0)
                for index, end in enumerate(guided.route_offsets(pattern, 3.0, yaw), 1):
                    await self.flight.fly_leg(index, start, end, yaw, down, 2.5)
                    start = end
                self.assertEqual(len(self.result["legs"]), count)
                self.assertAlmostEqual(self.vehicle.north, 10)
                self.assertAlmostEqual(self.vehicle.east, -2)
                await self.flight.land()
                self.assertEqual(self.vehicle.commands, [400, 22, 21])
                self.assertTrue(self.result["landed_and_disarmed"])

    async def test_takeover_stops_commands(self):
        yaw, down = await self.flight.arm_and_takeoff(2)
        self.vehicle.takeover_after_send = True
        with self.assertRaisesRegex(guided.MissionStopped, "no longer selected"):
            await self.flight.fly_leg(1, (0, 0), (0, 2), yaw, down, 2)
        self.assertEqual(len(self.vehicle.setpoints), 1)
        self.assertEqual(self.vehicle.commands, [400, 22])

    async def test_wrong_mode_refuses_to_arm(self):
        self.vehicle.mode = 2
        with self.assertRaisesRegex(guided.MissionStopped, "no longer selected"):
            await self.flight.arm_and_takeoff(2)
        self.assertEqual(self.vehicle.commands, [])

    async def test_missing_heartbeat_can_recover_during_grace(self):
        def read_when_ready():
            if self.clock < 0.7:
                raise guided.TelemetryPending("Heartbeat delayed")
            return 4
        self.assertEqual(await guided.with_link_grace(read_when_ready, timeout=2), 4)

    async def test_stable_reference_uses_an_observation_window(self):
        reference = await guided.stable_preflight(self.vehicle, ARGS, seconds=1, timeout=3)
        self.assertEqual(reference["origin_ne_m"], (10, -2))
        self.assertEqual(reference["height_span_m"], 0)
        self.assertGreaterEqual(reference["sample_count"], 5)

    def test_cross_track_has_metric_units(self):
        self.assertAlmostEqual(guided.cross_track((1.0, 0.2), (0, 0), (2, 0)), 0.2)

    def test_camera_load_gate_denies_telemetry_stalls(self):
        baseline = dict(messages=25, received_hz=8, max_gap_ms=140, max_scheduler_lag_ms=4)
        self.assertTrue(load_ok(baseline, baseline))
        self.assertFalse(load_ok(dict(baseline, max_gap_ms=490), baseline))
        self.assertFalse(load_ok(dict(baseline, max_scheduler_lag_ms=180), baseline))
        self.assertFalse(load_ok(dict(baseline, messages=1, received_hz=None, max_gap_ms=None), baseline))


class PilotTakeoverTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.vehicle = Vehicle()
        self.vehicle.base = guided.ARMED
        self.status = {"onboard_control_sensors_present": guided.RC_RECEIVER_BIT,
                       "onboard_control_sensors_health": guided.RC_RECEIVER_BIT}
        self.radio = {"time_boot_ms": 200, "chancount": 8, "chan2_raw": 1500, "chan4_raw": 1500}
        read = self.vehicle.fresh
        self.vehicle.fresh = lambda name, age: {"RC_CHANNELS": self.radio, "SYS_STATUS": self.status}.get(name, read(name, age))
        self.events = []
        self.result = {}
        self.pilot = guided.PilotTakeover(self.vehicle, {"roll": (4, 1020, 1510, 2000),
                                                         "pitch": (2, 1000, 1500, 1880)},
                                          self.result, lambda event, **payload: self.events.append((event, payload)))

    async def test_large_stick_input_cancels_route_and_confirms_alt_hold(self):
        async def command(number, args, **_):
            self.vehicle.commands.append(number)
            self.assertEqual(args[:2], [1, guided.ALT_HOLD])
            self.vehicle.mode = args[1]

        async def leg():
            self.radio["chan4_raw"] = 1850
            await asyncio.sleep(.045)
            self.radio["time_boot_ms"] += 50
            while True:
                await asyncio.sleep(1)

        self.vehicle.command = command
        with self.assertRaisesRegex(guided.MissionStopped, "takeover confirmed"):
            await asyncio.wait_for(self.pilot.supervise(leg()), .6)
        self.assertEqual(self.vehicle.commands, [176])
        self.assertTrue(self.result["pilot_takeover"]["confirmed"])
        self.assertEqual(self.result["pilot_takeover"]["axes"], ["roll"])

    async def test_one_rc_packet_or_failed_receiver_does_not_change_mode(self):
        self.radio["chan2_raw"] = 1730
        await self.pilot.supervise(asyncio.sleep(.07))
        self.status["onboard_control_sensors_health"] = 0

        async def samples():
            for _ in range(4):
                await asyncio.sleep(.035)
                self.radio["time_boot_ms"] += 35

        await self.pilot.supervise(samples())
        self.assertFalse(self.pilot.requested)
        self.assertEqual(self.vehicle.commands, [])

    async def test_existing_rtl_is_left_under_flight_controller_control(self):
        self.vehicle.mode = 6
        with self.assertRaisesRegex(guided.MissionStopped, "transmitter"):
            await self.pilot.handoff({"axes": ["pitch"]})
        self.assertEqual(self.vehicle.commands, [])
        self.assertIn("command_skipped", self.result["pilot_takeover"])


if __name__ == "__main__":
    unittest.main()
