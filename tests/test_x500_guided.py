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

    async def moves(self, **channels):
        """Rest for a moment, move the given channels, and return which sticks were noticed."""
        async def leg():
            for step in range(9):
                if step == 3:
                    self.radio.update(channels)
                await asyncio.sleep(.03)
                self.radio["time_boot_ms"] += 30

        async def handoff(intent):
            raise guided.MissionStopped(",".join(intent["axes"]))
        self.pilot.handoff = handoff
        self.pilot.throttle_rest = -.04
        self.radio.update(chan1_raw=1500, chan2_raw=1500, chan3_raw=1480, chan4_raw=1510)
        self.pilot.calibration = {"roll": (4, 1020, 1510, 2000), "pitch": (2, 1000, 1500, 1880),
                                  "yaw": (1, 1000, 1500, 2000), "throttle": (3, 1000, 1500, 2000)}
        try:
            await self.pilot.supervise(leg())
        except guided.MissionStopped as error:
            return str(error)
        return None

    async def test_any_stick_takes_over_and_resting_sticks_do_not(self):
        self.assertIsNone(await self.moves(chan1_raw=1540, chan3_raw=1510, chan4_raw=1480))
        self.assertEqual(await self.moves(chan4_raw=1420), "roll")
        self.assertEqual(await self.moves(chan2_raw=1580), "pitch")
        self.assertEqual(await self.moves(chan1_raw=1600), "yaw")
        self.assertEqual(await self.moves(chan3_raw=1390), "throttle")

    async def test_during_our_landing_sticks_count_until_touchdown(self):
        self.vehicle.mode = guided.LAND
        read, state = self.vehicle.fresh, {"landed_state": 4}
        self.vehicle.fresh = lambda name, age: state if name == "EXTENDED_SYS_STATE" else read(name, age)
        self.assertIsNone(await self.moves(chan2_raw=1700))      # Someone else chose LAND: leave it alone.
        self.pilot.landing = True
        self.assertEqual(await self.moves(chan2_raw=1700), "pitch")
        self.assertIsNone(await self.moves(chan3_raw=1000))      # Lowering the throttle while landing is normal.
        self.assertEqual(await self.moves(chan3_raw=1700), "throttle")
        state["landed_state"] = 1
        self.assertIsNone(await self.moves(chan2_raw=1700))

    async def test_raising_the_throttle_at_takeoff_is_not_a_takeover(self):
        notice = lambda value, stamp, landing=False: self.pilot.moved({"throttle": value}, landing, stamp)
        for step in range(40):                                    # Down, slowly up, a pause just below the middle.
            self.assertEqual(notice(min(-.15, -1 + .05 * step), step * 50), {})
        self.assertAlmostEqual(self.pilot.throttle_rest, -.15)
        self.assertEqual(notice(.02, 3000), {})                   # Settling into the middle.
        self.assertEqual(notice(-.5, 3050), {"throttle": -.35})
        self.assertEqual(notice(-.5, 3050, landing=True), {})

    async def test_launch_needs_centred_sticks(self):
        self.pilot.calibration["throttle"] = (3, 1000, 1500, 2000)
        self.radio["chan3_raw"] = 1500
        with self.assertRaisesRegex(guided.MissionStopped, "throttle"):
            self.pilot.require_neutral()
        self.pilot.require_neutral(armed=True)       # Already being raised to the middle.
        self.radio["chan3_raw"] = 1000
        self.pilot.require_neutral()
        self.radio["chan2_raw"] = 1600
        with self.assertRaisesRegex(guided.MissionStopped, "Let go"):
            self.pilot.require_neutral()

    async def test_existing_rtl_is_left_under_flight_controller_control(self):
        self.vehicle.mode = 6
        with self.assertRaisesRegex(guided.MissionStopped, "transmitter"):
            await self.pilot.handoff({"axes": ["pitch"]})
        self.assertEqual(self.vehicle.commands, [])
        self.assertIn("command_skipped", self.result["pilot_takeover"])


class StickGuardTest(unittest.IsolatedAsyncioTestCase):
    """Outside our own missions."""

    def setUp(self):
        self.mode, self.state, self.landed, self.busy, self.told, self.commands = 5, 4, 2, False, [], []
        self.radio = dict(time_boot_ms=0, chancount=8, chan1_raw=1500, chan2_raw=1500, chan3_raw=1500, chan4_raw=1500, chan5_raw=1100)

        def fresh(name, _age):
            return {"HEARTBEAT": dict(custom_mode=self.mode, base_mode=guided.ARMED, system_status=self.state),
                    "SYS_STATUS": dict(onboard_control_sensors_present=guided.RC_RECEIVER_BIT, onboard_control_sensors_health=guided.RC_RECEIVER_BIT),
                    "EXTENDED_SYS_STATE": dict(landed_state=self.landed), "RC_CHANNELS": dict(self.radio)}.get(name)

        async def command(number, args, **_):
            self.commands.append((number, args[1], self.mode))
            if len(self.commands) >= getattr(self, "answers_after", 1):
                self.mode = args[1]
        calibration = {axis: (i, 1000, 1500, 2000) for i, axis in enumerate(("roll", "pitch", "throttle", "yaw"), 1)}
        self.guard = guided.StickGuard(SimpleNamespace(fresh=fresh, command=command), calibration, {}, lambda *a, **k: None)
        self.guard.SWITCHED_S = .15

    async def rest(self, seconds=.3, **channels):
        self.radio.update(channels)
        for _ in range(round(seconds / .03)):
            self.radio["time_boot_ms"] += 30
            await asyncio.sleep(.03)

    async def fly(self, steps):
        watch = asyncio.create_task(self.guard.watch(lambda: self.busy, self.told.append))
        try:
            await steps()
        finally:
            watch.cancel()
            await asyncio.gather(watch, return_exceptions=True)

    async def test_every_automatic_mode_gives_way_and_pilot_modes_are_left_alone(self):
        async def steps():
            for mode in range(29):
                self.mode, self.commands = mode, []
                await self.rest(.15, chan1_raw=1500)
                await self.rest(.2, chan1_raw=1700)
                self.assertEqual(self.commands, [(176, 2, mode)] if mode in guided.AUTOMATIC else [], mode)
        await self.fly(steps)

    async def test_a_stick_still_held_over_does_not_undo_the_pilots_choice(self):
        async def steps():
            await self.rest(chan2_raw=1800)
            self.mode = 6
            await self.rest(chan5_raw=1900)          # The pilot flips the switch to return, still pushing forward.
            self.assertEqual(self.commands, [])
            await self.rest(chan2_raw=1500)
            await self.rest(chan2_raw=1700)
            self.assertEqual(len(self.commands), 1)
        await self.fly(steps)

    async def test_the_mode_switch_wins_over_an_old_heartbeat(self):
        async def steps():
            self.mode = 6
            await self.rest()
            await self.rest(.12, chan5_raw=1900, chan1_raw=1800)      # Already in Loiter, but the heartbeat doesn't say so yet.
            self.mode = 5
            await self.rest()
            self.assertEqual(self.commands, [])
        await self.fly(steps)

    async def test_works_after_a_failsafe_but_not_on_the_ground_or_during_a_mission(self):
        async def steps():
            self.mode, self.landed = 6, 1
            await self.rest()
            await self.rest(chan4_raw=1700)
            self.landed, self.busy = 2, True
            await self.rest(chan4_raw=1500)
            await self.rest(chan4_raw=1700)
            self.assertEqual(self.commands, [])
            self.busy, self.state = False, 5
            await self.rest(chan4_raw=1500)
            await self.rest(chan4_raw=1700)
            self.assertEqual(len(self.commands), 1)
            self.assertIn("Alt Hold", self.told[0])
        await self.fly(steps)

    async def test_a_lost_command_is_sent_again(self):
        self.mode, self.answers_after = 6, 2

        async def steps():
            await self.rest()
            await self.rest(2.2, chan1_raw=1700)
            self.assertEqual([c[:2] for c in self.commands], [(176, 2)] * 2)
        await self.fly(steps)

    def test_the_pixhawk_script_knows_the_same_modes(self):
        import re
        from pathlib import Path
        text = (Path(__file__).resolve().parents[1] / "tools/pixhawk/stick_takeover.lua").read_text(encoding="utf-8")
        table = re.search(r"AUTOMATIC = \{(.*?)\}", text, re.S)[1]
        self.assertEqual({int(n) for n in re.findall(r"\[(\d+)\]", table)}, guided.AUTOMATIC)


if __name__ == "__main__":
    unittest.main()
