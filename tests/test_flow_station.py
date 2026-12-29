"""Check the Pi station's safety rules without a camera, Pixhawk or network."""
import asyncio
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest

import numpy as np

from localnav.flow_mission import Plan
from localnav.flow_station import Emitter, Station, streams
from localnav.live_camera import control_values, picture_quality


class FakeCamera:
    def __init__(self, settings, deliver):
        self.settings, self.deliver, self.error = settings, deliver, None
        self.started = threading.Event()

    def start(self):
        self.started.set()

    def close(self):
        pass


class FakeLink:
    def __init__(self, armed=False):
        self.latest, self.commands, self.armed = {}, [], armed

    def fresh(self, name, age=.5):
        return dict(autopilot=3, type=2, base_mode=128 if self.armed else 0, custom_mode=4, system_status=4) if name == "HEARTBEAT" else None

    async def command(self, number, params=None, timeout=None):
        self.commands.append((number, params))

    def close(self):
        pass


class StationTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.events = []
        self.station = Station(lambda kind, **f: self.events.append((kind, f)), self.folder.name, make_camera=FakeCamera)

    def errors(self):
        return [f["text"] for kind, f in self.events if kind == "error"]

    async def test_an_armed_drone_only_accepts_land(self):
        self.station.link = FakeLink(armed=True)
        await self.station.handle(dict(do="mode", name="GUIDED"))
        self.assertIn("transmitter", self.errors()[0])
        await self.station.handle(dict(do="mode", name="LAND"))
        self.assertEqual(self.station.link.commands, [(176, [1, 9, 0, 0, 0, 0, 0])])

    async def test_only_the_current_token_launches(self):
        self.station.mission = SimpleNamespace(result=dict(plan={}))
        waiting = asyncio.create_task(self.station.confirm())
        await asyncio.sleep(0)
        token = self.events[-1][1]["token"]
        await self.station.handle(dict(do="go", token="0" * 16))
        self.assertFalse(waiting.done())
        await self.station.handle(dict(do="go", token=token))
        self.assertTrue(await waiting)
        await self.station.handle(dict(do="go", token=token))
        self.assertEqual(len(self.errors()), 2)

    async def test_vision_hold_needs_camera_focus_and_a_low_height(self):
        self.station.link = FakeLink()
        plan = dict(pattern="flow_hold", height_m=1.5, distance_m=2, hold_s=60)
        await self.station.handle(dict(do="prepare", plan=plan))
        await self.station.handle(dict(do="camera", on=True, settings={}))
        await self.station.handle(dict(do="prepare", plan=plan))
        await self.station.handle(dict(do="prepare", plan=plan | dict(height_m=2.5)))
        self.assertEqual(["Start the camera" in self.errors()[0], "focus" in self.errors()[1], "rangefinder" in self.errors()[2]], [True] * 3)
        self.assertIsNone(self.station.mission)

    async def test_land_gets_through_while_another_request_is_slow(self):
        self.station.link = FakeLink(armed=True)
        landed = []
        self.station.mission = SimpleNamespace(airborne=True, land_now=lambda: landed.append(1))
        async with self.station.queue:   # A slow request is running.
            await asyncio.wait_for(self.station.handle(dict(do="land")), 1)
        self.assertEqual(landed, [1])

    async def test_leaving_waits_for_a_flight_in_the_air(self):
        async def flight():
            await asyncio.sleep(.1)
            return "landed"
        self.station.mission = SimpleNamespace(airborne=True)
        self.station.mission_task = task = asyncio.create_task(flight())
        await self.station.close()
        self.assertEqual(task.result(), "landed")

    async def test_desk_test_refuses_when_a_pixhawk_is_connected(self):
        await self.station.handle(dict(do="camera", on=True, settings={}))
        self.station.link = FakeLink()
        await self.station.handle(dict(do="vision", on=True, assume_level_height_m=1.))
        self.assertIn("without a Pixhawk", self.errors()[0])
        self.assertIsNone(self.station.runtime)


class PartsTest(unittest.TestCase):
    def test_a_stuck_laptop_never_blocks_the_flight_code(self):
        release, written = threading.Event(), []

        def write(line):
            release.wait(5)
            written.append(json.loads(line))
        emit = Emitter(write, limit=50)
        begun = time.perf_counter()
        for index in range(500):
            emit("log", text=str(index))
            emit("frame", sequence=index)
        self.assertLess(time.perf_counter() - begun, .5)
        release.set()
        emit.close()
        self.assertGreater(emit.dropped, 300)
        self.assertEqual(written[-1], dict(kind="frame", sequence=499))

    def test_plan_limits(self):
        for bad in (dict(pattern="loop"), dict(height_m=1.), dict(height_m=math.nan), dict(distance_m=9.), dict(hold_s=500.)):
            with self.assertRaises(ValueError):
                Plan(**(dict(pattern="hover") | bad)).check()
        Plan("flow_hold", 1.8, 2., 60.).check(2.)

    def test_camera_controls(self):
        self.assertTrue(control_values(dict(fps=20))["AeEnable"])
        self.assertEqual(control_values(dict(fps=20, exposure_us=2000, gain=2.))["ExposureTime"], 2000)
        for bad in (dict(exposure_us=60000), dict(lens_position=20.), dict(fps=60), dict(exposure_us=2000, gain=.5)):
            with self.assertRaises(ValueError):
                control_values(bad)

    def test_picture_quality_separates_texture_from_a_blank_floor(self):
        rng = np.random.default_rng(1)
        textured, blank = picture_quality(rng.integers(0, 255, (360, 640), np.uint8)), picture_quality(np.full((360, 640), 255, np.uint8))
        self.assertGreater(textured["points"], 300)
        self.assertEqual((blank["points"], blank["bright_pct"]), (0, 100.))

    def test_streams_keep_the_faster_rate(self):
        rates = dict(streams())
        self.assertEqual((rates[30], rates[1], rates[65]), (50, 4, 20))


if __name__ == "__main__":
    unittest.main()
