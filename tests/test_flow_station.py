"""Check the Pi station's safety rules without a camera, Pixhawk or network."""
import asyncio
from concurrent.futures import Future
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
from localnav.flow_pipeline import PipelineConfig
from localnav.flow_runtime import FlowRuntime
from localnav.flow_station import Emitter, Station, streams
from localnav.live_camera import control_values, picture_quality
from localnav.slam_runtime import SlamRuntime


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


class FakeSlam:
    """Stands in for the SLAM process."""

    def __init__(self, broken=False):
        self.broken, self.stopped, self.saved = broken, False, []

    def submit(self, work, *values):
        if self.broken:
            raise RuntimeError("the process died")
        done = Future()
        if work.__name__ == "save_map":
            self.saved.append(values[0])
            done.set_result(dict(photos=3))
        else:
            done.set_result(dict(recognised=True, north=0., east=0., piece=0, sigma_m=.02, photos=3))
        return done

    def shutdown(self, wait=True, cancel_futures=False):
        self.stopped = True


class SlamStationTest(StationTest):
    """Every rule above again, plus the ones for SLAM."""

    async def desk(self, slam, **options):
        self.station.make_slam = lambda **_: slam if isinstance(slam, FakeSlam) else slam()
        await self.station.handle(dict(do="camera", on=True, settings={}))
        await self.station.handle(dict(do="vision", on=True, config=dict(slam=True), assume_level_height_m=1.) | options)

    async def test_slam_is_off_unless_asked_for(self):
        self.station.make_slam = lambda **_: self.fail("SLAM must not start")
        await self.station.handle(dict(do="camera", on=True, settings={}))
        await self.station.handle(dict(do="vision", on=True, assume_level_height_m=1.))
        self.assertIs(type(self.station.runtime), FlowRuntime)
        self.assertNotIn("slam", self.station.telemetry()["vision"])
        await self.station.handle(dict(do="vision", on=False))

    async def test_slam_runs_saves_its_map_and_ends(self):
        slam = FakeSlam()
        await self.desk(slam, record=True)
        self.assertIs(type(self.station.runtime), SlamRuntime)
        self.assertEqual(self.station.telemetry()["vision"]["slam"]["state"], "waiting")
        folder = self.station.folder
        await self.station.handle(dict(do="vision", on=False))
        self.assertEqual((slam.saved, slam.stopped, self.station.slam), ([folder], True, None))
        self.assertEqual(json.loads((folder / "summary.json").read_text())["slam_map"], dict(photos=3))

    async def test_a_failed_start_stops_the_launch_and_leaves_nothing_behind(self):
        def fail():
            raise OSError("no memory")
        self.station.link = FakeLink()
        self.station.make_slam = lambda **_: fail()
        await self.station.handle(dict(do="camera", on=True, settings=dict(lens_position=.67)))
        await self.station.handle(dict(do="prepare", plan=dict(pattern="flow_hold", height_m=1.5, distance_m=2, hold_s=60), config=dict(slam=True)))
        self.assertIn("SLAM didn't start", self.errors()[0])
        self.assertEqual((self.station.mission, self.station.runtime, self.station.recorder, self.station.link.commands), (None, None, None, []))
        self.assertEqual(list((Path(self.folder.name) / "datasets").glob("*")), [])

    async def test_the_pilot_is_told_once_when_slam_stops(self):
        await self.desk(FakeSlam())
        self.station.runtime.stopped = True
        for _ in range(3):
            self.assertEqual(self.station.telemetry()["vision"]["slam"]["state"], "stopped")
        self.assertEqual(sum("optical flow alone" in f.get("text", "") for kind, f in self.events if kind == "log"), 1)
        self.station.runtime.stopped, self.station.runtime.job, self.station.slam_state = False, (self.station.clock() - 9, Future()), None
        self.assertEqual(self.station.telemetry()["vision"]["slam"]["state"], "silent")
        await self.station.handle(dict(do="vision", on=False))

    async def test_a_dead_process_doesnt_stop_the_clean_up(self):
        slam = FakeSlam()
        await self.desk(slam, record=True)
        slam.broken = True
        await self.station.handle(dict(do="vision", on=False))
        self.assertTrue(slam.stopped)
        self.assertIn("recorded", [kind for kind, _ in self.events])
        self.assertEqual(self.errors(), [])

    async def test_a_laptop_that_leaves_while_slam_loads_leaves_no_process(self):
        slam, loading, go = FakeSlam(), threading.Event(), threading.Event()

        def slow():
            loading.set()
            go.wait(5)
            return slam
        starting = asyncio.create_task(self.desk(slow))
        await asyncio.to_thread(loading.wait, 5)
        await self.station.close()
        go.set()
        await starting
        self.assertTrue(slam.stopped)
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
        for route in ("flow_line", "flow_square"):
            Plan(route, 3., 5., 5.).check(PipelineConfig(use_pressure=True).reach_m)
            with self.assertRaises(ValueError):      # Too high for the laser alone.
                Plan(route, 3., 5., 5.).check(PipelineConfig().reach_m)
        with self.assertRaises(ValueError):
            Plan("flow_hold", 3., 2., 60.).check(PipelineConfig().reach_m)
        Plan("flow_hold", 5., 2., 60.).check(PipelineConfig(use_pressure=True).reach_m)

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
