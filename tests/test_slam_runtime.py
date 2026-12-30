"""SLAM beside the flow: corrections must be slow, checked, and never needed."""
import asyncio
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import json
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

from localnav.flow_odometry import Estimate
from localnav.flow_pipeline import PipelineConfig, Pose
from localnav.slam_runtime import Corrector, FlightMapper, PhotoFeeder, SlamPipeline, SlamRuntime

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools/mapping")]
from slam_bench import make_floor, view


def seen(t, place, sigma=.1, quality=90, resets=0):
    return Estimate(t, "tracking" if quality >= 0 else "lost", np.array(place, float), np.zeros(2), sigma, quality, resets, "", 0, True)


class CorrectorTest(unittest.TestCase):
    def fly(self, answers, seconds=20., sigma=.1, drift=.02):
        """Flow drifts north while the drone stands still. `answers(t)` gives SLAM's place or None."""
        corrector, out = Corrector(), []
        for i in range(int(seconds * 20)):
            t = i / 20
            out.append(corrector.flow(seen(t, (drift * t, 0), sigma)))
            place = answers(t) if i % 4 == 0 else None
            if place is not None:
                corrector.place(t, *place)
        return corrector, out

    def test_without_slam_nothing_changes(self):
        corrector, out = self.fly(lambda t: None)
        self.assertAlmostEqual(out[-1].position[0], .02 * out[-1].time)
        self.assertEqual(out[-1].sigma_m, .1)

    def test_drift_is_removed_without_jumps(self):
        _, out = self.fly(lambda t: ((5., 3.), 0, .02))
        self.assertLess(abs(out[-1].position[0]), .04)
        steps = np.diff([e.position[0] for e in out])
        self.assertLess(abs(steps).max(), .02 / 20 + .2 / 20 + 1e-9)

    def test_one_wrong_place_changes_nothing(self):
        _, right = self.fly(lambda t: ((0., 0.), 0, .02))
        corrector, out = self.fly(lambda t: ((.35, 0.) if abs(t - 10) < .01 else (0., 0.), 0, .02))
        self.assertEqual(corrector.counts["waiting"], 1)
        self.assertLess(abs(out[-1].position[0] - right[-1].position[0]), .01)

    def test_a_far_place_is_refused_however_often_it_is_repeated(self):
        corrector, out = self.fly(lambda t: ((0., 0.) if t < 5 else (4., 0.), 0, .02), drift=0.)
        self.assertGreater(corrector.counts["implausible"], 50)
        self.assertLess(abs(out[-1].position[0]), .01)

    def test_a_repeated_large_change_is_believed_and_fed_in_slowly(self):
        corrector, out = self.fly(lambda t: ((0., 0.) if t < 5 else (.5, 0.), 0, .02), drift=0.)
        self.assertEqual(corrector.counts["repeated"], 1)
        self.assertAlmostEqual(out[-1].position[0], .5, 2)
        self.assertLess(np.diff([e.position[0] for e in out]).max(), .2 / 20 + 1e-9)
        self.assertGreater(max(e.sigma_m for e in out), .4)        # While fading in, it admits the error.

    def test_a_separate_piece_of_map_is_ignored(self):
        corrector, out = self.fly(lambda t: ((0., 0.), 0, .02) if t < 5 else ((9., 9.), 1, .02), drift=0.)
        self.assertGreater(corrector.counts["other_piece"], 50)
        self.assertLess(abs(out[-1].position).max(), .01)

    def test_old_answers_are_ignored(self):
        corrector, _ = self.fly(lambda t: None)
        self.assertEqual(corrector.place(1., (0., 0.), 0, .02), "too_old")


class FeederTest(unittest.TestCase):
    def test_movement_is_unknown_after_flow_was_lost(self):
        got = []
        feeder = PhotoFeeder(lambda *photo: got.append(photo[-1]) or Future())
        pose = Pose(np.zeros(3), np.eye(3), 1.5)
        for t, place, quality, resets in ((0, 0, 90, 0), (.3, .1, 90, 0), (.6, .2, 90, 1), (.9, .2, -1, 1), (1.2, .5, 90, 1), (1.5, .6, 90, 1)):
            feeder.offer(t, b"", pose, seen(t, (place, 0), quality=quality, resets=resets))
        self.assertEqual([g and round(g[0], 3) for g in got], [None, .1, None, None, None, .1])

    def test_nothing_is_sent_without_height(self):
        feeder = PhotoFeeder(lambda *_: self.fail("sent"))
        self.assertIsNone(feeder.offer(0, b"", Pose(np.zeros(3), np.eye(3)), None))
        self.assertIsNone(feeder.offer(0, b"", Pose(np.zeros(3), np.eye(3), .2), None))


class RuntimeTest(unittest.IsolatedAsyncioTestCase):
    async def fly(self, submit, count=60):
        """Out and back over a drawn floor, 1.2 m high, with a height that reads 5% high."""
        config = PipelineConfig(hfov_deg=66., constant_height_m=1.26)
        floor, clock, sent = make_floor(1), [100.], []
        runtime = SlamRuntime(SlamPipeline(config), submit, clock=lambda: clock[0], wait_s=0.)

        async def send(name, fields):
            sent.append(fields)
        runtime.send = send
        for i in range(count):
            clock[0] = 100 + i / 20
            boot = round(i * 50)
            runtime.receive("ATTITUDE", dict(roll=0., pitch=0., yaw=0., time_boot_ms=boot), clock[0])
            north = .04 * min(i, count - i)
            jpeg = cv2.imencode(".jpg", view(floor, north, 0., 1.2, 0.))[1].tobytes()
            await runtime.process(dict(jpeg=jpeg, sequence=i, sensor_timestamp_ns=round(clock[0] * 1e9), host_received_monotonic_ns=round(clock[0] * 1e9)))
            await asyncio.sleep(.03)
        return runtime, sent

    async def test_corrections_reach_the_message_for_the_pixhawk(self):
        mapper = FlightMapper(PipelineConfig(hfov_deg=66.))
        with ThreadPoolExecutor(1) as pool:
            runtime, sent = await self.fly(lambda *photo: pool.submit(mapper.add, *photo))
        self.assertGreater(runtime.counts["slam_used"], 5)
        self.assertEqual(runtime.counts["slam_errors"], 0)
        self.assertLess(abs(sent[-1]["x"]), .06)
        json.dumps(runtime.summary())

    async def test_flow_continues_when_the_slam_process_dies(self):
        def dead(*_):
            raise BrokenProcessPool("killed")
        runtime, sent = await self.fly(dead)
        self.assertTrue(runtime.stopped)
        self.assertEqual(runtime.counts["slam_errors"], 3)
        self.assertGreaterEqual(sent[-1]["quality"], 50)

    async def test_flow_never_waits_for_slam(self):
        runtime, sent = await self.fly(lambda *_: Future(), 20)     # An answer that never comes.
        self.assertEqual(runtime.counts["frames"], 20)
        self.assertGreater(sum(f["quality"] >= 50 for f in sent), 15)


if __name__ == "__main__":
    unittest.main()
