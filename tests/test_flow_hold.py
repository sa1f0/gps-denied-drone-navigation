"""Check the GPS to vision handover against a small simulated flight controller."""
import asyncio
import math
from types import SimpleNamespace
import unittest

import numpy as np

from localnav.flow_hold import GPS_SET, VISION_SET, HandOver, HoldSettings, VisionLost, drift, route_path
from localnav.flow_inputs import History
from localnav.flow_odometry import LOST, TRACKING
from localnav.x500_guided import MissionStopped


class World:
    """GPS and vision use different origins. Time advances only here."""

    def __init__(self, drift_m_s=0., lose=None, pilot_at=None):
        self.now, self.drift_m_s, self.lose, self.pilot_at = 0., drift_m_s, lose, pilot_at
        self.commands, self.targets = [], []
        attitude = History(angular=True)
        self.runtime = SimpleNamespace(clock=lambda: self.now, state=TRACKING, estimate=None,
            output=SimpleNamespace(offset=np.zeros(2)), pipeline=SimpleNamespace(attitude=attitude),
            steady_for=lambda: self.now if self.runtime.state == TRACKING else 0.)
        self.hand = HandOver(self, self.runtime, -1.5, HoldSettings(hold_s=6., timeout_s=8.), camera_frd=(.1, 0., .05))

    async def command(self, number, params, timeout=None):
        self.commands.append((number, params[0], self.now))

    async def send(self, name, fields):
        self.targets.append((fields["x"], fields["y"], fields["z"], None if fields["type_mask"] & 1024 else fields["yaw"]))

    def fresh(self, name, age=.5):
        if name == "HEARTBEAT":
            mode = 5 if self.pilot_at is not None and self.now >= self.pilot_at else 4
            return dict(autopilot=3, type=2, base_mode=128, custom_mode=mode, system_status=4)
        return dict(flags=831)

    async def play(self):
        while True:
            self.now += .05
            lost = self.lose and self.lose[0] <= self.now < self.lose[1]
            self.runtime.state = LOST if lost else TRACKING
            self.hand.receive("LOCAL_POSITION_NED", dict(x=3., y=4.), self.now)
            self.runtime.pipeline.attitude.add(self.now, (0., 0., math.pi / 2))
            # The camera sits 0.1 m ahead of the FC, which is east at this heading.
            self.runtime.estimate = SimpleNamespace(time=self.now, quality=-1 if lost else 90, reset_count=0,
                position=np.array([-7. + self.drift_m_s * self.now, 2.1]))
            await asyncio.sleep(.004)   # Runs several times faster than real time.

    async def run(self):
        player = asyncio.create_task(self.play())
        try:
            return await asyncio.wait_for(self.hand.hold(), 20)
        finally:
            player.cancel()


def fly(**options):
    world = World(**options)
    error = None
    try:
        asyncio.run(world.run())
    except MissionStopped as caught:
        error = caught
    return world, error


class HandOverTest(unittest.TestCase):
    def test_a_clean_hold_switches_to_vision_and_back(self):
        world, error = fly()
        self.assertIsNone(error)
        self.assertEqual([c[1] for c in world.commands], [VISION_SET, GPS_SET])
        self.assertGreaterEqual(world.commands[1][2] - world.commands[0][2], 6.)
        np.testing.assert_allclose(world.runtime.output.offset, [10., 2.], atol=1e-6)
        np.testing.assert_allclose(world.targets[0][:3], [3., 4., -1.5], atol=1e-6)

    def test_disagreement_stays_on_gps(self):
        world, error = fly(drift_m_s=.3)
        self.assertIn("disagree", str(error))
        self.assertEqual(world.commands, [])

    def test_losing_vision_returns_to_gps_at_once(self):
        world, error = fly(lose=(8., 9.))
        self.assertIsInstance(error, VisionLost)
        self.assertEqual([c[1] for c in world.commands], [VISION_SET, GPS_SET])
        self.assertLess(world.commands[1][2] - 8., .8)   # Fake time moves in coarse steps.

    def test_pilot_takeover_ends_all_commands(self):
        world, error = fly(pilot_at=8.)
        self.assertIsInstance(error, MissionStopped)
        self.assertNotIsInstance(error, VisionLost)
        self.assertEqual([c[1] for c in world.commands], [VISION_SET])

    def test_a_route_keeps_the_nose_still_and_follows_the_line(self):
        world = World()
        world.hand.path, _, _ = route_path([(0., 0.), (2., 0.)], 1., .5)
        world.hand.yaw = .7
        asyncio.run(world.run())
        self.assertEqual({t[3] for t in world.targets}, {.7})
        np.testing.assert_allclose(world.targets[-1][:2], np.array(world.targets[0][:2]) + [2., 0.], atol=1e-6)

    def test_route_timing(self):
        path, seconds, stops = route_path([(0, 0), (5, 0), (5, 5)], .5, 3.)
        self.assertEqual((seconds, stops), (29., [16., 29.]))
        for at, place in ((0, (0, 0)), (3, (0, 0)), (8, (2.5, 0)), (14, (5, 0)), (16, (5, 0)), (21, (5, 2.5)), (99, (5, 5))):
            np.testing.assert_allclose(path(at), place, atol=1e-9)

    def test_drift_uses_only_the_hold(self):
        points = [(0., 9., 9.), (1., 0., 0.), (2., .3, .4), (3., .1, 0.), (4., 9., 9.)]
        self.assertAlmostEqual(drift(points, 1., 3.)["max_m"], .5)


if __name__ == "__main__":
    unittest.main()
