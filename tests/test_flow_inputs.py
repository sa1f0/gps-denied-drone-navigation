"""Check timing and height handling before they reach the motion estimate."""
import math
import unittest

import numpy as np

from localnav.flow_inputs import ClockMap, HeightTracker, History
from localnav.geometry import body_to_ned

LEVEL = np.eye(3)


def pressure_at(height):
    return 1000. * (1 - height / 44330) ** (1 / .190295)


class FlowInputsTest(unittest.TestCase):
    def test_angles_interpolate_across_the_wrap(self):
        angles = History(angular=True)
        angles.add(0., [0., 0., math.radians(179)])
        angles.add(.1, [0., 0., math.radians(-179)])
        self.assertAlmostEqual(abs(angles.at(.05, .15)[2]), math.pi, places=6)
        self.assertIsNone(angles.at(.05, .02))
        self.assertIsNone(angles.at(.11, .15))
        self.assertIsNone(angles.at(-.01, .15))

    def test_clock_uses_the_fastest_delivery_and_flags_a_reboot(self):
        clock = ClockMap()
        self.assertAlmostEqual(clock.add(10., 110.050), 110.050)
        self.assertAlmostEqual(clock.add(10.1, 110.110), 110.110)
        self.assertAlmostEqual(clock.add(10.2, 110.290), 110.210)
        with self.assertRaises(ValueError):
            clock.add(1., 111.)

    def test_height_is_corrected_for_tilt_and_mounting(self):
        tracker = HeightTracker(range_frd=(0., 0., .02), camera_frd=(.1, 0., .05))
        rotation = body_to_ned(.2, -.1, 1.)
        for i in range(5):
            tracker.add_range(i * .1, 1.5)
        expected = 1.5 * rotation[2, 2] + (rotation @ np.array([-.1, 0., -.03]))[2]
        height, degraded = tracker.at(.25, rotation)
        self.assertAlmostEqual(height, expected, places=6)
        self.assertFalse(degraded)

    def test_pressure_covers_a_short_range_dropout_only(self):
        tracker = HeightTracker()
        for i in range(60):
            time = i * .1
            true = 1.5 + max(0., time - 2) * .2
            tracker.add_pressure(time, pressure_at(true))
            if time <= 2.:
                tracker.add_range(time, true)
        height, degraded = tracker.at(3., LEVEL)
        self.assertTrue(degraded)
        self.assertAlmostEqual(height, 1.7, delta=.05)
        self.assertIsNone(tracker.at(4.5, LEVEL))

    def test_no_height_without_a_first_range(self):
        tracker = HeightTracker()
        tracker.add_pressure(0., 1000.)
        self.assertIsNone(tracker.at(0., LEVEL))

    def test_range_beyond_the_sensor_rating_is_ignored(self):
        tracker = HeightTracker(max_range_m=2.)
        tracker.add_range(0., 2.4)
        self.assertIsNone(tracker.at(0., LEVEL))


if __name__ == "__main__":
    unittest.main()
