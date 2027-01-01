"""Height from pressure and the laser, with the faults measured on our real recordings."""
import json
from pathlib import Path
import unittest

import numpy as np

from localnav.geometry import body_to_ned
from localnav.height_filter import HeightFilter

LEVEL = np.eye(3)


def pressure_at(height):
    return 1000. * (1 - height / 44330) ** (1 / .190295)


def fly(filter, path, seconds, laser=None, drift=lambda t: 0., noise=True, second=True, begin=0.):
    """Returns time, truth, answer. `laser(true)` gives a reading or None."""
    rng, rows = np.random.default_rng(3), []
    for t in np.arange(begin, seconds, .1):
        true = path(t)
        jitter = rng.normal(0, (.2, .15)) if noise else (0., 0.)
        filter.add_pressure(t, pressure_at(true + drift(t) + jitter[0]), 0)
        if second:
            filter.add_pressure(t, pressure_at(true + drift(t) + jitter[1] + 2.), 1)
        reading = laser(true) if laser else None
        if reading:
            filter.add_range(t + .01, reading, LEVEL)
        rows.append((t, true, filter.at(t, LEVEL)))
    return rows


def climb(to, hold=10.):
    return lambda t: float(np.clip(.17 + (t - 3) * .7, .17, to))


def daylight(true):
    """Our VL53L0X outside: right near the ground, then too low."""
    return true * np.interp(true, (.4, .5, .7, .9, 1.1, 1.3, 1.5, 1.8, 2.5), (1., .95, .88, .81, .71, .69, .62, .46, .30))


class HeightFilterTest(unittest.TestCase):
    def errors(self, rows, after):
        late = [(true, got) for t, true, got in rows if t > after]
        self.assertTrue(all(got for _, got in late))
        return np.array([got[0] - true for true, got in late]), [got[1] for _, got in late]

    def test_carries_the_height_far_above_the_laser(self):
        for height in (1.5, 3., 8.):
            error, weak = self.errors(fly(HeightFilter(), climb(height), 60., daylight), 20.)
            self.assertLess(np.percentile(abs(error), 95), .15, height)
            self.assertFalse(any(weak))

    def test_a_laser_that_reads_too_low_is_not_believed(self):
        """The old tracker took 0.93 m for 1.5 m here."""
        error, _ = self.errors(fly(HeightFilter(), climb(1.5), 40., daylight), 10.)
        self.assertGreater(error.min(), -.2)

    def test_coming_down_removes_the_drift(self):
        path = lambda t: float(np.interp(t, (5, 7, 60, 62), (.3, 1.5, 1.5, .3)))
        rows = fly(HeightFilter(), path, 70., daylight, drift=lambda t: .006 * t)
        self.assertGreater(np.median([got[0] - true for t, true, got in rows if 50 < t < 60]), .15)
        error, _ = self.errors(rows, 64.)
        self.assertLess(abs(error).max(), .06)

    def test_a_fast_climb_is_not_taken_for_drift(self):
        path = lambda t: float(np.interp(t, (5, 6.7), (.2, 1.5)))
        error, _ = self.errors([r for r in fly(HeightFilter(), path, 12., daylight, noise=False)], 8.)
        self.assertLess(abs(error).max(), .05)

    def test_real_air(self):
        """Recorded pressure wander. Holding at 1.5 m, the height stays within a third."""
        wander = json.loads((Path(__file__).parents[1] / "config/pressure_wander.json").read_text(encoding="utf-8"))
        for name in ("calm", "gusty", "rough"):
            air = np.array(wander[name])
            rows = fly(HeightFilter(), climb(1.5), len(air) - 1., daylight, drift=lambda t: np.interp(t, range(len(air)), air))
            error, _ = self.errors(rows, 8.)
            self.assertLess(np.median(abs(error)), .25, name)
            self.assertLess(abs(error).max(), .75, name)

    def test_a_reading_above_the_estimate_raises_it(self):
        rows = fly(HeightFilter(), climb(1.5), 60., lambda true: true, drift=lambda t: -.008 * t)
        error, _ = self.errors(rows, 40.)
        self.assertLess(np.median(abs(error)), .08)

    def test_says_when_it_no_longer_knows(self):
        rows = fly(HeightFilter(), climb(1.5), 1500., daylight, second=False)
        weak = next(t for t, _, got in rows if t > 5 and got and got[1])
        self.assertGreater(weak, 60.)
        self.assertIsNone(rows[-1][2])

    def test_needs_the_ground_first(self):
        rows = fly(HeightFilter(), lambda t: 1.5, 20., daylight)
        self.assertTrue(all(got is None for _, _, got in rows))

    def test_silent_pressure_is_noticed(self):
        filter = HeightFilter()
        fly(filter, climb(1.5), 10., daylight)
        self.assertIsNotNone(filter.at(10.2, LEVEL))
        self.assertIsNone(filter.at(10.8, LEVEL))

    def test_one_wild_laser_reading_changes_nothing(self):
        filter = HeightFilter()
        fly(filter, climb(2.), 20.)
        self.assertIsNone(filter.at(19.9, LEVEL))      # Without a laser there is no ground.
        fly(filter := HeightFilter(), climb(2.), 20., daylight)
        before = filter.at(19.9, LEVEL)[0]
        filter.add_range(19.95, .3, LEVEL)
        self.assertAlmostEqual(filter.at(19.95, LEVEL)[0], before, delta=.05)

    def test_stray_low_readings_far_apart_change_nothing(self):
        # In the simulator, three of them in 28 s at 3 m pulled the height down to 0.5 m.
        count = iter(range(10 ** 6))

        def laser(true):
            k = next(count)
            return true if true < .45 else .35 if k % 70 == 0 else .9 if k % 9 == 0 else None
        rows = fly(HeightFilter(), climb(3.), 90, laser)
        self.assertLess(abs(self.errors(rows, 8)[0]).max(), .4)

    def test_low_readings_that_stay_are_believed(self):
        # Really down near the ground, while pressure still says 2 m.
        rows = fly(HeightFilter(), lambda t: climb(2.)(t) if t < 20 else .3, 24, daylight, drift=lambda t: 0. if t < 20 else 1.7)
        self.assertLess(abs(self.errors(rows, 21)[0]).max(), .1)

    def test_tilt_and_mounting(self):
        filter = HeightFilter(range_frd=(0., 0., .1), camera_frd=(.1, 0., .05))
        fly(filter, lambda t: .4, 3., lambda true: .3, noise=False)
        self.assertAlmostEqual(filter.at(2.9, LEVEL)[0], .35, delta=.01)
        rotation = body_to_ned(0., .3, 0.)
        self.assertAlmostEqual(filter.at(2.9, rotation)[0], .4 - (rotation @ np.array([.1, 0., .05]))[2], delta=.01)

    def test_one_pressure_sensor_is_enough_and_a_late_second_one_is_harmless(self):
        filter = HeightFilter()
        fly(filter, climb(1.5), 10., daylight, second=False)
        rows = fly(filter, lambda t: 1.5, 20., daylight, begin=10.)
        self.assertLess(max(abs(got[0] - 1.5) for _, _, got in rows), .3)
        self.assertLess(abs(rows[-1][2][0] - 1.5), .2)


if __name__ == "__main__":
    unittest.main()
