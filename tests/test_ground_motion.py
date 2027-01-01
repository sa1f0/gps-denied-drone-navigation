"""Height and heading change from two pictures of the ground, and a height that uses them."""
import json
import math
from pathlib import Path
import unittest

import numpy as np

from localnav.geometry import body_to_ned
from localnav.ground_motion import ground_motion
from localnav.height_filter import HeightFilter
from localnav.field_replay import NADIR_TO_BODY
from tests.test_height_filter import LEVEL, climb, daylight, pressure_at

CAMERA = np.array([[490., 0, 319.5], [0, 490., 179.5], [0, 0, 1.]])


def look(ground, place, rotation):
    """Pixels of ground points (north, east) from a camera at north, east, height."""
    rays = np.column_stack((ground - place[:2], np.full(len(ground), place[2]))) @ rotation @ CAMERA.T
    return rays[:, :2] / rays[:, 2:]


def view(roll=0., pitch=0., yaw=0.):
    return body_to_ned(*np.radians((roll, pitch, yaw))) @ NADIR_TO_BODY


class GroundMotionTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)
        self.ground = self.rng.uniform((-.45, -.8), (.45, .8), (250, 2))

    def solve(self, place, believed, true=None, first=(0., 0., 1.5), noise=.1, first_true=None, first_believed=None):
        true = believed if true is None else true
        a = look(self.ground, np.array(first), view() if first_true is None else first_true) + self.rng.normal(0, noise, (250, 2))
        b = look(self.ground, np.array(place), true) + self.rng.normal(0, noise, (250, 2))
        return ground_motion(a, b, CAMERA, view() if first_believed is None else first_believed, believed)

    def test_sees_climb_turn_and_movement(self):
        got = self.solve((.3, -.2, 1.8), view(4, -6, 20))
        self.assertAlmostEqual(got.ratio, 1.2, delta=.002)
        self.assertAlmostEqual(math.degrees(got.turn), 0., delta=.05)
        np.testing.assert_allclose(got.moved[:2] * 1.5, (.3, -.2), atol=.01)

    def test_finds_a_wrong_heading(self):
        got = self.solve((.3, 0., 1.5), view(0, 0, 28), true=view(0, 0, 20))
        self.assertAlmostEqual(math.degrees(got.turn), -8., delta=.1)
        self.assertAlmostEqual(got.ratio, 1., delta=.002)

    def test_a_crooked_camera_does_not_look_like_climbing(self):
        """Uncorrected, 1.5 degrees over 0.5 m would read as 13 mm of climb, or 0.9%, for every reference photo."""
        true = view(0, 1.5)
        got = self.solve((.5, 0., 1.5), view(), true=true, first_true=true, first_believed=view())
        self.assertLess(abs(got.ratio - 1), .003)

    def test_says_how_sure_it_is(self):
        errors = [(g.ratio - 1.1) / g.ratio_sigma for g in (self.solve((.3, .1, 1.65), view(), noise=.3) for _ in range(40))]
        self.assertLess(np.std(errors), 1.5)

    def test_too_few_points(self):
        self.assertIsNone(ground_motion(np.zeros((4, 2)), np.zeros((4, 2)), CAMERA, view(), view()))


def fly_seen(filter, path, seconds, drift, every=.5, error=.001, laser=daylight, keep=8):
    """Pressure, laser and a camera at 10 Hz. Pictures reach the filter 60 ms late, as on the Pi."""
    rng, rows = np.random.default_rng(3), []
    reference, count = None, 0
    for t in np.arange(0., seconds, .1):
        true = path(t)
        for late in (.0, .03):      # Newer readings have already arrived when the picture is worked on.
            filter.add_pressure(t + late, pressure_at(path(t + late) + drift(t) + rng.normal(0, .2)), 0)
        reading = laser(true)
        if reading:
            filter.add_range(t + .001, reading, LEVEL)
        filter.add_pressure(t + .06, pressure_at(path(t + .06) + drift(t) + rng.normal(0, .2)), 0)
        got = filter.at(t + .002, LEVEL)
        true = path(t + .002)
        if got and reference is None:
            filter.mark()
            reference, count = true * (1 + rng.normal(0, error)), 0
        elif got:
            filter.seen(t + .002, true / reference, .0015)
            count += 1
            if count >= keep:
                filter.mark()
                reference, count = true * (1 + rng.normal(0, error)), 0
        rows.append((t, true, filter.at(t + .002, LEVEL)))
    return rows


class SeenHeightTest(unittest.TestCase):
    def worst(self, rows, after=8.):
        late = [(true, got) for t, true, got in rows if t > after]
        self.assertTrue(all(got for _, got in late))
        return max(abs(got[0] / true - 1) for true, got in late)

    def test_real_air_hardly_matters_once_the_camera_helps(self):
        """Within 5% for a minute. On pressure and laser alone it is up to a half at 1.5 m."""
        wander = json.loads((Path(__file__).parents[1] / "config/pressure_wander.json").read_text(encoding="utf-8"))
        for name in ("calm", "gusty", "rough"):
            air = np.array(wander[name])
            for height in (1.5, 3., 5.):
                rows = fly_seen(HeightFilter(), climb(height), min(60., len(air) - 1.), lambda t: np.interp(t, range(len(air)), air))
                self.assertLess(self.worst(rows, 12.), .05, (name, height))

    def test_pressure_still_stops_slow_drift_high_up(self):
        """The camera creeps by 0.3% at every reference photo, always the same way. Alone it would be 20% off here."""
        class Creeping(HeightFilter):
            def seen(self, time, ratio, sigma):
                return super().seen(time, ratio * 1.003, sigma)
        filter = Creeping()
        rows = fly_seen(filter, climb(8.), 60., lambda t: 0., keep=10)
        self.assertLess(self.worst(rows, 15.), .08)

    def test_noisy_pictures_do_not_pull_the_height_down(self):
        """On the real flight of 17 November each picture is about 1% off. The first version sank by 25% in 7 s."""
        ends = []
        for seed in range(24):
            rng, filter = np.random.default_rng(seed), HeightFilter()
            for k in range(1500):               # 30 s at 0.4 m. The laser only answers in the first 3 s.
                t = k * .02
                filter.add_acceleration(t, (0., 0., -9.80665), LEVEL)
                if k % 5 == 0:
                    filter.add_pressure(t, pressure_at(.4 + rng.normal(0, .2)))
                    if t < 3.:
                        filter.add_range(t, .4, LEVEL)
                if k % 3 == 0 and filter.at(t, LEVEL):
                    if filter.reference is not None:
                        filter.seen(t, 1 + rng.normal(0, .015), .0015)
                    if k % 30 == 0:
                        filter.mark()
            ends.append(filter.at(t, LEVEL)[0] / .4 - 1)
        self.assertLess(abs(np.mean(ends)), .04, ends)

    def test_a_lost_reference_falls_back(self):
        filter = HeightFilter()
        fly_seen(filter, climb(1.5), 20., lambda t: 0.)
        filter.reference = None
        self.assertIsNone(filter.seen(20., 1., .001))
        self.assertIsNotNone(filter.at(20., LEVEL))

    def test_a_nonsense_picture_never_puts_the_drone_under_the_ground(self):
        for ratio in (-5., 0., .01, 50.):
            filter = HeightFilter()
            fly_seen(filter, climb(1.5), 20., lambda t: 0.)
            for _ in range(5):
                filter.mark()
                filter.seen(filter.time, ratio, .0001)
                self.assertTrue(np.isfinite(filter.state).all() and np.isfinite(filter.cov).all())
                self.assertGreater(min(filter.state[0], filter.state[5]), 0, ratio)

    def test_looking_does_not_disturb(self):
        """The app asks for the height now, while an older picture is still being worked on."""
        filter = HeightFilter()
        fly_seen(filter, climb(1.5), 20., lambda t: 0.)
        before = filter.time
        self.assertAlmostEqual(filter.look(19.99, LEVEL)[0], 1.5, delta=.1)
        self.assertEqual(filter.time, before)


if __name__ == "__main__":
    unittest.main()
