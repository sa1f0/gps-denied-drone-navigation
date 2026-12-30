import unittest

import numpy as np

from localnav.live_map import LiveMap, ground_width
from tests.test_flow_odometry import SIZE, camera_rotation, make_ground, render


def views(ground, spots, tilt=0., seed=0):
    rng = np.random.default_rng(seed)
    for north, east, height, yaw in spots:
        roll, pitch = rng.normal(0, tilt, 2)
        yield np.repeat(render(ground, north, east, height, camera_rotation(roll, pitch, yaw))[..., None], 3, 2)


def loop(count=60):
    """Around a square of 2 m and back over the start, turning and climbing a little."""
    corners = np.array([[0, 0], [2, 0], [2, 2], [0, 2], [0, 0], [.5, 0]], float)
    at = np.linspace(0, 5 - 1e-6, count)
    i, f = at.astype(int), (at % 1)[:, None]
    p = corners[i] * (1 - f) + corners[i + 1] * f
    return [(*q, 1.4 + .15 * np.sin(k / 9), .3 * np.sin(k / 12)) for k, q in enumerate(p)]


class LiveMapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ground = make_ground()

    def run_map(self, spots, **options):
        live = LiveMap(metres_per_pixel=ground_width(spots[0][2]) / 480)
        return live, [live.add(v, i / 5) for i, v in enumerate(views(self.ground, spots, **options))]

    def errors(self, live, places, spots):
        """Distance from the truth in metres. The first picture's heading is zero, so right is east and down is south."""
        found = np.array([p.b for p in places]) * live.metres_per_pixel
        true = np.array([s[1] - spots[0][1] - 1j * (s[0] - spots[0][0]) for s in spots])
        return abs(found - true)

    def test_follows_a_loop_and_closes_it(self):
        spots = loop()
        live, places = self.run_map(spots)
        self.assertNotIn("lost", [p.state for p in places])
        self.assertGreater(live.loops, 0)
        self.assertLess(self.errors(live, places, spots)[-1], .04)
        self.assertLess(len(live.keyframes), len(spots))

    def test_small_tilts_are_survived(self):
        spots = loop()
        live, places = self.run_map(spots, tilt=.03)
        self.assertLess(sum(p.state == "lost" for p in places), 3)
        self.assertLess(self.errors(live, places, spots)[-1], .15)

    def test_finds_itself_again_after_the_camera_was_covered(self):
        spots = loop(40)
        live, places = self.run_map(spots[:20])
        grey = np.full((*SIZE[::-1], 3), 120, np.uint8)
        self.assertEqual(live.add(grey).state, "lost")
        back = next(views(self.ground, [spots[3]]))
        states = [live.add(back) for _ in range(4)]
        self.assertNotEqual(states[-1].state, "lost")
        true = spots[3][1] - 1j * spots[3][0]
        self.assertLess(abs(states[-1].b * live.metres_per_pixel - true), .05)

    def test_another_place_is_not_glued_on(self):
        live, _ = self.run_map(loop(40)[:10])
        other = make_ground(seed=99)
        before = len(live.keyframes)
        for view in views(other, loop(40)[:5]):
            self.assertEqual(live.add(view).state, "lost")
        self.assertEqual(len(live.keyframes), before)

    def test_new_piece_is_joined_when_the_camera_comes_back(self):
        spots = loop()
        live, _ = self.run_map(spots[:14])
        for _ in range(3):
            live.add(np.full((*SIZE[::-1], 3), 120, np.uint8))
        places = [live.add(v) for v in views(self.ground, spots[26:])]    # Goes on somewhere it has never been.
        self.assertIn("new piece", [p.state for p in places])
        self.assertEqual(live.joins, 1)
        self.assertEqual(len(np.unique(live.piece)), 1)
        true = spots[-1][1] - 1j * spots[-1][0]
        self.assertLess(abs(places[-1].b * live.metres_per_pixel - true), .1)

    def test_picture_shows_the_ground(self):
        live, _ = self.run_map([(0, 0, 1.4, 0), (.2, 0, 1.4, 0), (.5, 0, 1.4, 0), (.8, 0, 1.4, 0)])
        picture, metres = live.picture((500, 700))
        self.assertEqual(picture.shape, (700, 500, 3))
        self.assertGreater((picture.max(2) != 32).mean(), .4)
        self.assertAlmostEqual(metres * 460, ground_width(1.4), delta=.6)


if __name__ == "__main__":
    unittest.main()
