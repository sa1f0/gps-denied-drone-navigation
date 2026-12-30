import math
import unittest

import cv2
import numpy as np

from localnav.ground_mapper import View, nadir
from localnav.strip_matcher import StripMatcher, join

STEP, F, SIZE = .01, 320., (400, 240)
CAMERA = np.array([[F, 0, (SIZE[0] - 1) / 2], [0, F, (SIZE[1] - 1) / 2], [0, 0, 1.]])


def ground():
    rng = np.random.default_rng(5)
    picture = np.full((900, 900), 120., np.float32)
    for cells, strength in ((30, 14), (150, 16), (450, 14)):
        picture += cv2.resize(rng.normal(0, strength, (cells, cells)).astype(np.float32), (900, 900), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(np.clip(picture, 1, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


GROUND = ground()   # 9 x 9 m, its middle at north 2, east 3
SPEC = dict(geometry=dict(width_px=900, height_px=900, width_m=9., height_m=9.), centre_north_east_m=[2., 3.])


def photo(north, east, height, yaw, believed=None, light=(1., 0.)):
    """What a level camera sees there. `believed` is the (position, height, yaw) the drone reports."""
    rotation = nadir(yaw=yaw)
    pixels = np.float64([[0, 0], [SIZE[0], 0], [SIZE[0], SIZE[1]], [0, SIZE[1]]])
    rays = np.column_stack([pixels, np.ones(4)]) @ np.linalg.inv(CAMERA).T @ rotation.T
    spots = np.array([north, east]) + height * rays[:, :2] / rays[:, 2:]
    on_map = np.column_stack([(spots[:, 1] - 3 + 4.5) / STEP, (2 + 4.5 - spots[:, 0]) / STEP])
    image = cv2.warpPerspective(GROUND, cv2.getPerspectiveTransform(np.float32(on_map), np.float32(pixels)), SIZE, flags=cv2.INTER_AREA)
    image = np.clip(image * light[0] + light[1] + np.random.default_rng(1).normal(0, 2, image.shape), 1, 255).astype(np.uint8)
    place, h, y = believed or ((north, east), height, yaw)
    return View("", image, nadir(yaw=y), h, np.array(place, float))


class StripMatcherTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = StripMatcher(SPEC, GROUND)

    def flight(self, drift=(0., 0.), turn=0., taller=1.):
        path = [(1.5 + .3 * i, 2.5 + .1 * i) for i in range(5)]
        return [photo(n, e, 1.5, .4, ((n + drift[0], e + drift[1]), 1.5 * taller, .4 + turn), (.8, 25)) for n, e in path], path[-1]

    def test_strip_has_every_photo_in_place(self):
        views, _ = self.flight()
        picture, (north, east) = join(views, CAMERA, STEP)
        row, col = round((2 + 4.5 - north) / STEP), round((east - 3 + 4.5) / STEP)
        truth = GROUND[row:row + picture.shape[0], col:col + picture.shape[1]] * .8 + 25
        seen = picture.max(2) > 0
        self.assertGreater(seen.sum() * STEP ** 2, 3.)
        self.assertLess(np.abs(picture[seen].astype(float) - truth[seen]).mean(), 8)

    def test_finds_position_despite_drift_heading_and_height_errors(self):
        views, true = self.flight(drift=(.6, -.5), turn=math.radians(6), taller=1.06)
        fix = self.matcher.find(views, CAMERA, views[-1].position)
        self.assertIsNotNone(fix)
        self.assertLess(math.hypot(fix.north - true[0], fix.east - true[1]), .05)
        self.assertAlmostEqual(fix.scale, 1 / 1.06, delta=.03)

    def test_wrong_guess_gives_no_position(self):
        views, true = self.flight()
        self.assertIsNone(self.matcher.find(views, CAMERA, (true[0] + 2.6, true[1] - 1.)))

    def test_plain_ground_gives_no_position(self):
        views, true = self.flight()
        for v in views:
            v.image = np.full_like(v.image, 120)
        self.assertIsNone(self.matcher.find(views, CAMERA, true))

    def test_too_long_a_strip_is_refused(self):
        views, _ = self.flight()
        views[0].position = np.array([500., 0.])
        with self.assertRaises(ValueError):
            join(views, CAMERA, STEP)


if __name__ == "__main__":
    unittest.main()
