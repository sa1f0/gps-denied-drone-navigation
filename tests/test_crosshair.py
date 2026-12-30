import math
import unittest

import cv2
import numpy as np

from localnav.crosshair import CrosshairFinder, Sightings, crosshair_image
from localnav.geometry import body_to_ned

CAMERA = np.array([[985., 0, 640], [0, 985., 360], [0, 0, 1]])
MOUNT = np.array([[0, -1., 0], [1., 0, 0], [0, 0, 1.]])     # Top of the photo is forward.
SCALE = .004                                                # Metres per pixel of the drawn ground.


def ground(spot=None, turn=0., seed=1, side=.3):
    rng = np.random.default_rng(seed)
    image = cv2.resize(rng.normal(115, 28, (300, 300)).astype(np.float32), (1500, 1500), interpolation=cv2.INTER_CUBIC)
    for _ in range(900):
        x, y = rng.integers(0, 1500, 2)
        cv2.circle(image, (int(x), int(y)), int(rng.integers(2, 9)), float(rng.integers(30, 230)), -1, cv2.LINE_AA)
    if spot is not None:
        n = round(side / SCALE)
        m = cv2.getRotationMatrix2D(((n - 1) / 2, (n - 1) / 2), turn, 1)
        m[:, 2] += [750 + spot[1] / SCALE - (n - 1) / 2, 750 + spot[0] / SCALE - (n - 1) / 2]
        sheet = cv2.warpAffine(crosshair_image(n).astype(np.float32), m, (1500, 1500), flags=cv2.INTER_AREA)
        mask = cv2.warpAffine(np.ones((n, n), np.float32), m, (1500, 1500))
        image = image * (1 - mask) + sheet * mask
    return np.clip(image, 0, 255).astype(np.uint8)


def photo(image, rotation, height, noise=4):
    to_ground = np.array([[0, SCALE, -750 * SCALE], [SCALE, 0, -750 * SCALE], [0, 0, 1]])
    m = CAMERA @ rotation.T @ np.array([[1., 0, 0], [0, 1., 0], [0, 0, height]]) @ to_ground
    view = cv2.warpPerspective(image, m, (1280, 720), flags=cv2.INTER_AREA)
    return np.clip(view + np.random.default_rng(2).normal(0, noise, view.shape), 0, 255).astype(np.uint8)


class CrosshairTest(unittest.TestCase):
    def setUp(self):
        self.finder = CrosshairFinder()

    def test_finds_it_at_any_heading_and_lean(self):
        for spot, turn, yaw, roll, pitch, height in (((.2, -.3), 0, 0, 0, 0, 1.5), ((-.1, .2), 33, 70, 4, -5, 1.5),
                                                     ((.1, .1), 61, 200, -6, 3, 1.8), ((0, .2), 80, 310, 2, 2, 1.2)):
            rotation = body_to_ned(*map(math.radians, (roll, pitch, yaw))) @ MOUNT
            found = self.finder.find(photo(ground(spot, turn), rotation, height), CAMERA, rotation, height)
            self.assertIsNotNone(found, (spot, turn))
            self.assertLess(np.linalg.norm(found[0] - spot), .02, (spot, turn, found))

    def test_a_small_height_error_is_no_problem(self):
        rotation = body_to_ned(0, 0, .5) @ MOUNT
        found = self.finder.find(photo(ground((.2, .2), 20), rotation, 1.5), CAMERA, rotation, 1.6)
        self.assertLess(np.linalg.norm(found[0] - [.2, .2]), .05)

    def test_never_sees_one_on_plain_ground(self):
        rotation = body_to_ned(0, 0, .3) @ MOUNT
        for seed in range(12):
            self.assertIsNone(self.finder.find(photo(ground(seed=seed), rotation, 1.5), CAMERA, rotation, 1.5), seed)

    def test_ignores_a_white_square_a_wrong_size_and_a_cut_off_one(self):
        rotation = body_to_ned(0, 0, 0) @ MOUNT
        plain = ground()
        plain[720:795, 720:795] = 245
        self.assertIsNone(self.finder.find(photo(plain, rotation, 1.5), CAMERA, rotation, 1.5))
        self.assertIsNone(self.finder.find(photo(ground((0, 0), side=.6), rotation, 1.5), CAMERA, rotation, 1.5))
        self.assertIsNone(self.finder.find(photo(ground((0, .97)), rotation, 1.5), CAMERA, rotation, 1.5))

    def test_one_or_two_sightings_are_not_enough(self):
        seen = Sightings()
        self.assertEqual([seen.add((x, 0)) for x in (0, 3, .02, 1, .04, 2, .01)], [None] * 7)
        self.assertLess(np.linalg.norm(seen.add((.03, 0))), .05)


if __name__ == "__main__":
    unittest.main()
