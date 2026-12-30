"""Check maps made from rendered flights whose true camera positions are known."""
import math
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from localnav.ground_mapper import MapperConfig, View, build, mosaic
from tests.test_flow_odometry import CAMERA, SIZE, camera_rotation, make_ground, render


def flight(ground, count=44, seed=1, sensors=True):
    """A loop of about 6 m that ends where it began, with sensor errors and drifting flow."""
    rng = np.random.default_rng(seed)
    views, true, drift = [], [], np.zeros(2)
    for i in range(count):
        a = 2 * math.pi * i / (count - 6)
        place = np.array([1.2 * math.sin(a), 1.2 - 1.2 * math.cos(a)])
        roll, pitch, yaw, height = *rng.normal(0, .03, 2), .3 * math.sin(a), 1.4 + .1 * math.sin(2 * a)
        image = render(ground, *place, height, camera_rotation(roll, pitch, yaw))
        drift += rng.normal(.012, .004, 2)
        told = camera_rotation(roll + rng.normal(0, .01), pitch + rng.normal(0, .01), yaw + .03) if sensors else camera_rotation()
        views.append(View(str(i), np.repeat(image[..., None], 3, 2), told, height * 1.03 if sensors else 1.4,
                          place + drift if sensors else None))
        true.append(place)
    return views, np.array(true)


def fitted_error(found, true):
    """Largest error after the best shift, turn and size."""
    a, b = (p[:, 0] + 1j * p[:, 1] for p in (found, true))
    a, b = a - a.mean(), b - b.mean()
    scale = np.vdot(a, b) / np.vdot(a, a)
    return np.abs(scale * a - b).max(), abs(scale)


class MapperTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ground = make_ground()
        cls.config = MapperConfig(points=800, kept_points=25)

    def test_coming_back_removes_the_drift(self):
        views, true = flight(self.ground)
        before = fitted_error(np.array([v.position for v in views]), true)[0]
        solution, _, report = build(views, CAMERA, self.config)
        after, scale = fitted_error(solution.poses[:, :2], true)
        self.assertGreater(before, .1)
        self.assertLess(after, .03)
        self.assertAlmostEqual(scale, 1., delta=.05)
        self.assertGreater(report["far_links"], 3)

    def test_works_from_pictures_alone(self):
        views, true = flight(self.ground, sensors=False)
        config = MapperConfig(points=800, kept_points=25, tilt_sigma=.1, yaw_sigma=2., height_sigma=.5)
        solution, _, report = build(views, CAMERA, config, known_pose=False)
        self.assertEqual(report["placed"], len(views))
        self.assertLess(fitted_error(solution.poses[:, :2], true)[0], .05)

    def test_picture_is_north_up_and_the_right_size(self):
        views, _ = flight(self.ground, sensors=False)
        views = views[:6]
        solution, _, _ = build(views, CAMERA, self.config, known_pose=False)
        picture, centre, metres, seen = mosaic(solution, .01)
        self.assertEqual(picture.shape[:2], seen.shape)
        spot = solution.ground(0, [[SIZE[0] / 2, SIZE[1] / 2]])[0]
        row = (centre[0] - spot[0]) / metres + picture.shape[0] / 2 - .5
        col = (spot[1] - centre[1]) / metres + picture.shape[1] / 2 - .5
        patch = picture[int(row) - 3:int(row) + 4, int(col) - 3:int(col) + 4].mean()
        source = views[0].image[SIZE[1] // 2 - 8:SIZE[1] // 2 + 8, SIZE[0] // 2 - 8:SIZE[0] // 2 + 8].mean()
        self.assertAlmostEqual(patch, source, delta=25)

    def test_saved_photos_land_on_the_right_part_of_the_map(self):
        from tools.mapping.build_ground_map import save, save_photos
        views = flight(self.ground, sensors=False)[0][:6]
        solution, _, report = build(views, CAMERA, self.config, known_pose=False)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            save(solution, dict(report), folder, .01)
            save_photos(solution, folder, size=SIZE)
            picture = cv2.imread(str(folder / "map.png"))
            with np.load(folder / "photos.npz") as saved:
                self.assertEqual(len(saved["image"]), 6)
                for image, matrix in zip(saved["image"], saved["H"]):
                    seen = cv2.warpPerspective(picture, np.linalg.inv(matrix), SIZE)
                    inner = np.s_[20:-20, 20:-20, 0]
                    soft = [cv2.GaussianBlur(x, (0, 0), 3)[inner].ravel() for x in (image, seen)]
                    self.assertGreater(np.corrcoef(*soft)[0, 1], .9)

    def test_marks_give_a_video_map_its_size_and_direction(self):
        from tools.mapping.build_ground_map import fit_marks
        views = flight(self.ground, sensors=False)[0][:8]
        solution, _, _ = build(views, CAMERA, self.config, known_pose=False)
        # The camera centre is over these spots, moved, turned and stretched as a survey would see them.
        turn = 2 * np.exp(.7j)
        middle = [(SIZE[0] - 1) / 2, (SIZE[1] - 1) / 2]
        seen, spots = [], {}
        for i in (0, 3, 5, 7):
            views[i].seconds = i / 4
            place = turn * complex(*solution.ground(i, [middle])[0]) + 3 - 1j
            spots[str(i)] = [place.real, place.imag]
            seen.append(dict(seconds=i / 4, id=str(i), u=middle[0], v=middle[1]))
        for i, view in enumerate(views):
            view.seconds = i / 4
        spots["5"][0] += .1   # A wrong mark that isn't used for fitting must show up as an error.
        to_map, report = fit_marks(solution, dict(north_east_m=spots, fit=["0", "3", "7"], seen=seen), 1.)
        self.assertAlmostEqual(report["check_largest_m"], .1, delta=1e-6)
        self.assertAlmostEqual(report["metres_per_unit"], 2., delta=1e-6)
        moved = to_map[:, :2] @ solution.ground(0, [middle])[0] + to_map[:, 2]
        np.testing.assert_allclose(moved, spots["0"], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
