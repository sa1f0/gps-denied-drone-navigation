"""Check printable targets and the camera positions measured from them."""
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from localnav.field_replay import NADIR_TO_BODY
from localnav.geometry import body_to_ned
from localnav.ground_targets import (SHEET_M, camera_pose, draw_sheet, load_layout, path_layout, save_layout,
                                     save_pdf, target_mask)

SIZE = (1280, 720)
FOCAL = 1280 / (2 * math.tan(math.radians(33)))
CAMERA = np.array([[FOCAL, 0., 639.5], [0., FOCAL, 359.5], [0., 0., 1.]])
SCALE, MARGIN = 400, 1.5


def make_path_ground(layout, seed=5):
    """Textured ground in path coordinates, forward up the image and right across it."""
    length = max(x for x, _ in layout["targets"].values())
    rows, columns = int((length + 2 * MARGIN) * SCALE), int(2 * MARGIN * SCALE)
    rng = np.random.default_rng(seed)
    ground = np.full((rows, columns), 150, np.uint8)
    for _ in range(int(rows * columns / SCALE ** 2 * 60)):
        centre = int(rng.integers(0, columns)), int(rng.integers(0, rows))
        cv2.circle(ground, centre, int(rng.integers(3, 18)), int(rng.integers(20, 235)), -1)
    ground = cv2.GaussianBlur(ground, (3, 3), 0)
    for identity, (x, y) in layout["targets"].items():
        sheet = cv2.resize(draw_sheet(identity, layout["tag_m"]), (round(SHEET_M[0] * SCALE), round(SHEET_M[1] * SCALE)),
                           interpolation=cv2.INTER_AREA)
        h, w = sheet.shape
        top, left = round(rows - (x + MARGIN) * SCALE - h / 2), round((y + MARGIN) * SCALE - w / 2)
        ground[top:top + h, left:left + w] = sheet
    return ground


def render_path(ground, x, y, height, rotation, camera=CAMERA, size=SIZE):
    """`rotation` is camera to the path frame: forward, right, down."""
    rows = ground.shape[0]
    to_path = np.array([[0., -1 / SCALE, (rows - .5) / SCALE - MARGIN - x],
                        [1 / SCALE, 0., .5 / SCALE - MARGIN - y], [0., 0., height]])
    return cv2.warpPerspective(ground, camera @ rotation.T @ to_path, size, flags=cv2.INTER_LINEAR)


class GroundTargetsTest(unittest.TestCase):
    def test_layout_covers_the_path_and_round_trips(self):
        layout = path_layout(8.)
        points = np.array(list(layout["targets"].values()))
        self.assertEqual(len(points), 17)
        self.assertEqual((points[:, 0].min(), points[:, 0].max()), (0., 8.))
        self.assertEqual(set(points[:, 1]), {-.25, .25})
        with TemporaryDirectory() as folder:
            save_layout(layout, Path(folder) / "layout.json")
            self.assertEqual(load_layout(Path(folder) / "layout.json"), layout)

    def test_pdf_is_true_size_a4(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "targets.pdf"
            save_pdf(path_layout(1.), path)
            data = path.read_bytes()
        boxes = re.findall(rb"/MediaBox\s*\[\s*0 0 ([\d.]+) ([\d.]+)", data)
        self.assertEqual(len(boxes), 3)
        for width, height in boxes:
            self.assertAlmostEqual(float(width) / 72 * 25.4, 210, delta=.2)
            self.assertAlmostEqual(float(height) / 72 * 25.4, 297, delta=.2)

    def test_camera_position_from_rendered_targets(self):
        layout = path_layout(3.)
        ground = make_path_ground(layout)
        for x, y, height, roll, pitch, yaw in ((1.2, .05, 1.5, .05, -.04, .1), (.8, -.1, 1.4, 0., .06, -.2),
                                               (2., 0., 1.7, -.05, 0., math.pi)):
            rotation = body_to_ned(roll, pitch, yaw) @ NADIR_TO_BODY
            tilt = body_to_ned(0, 0, 1.1) @ rotation   # A compass heading unrelated to the path.
            pose = camera_pose(render_path(ground, x, y, height, rotation), layout, CAMERA, tilt)
            self.assertGreaterEqual(pose["targets"], 1)
            np.testing.assert_allclose(pose["position"], [x, y], atol=.01)
            self.assertAlmostEqual(pose["height"], height, delta=.03)
            np.testing.assert_allclose(pose["rotation"], rotation, atol=.03)

    def test_small_tape_errors_stay_small(self):
        layout = path_layout(3.)
        view = render_path(make_path_ground(layout), 1.2, 0., 1.5, NADIR_TO_BODY)
        rng = np.random.default_rng(2)
        for _ in range(20):
            taped = {i: tuple(np.add(p, rng.uniform(-.005, .005, 2))) for i, p in layout["targets"].items()}
            pose = camera_pose(view, layout | {"targets": taped}, CAMERA, NADIR_TO_BODY)
            np.testing.assert_allclose(pose["position"], [1.2, 0.], atol=.015)

    def test_unknown_or_missing_targets_give_no_position(self):
        layout = path_layout(1.)
        self.assertIsNone(camera_pose(np.full(SIZE[::-1], 127, np.uint8), layout, CAMERA, NADIR_TO_BODY))
        ground = make_path_ground(layout)
        view = render_path(ground, .5, 0, 1.5, NADIR_TO_BODY)
        self.assertIsNone(camera_pose(view, layout | {"targets": {90: (0., 0.)}}, CAMERA, NADIR_TO_BODY))

    def test_mask_hides_every_sheet(self):
        layout = path_layout(2.)
        plain = make_path_ground(layout | {"targets": {k: v for k, v in layout["targets"].items()}})
        view = render_path(plain, 1., 0., 1.5, NADIR_TO_BODY)
        pose = camera_pose(view, layout, CAMERA, NADIR_TO_BODY)
        mask = target_mask(SIZE, pose, layout, CAMERA)
        hidden = view.copy()
        hidden[mask == 0] = 127
        self.assertIsNone(camera_pose(hidden, layout, CAMERA, NADIR_TO_BODY))
        self.assertGreater((mask > 0).mean(), .7)


if __name__ == "__main__":
    unittest.main()
