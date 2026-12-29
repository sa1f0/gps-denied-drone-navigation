"""Check printable tag tiles, and calibration from rendered photos with a known camera."""
from collections import Counter
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

import cv2
import numpy as np

from localnav.field_replay import NADIR_TO_BODY
from localnav.ground_targets import camera_pose, path_layout
from localnav.tag_tiles import (Calibration, CalibrationError, calibrate, distance_difference, find_tiles, save_stl,
                                tile_mm, tile_picture, tile_solids)
from tools.camera.calibrate_from_tiles import still_moments

SIZE = (1280, 720)
FOCAL = 1000.
TRUTH = Calibration(SIZE, np.array([FOCAL, FOCAL * 1.001, 652., 351., .03, -.06, .0005, -.0005]), 0, {}, {}, {})
STEP_MM = .4                 # Black stands this far above white.


class Floor:
    """Tiles lying at random, each with its own small tilt, over a textured floor."""

    def __init__(self, count=9, seed=1, tilt_mm=.3):
        rng = np.random.default_rng(seed)
        self.width = tile_mm(100.) / 1000
        self.pictures = [cv2.GaussianBlur(tile_picture(i), (0, 0), .6) for i in range(count)]
        spots = [(x, y) for y in (-.3, 0, .3) for x in (-.55, 0, .55)][:count]
        self.poses = []
        for x, y in spots:
            turn = cv2.Rodrigues(np.r_[rng.normal(0, tilt_mm / 125, 2), rng.uniform(-3, 3)])[0]
            self.poses.append((turn, np.array([x + rng.uniform(-.08, .08), y + rng.uniform(-.06, .06), 0])))
        texture = rng.integers(60, 200, (300, 300)).astype(np.uint8)
        self.texture = cv2.GaussianBlur(cv2.resize(texture, (2400, 2400), interpolation=cv2.INTER_CUBIC), (5, 5), 0)
        grid = np.stack(np.meshgrid(*(np.arange(n * 2) / 2 - .25 for n in SIZE)), -1).reshape(-1, 1, 2)
        rays = cv2.undistortPoints(grid, TRUTH.matrix, TRUTH.distortion).reshape(-1, 2)
        self.rays = np.column_stack((rays, np.ones(len(rays)))).astype(np.float32)
        self.shape = SIZE[1] * 2, SIZE[0] * 2

    def photo(self, rotation, position, rng, blur=.8, noise=3.):
        centre, rays = -rotation.T @ position, self.rays @ rotation.astype(np.float32)
        ground = centre - (centre[2] / rays[:, 2:]) * rays
        pixels = ((ground[:, :2] + 1.5) * 800).astype(np.float32).reshape(*self.shape, 2)
        image = cv2.remap(self.texture, pixels, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        for (turn, spot), picture in zip(self.poses, self.pictures):
            near = (np.abs(ground[:, :2] - spot[:2]) < .1).all(1).reshape(self.shape)
            if not near.any():
                continue
            down, across = np.flatnonzero(near.any(1)), np.flatnonzero(near.any(0))
            part = slice(down[0], down[-1] + 1), slice(across[0], across[-1] + 1)
            start, local = turn.T @ (centre - spot), rays.reshape(*self.shape, 3)[part].reshape(-1, 3) @ turn
            shape = image[part].shape
            layers = []
            for height in (0., -STEP_MM / 1000):               # z points into the floor.
                hit = start[:2] + ((height - start[2]) / local[:, 2])[:, None] * local[:, :2]
                hit = (hit / self.width + .5) * picture.shape[0] - .5
                layers.append(cv2.remap(picture, hit.astype(np.float32).reshape(*shape, 2), None, cv2.INTER_LINEAR,
                                        borderValue=255))
                if not height:
                    inside = ((hit > -.5) & (hit < picture.shape[0] - .5)).all(1).reshape(shape)
            image[part] = np.where(inside, np.minimum(*layers), image[part])     # Raised black hides white behind it.
        image = cv2.GaussianBlur(cv2.resize(image.astype(np.float32), SIZE, interpolation=cv2.INTER_AREA), (0, 0), blur)
        return np.clip(image + rng.normal(0, noise, image.shape), 0, 255).astype(np.uint8)


def random_view(rng, tilt_deg):
    a, tilt = rng.uniform(0, 2 * np.pi), np.radians(rng.uniform(.3, 1) * tilt_deg)
    rotation = cv2.Rodrigues(tilt * np.array([np.cos(a), np.sin(a), 0]))[0] @ cv2.Rodrigues(np.array([0, 0, rng.uniform(-3, 3)]))[0]
    aim = np.array([rng.uniform(-.4, .4), rng.uniform(-.25, .25), 0])
    return rotation, np.array([0, 0, rng.uniform(.95, 1.5)]) - rotation @ aim


def photos(count, tilt_deg=38, seed=1, **options):
    rng, floor = np.random.default_rng(seed), Floor(seed=seed)
    return [find_tiles(floor.photo(*random_view(rng, tilt_deg), rng, **options)) for _ in range(count)]


class TagTilesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.photos = photos(24)

    def test_solids_are_closed_and_true_size(self):
        for identity in (0, 6, 17):
            volumes = {}
            for name, triangles in tile_solids(identity).items():
                edges = Counter()
                for t in np.round(triangles, 4).tolist():
                    p = [tuple(v) for v in t]
                    edges.update([(p[0], p[1]), (p[1], p[2]), (p[2], p[0])])
                self.assertTrue(all(n == 1 and edges[(b, a)] == 1 for (a, b), n in list(edges.items())), name)
                volumes[name] = np.einsum("ij,ij->", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])) / 6
                np.testing.assert_allclose(triangles[..., :2].max((0, 1)), 125.)
            self.assertAlmostEqual(volumes["white"] + volumes["black"], 125 * 125 * 2.4, places=3)

    def test_printed_solid_reads_as_the_right_tag_from_above(self):
        for identity in (0, 5, 12):
            image = np.full((560, 560), 235, np.uint8)
            triangles = tile_solids(identity)["tile"]
            for t in triangles[(np.ptp(triangles[..., 2], axis=1) == 0) & (triangles[:, 0, 2] > 2.2)]:
                points = np.column_stack((t[:, 0], 125 - t[:, 1])) * 4 + 30       # Bed +y is up the picture.
                cv2.fillConvexPoly(image, np.rint(points * 16).astype(np.int32), 25, shift=4)
            found = find_tiles(image)
            self.assertEqual(list(found), [identity])
            np.testing.assert_allclose(found[identity], np.array([[80, 80], [480, 80], [480, 480], [80, 480]]), atol=1.5)

    def test_stl_file_round_trips(self):
        triangles = tile_solids(1)["black"]
        with TemporaryDirectory() as folder:
            save_stl(triangles, Path(folder) / "a.stl")
            data = (Path(folder) / "a.stl").read_bytes()
        self.assertEqual(len(data), 84 + 50 * len(triangles))
        self.assertEqual(int.from_bytes(data[80:84], "little"), len(triangles))

    def test_calibration_from_rendered_photos(self):
        result = calibrate(self.photos, SIZE)
        self.assertLess(abs(distance_difference(TRUTH, result)), .004)
        self.assertLess(result.rms_px, .5)
        self.assertEqual(len(result.tiles), 9)

    def test_wrong_starting_lens_gives_the_same_answer(self):
        first, second = (calibrate(self.photos, SIZE, hfov_deg=h) for h in (55, 78))
        self.assertLess(abs(distance_difference(first, second)), 1e-4)

    def test_solved_floor_distance_matches_a_tape(self):
        a, b, distance = calibrate(self.photos, SIZE).farthest_tiles()
        poses = Floor(seed=1).poses
        self.assertAlmostEqual(distance, np.linalg.norm(poses[a][1] - poses[b][1]), delta=.002)

    def test_a_moved_tile_photo_is_rejected(self):
        shaken = [dict(p) for p in self.photos]
        rng = np.random.default_rng(2)
        shaken[3] = {n: c + rng.normal(0, 6, 2) for n, c in shaken[3].items()}
        result = calibrate(shaken, SIZE)
        self.assertIn(3, result.rejected)
        self.assertLess(abs(distance_difference(TRUTH, result)), .004)

    def test_video_gives_one_frame_per_pause(self):
        base, frames = {0: np.zeros((4, 2)), 1: np.ones((4, 2))}, []
        for pause in range(3):
            frames += [{n: c + 100 * pause + .1 * (i % 2) for n, c in base.items()} for i in range(8)]
            frames += [{n: c + 100 * pause + 20 * i for n, c in base.items()} for i in range(1, 5)]
        chosen = still_moments(frames)
        self.assertEqual([i // 12 for i in chosen], [0, 1, 2])
        self.assertTrue(all(i % 12 < 8 for i in chosen))

    def test_a_tile_on_the_path_gives_the_camera_position(self):
        layout, scale = path_layout(8., 1., .25, .1), 1000       # Forward is up the picture.
        ground = np.full((2000, 2000), 140, np.uint8)
        for identity in (2, 3):
            picture = cv2.resize(tile_picture(identity), (125, 125), interpolation=cv2.INTER_AREA)
            x, y = layout["targets"][identity]
            top, left = round(1000 - (x - 2.5) * scale - 62.5), round(1000 + y * scale - 62.5)
            ground[top:top + 125, left:left + 125] = picture
        height, camera = 1.5, np.array([[FOCAL, 0, 639.5], [0, FOCAL, 359.5], [0, 0, 1.]])
        # Camera over 2.4 m forward and 0.1 m right, top of the picture pointing forward.
        to_camera = np.array([[1 / scale, 0, -1. - .1], [0, 1 / scale, -1. - (2.5 - 2.4)], [0, 0, height]])
        image = cv2.warpPerspective(ground, camera @ to_camera, SIZE)
        pose = camera_pose(image, layout, camera, NADIR_TO_BODY)
        self.assertEqual(pose["ids"], [2])             # Tile 3 is just outside the picture.
        np.testing.assert_allclose(pose["position"], [2.4, .1], atol=.01)
        self.assertAlmostEqual(pose["height"], height, delta=.02)

    def test_too_few_photos_is_explained(self):
        with self.assertRaisesRegex(CalibrationError, "At least 8"):
            calibrate(self.photos[:4], SIZE)


if __name__ == "__main__":
    unittest.main()
