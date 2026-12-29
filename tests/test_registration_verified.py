from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from localnav.geometry import camera_gsd
from localnav.registration import Registrar
from localnav.registration_verified import VerifiedRegistrar, two_way_pairs
from localnav.runtime import VisionRuntime

CAMERA = dict(hfov_deg=66., lever_frd_m=[0., 0., 0.])
MAP_PX, MAP_M, FRAME = 900, 18., (640, 480)


def ground(seed):
    rng = np.random.default_rng(seed)
    image = sum(cv2.resize(rng.normal(0, a, (n, n)).astype(np.float32), (MAP_PX, MAP_PX), interpolation=cv2.INTER_CUBIC)
                for n, a in ((30, 20), (110, 25), (300, 22)))
    return cv2.cvtColor(np.clip(image + 125, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def view(image, north, east, height, yaw=0.):
    """What a level camera sees from a known place."""
    w, h = FRAME
    gsd, px = camera_gsd(height, CAMERA["hfov_deg"], w), MAP_PX / MAP_M
    forward, right = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])  # north, east

    def on_map(x, y):
        n, e = np.array([north, east]) + right * (x - (w - 1) / 2) * gsd - forward * (y - (h - 1) / 2) * gsd
        return [(e + MAP_M / 2) * px - .5, (MAP_M / 2 - n) * px - .5]

    corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1]])
    A = cv2.getAffineTransform(corners, np.float32([on_map(*c) for c in corners]))
    return cv2.warpAffine(image, A, FRAME, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)


class VerifiedMatcher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        root = Path(cls.folder.name)
        cls.map = ground(1)
        for name, image in (("map", cls.map), ("other", ground(2))):
            cv2.imwrite(str(root / f"{name}.png"), image)
        spec = dict(geometry=dict(width_px=MAP_PX, height_px=MAP_PX, width_m=MAP_M, height_m=MAP_M))
        cls.tiles = {n: dict(id=n, image=f"{n}.png", pixel_transform=[0, 0, 1, 1]) for n in ("map", "other")}
        cls.new, cls.old = (kind(spec, cls.tiles.values(), root) for kind in (VerifiedRegistrar, Registrar))

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def locate(self, matcher, frame, height=5., names=("other", "map")):
        return matcher.localize(frame, [(self.tiles[n], 1.) for n in names], height, CAMERA)

    def test_finds_known_places_at_any_heading(self):
        for north, east, yaw in ((0, 0, 0), (2, -3, 1.), (-2.5, 1.5, 3.), (1, 3, -2)):
            fix = self.locate(self.new, view(self.map, north, east, 5., yaw))
            self.assertIsNotNone(fix)
            self.assertEqual(fix.tile_id, "map")
            self.assertLess(np.hypot(fix.north - north, fix.east - east), .05)

    def test_large_frames_keep_full_size_coordinates(self):
        frame = cv2.resize(view(self.map, 1, 2, 5.), None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        fix = self.locate(self.new, frame)
        self.assertLess(np.hypot(fix.north - 1, fix.east - 2), .05)

    def test_finds_faint_frame_that_the_original_misses(self):
        frame = cv2.GaussianBlur(view(self.map, 1, -1, 5.), (0, 0), 1.5)
        frame = np.clip(frame * .10 + 150, 0, 255).astype(np.uint8)
        self.assertIsNone(self.locate(self.old, frame))
        fix = self.locate(self.new, frame)
        self.assertIsNotNone(fix)
        self.assertLess(np.hypot(fix.north - 1, fix.east + 1), .1)

    def test_refuses_blank_unknown_wrong_height_and_repeated_ground(self):
        good = view(self.map, 0, 0, 5.)
        self.assertIsNone(self.locate(self.new, np.full_like(good, 128)))
        self.assertIsNone(self.locate(self.new, view(ground(3), 0, 0, 5.)))
        self.assertIsNone(self.locate(self.new, good, height=15.))
        self.assertIsNone(self.new.localize(good, [(self.tiles["map"], 1.)], 5., CAMERA, (.5, 0, 0)))

    def test_refuses_two_equally_good_places(self):
        frame = view(self.map, 0, -4.5, 3.)
        root = Path(self.folder.name)
        halves = []
        for i in (0, 1):
            cv2.imwrite(str(root / f"half{i}.png"), self.map[:, :450])
            halves.append(dict(id=f"half{i}", image=f"half{i}.png", pixel_transform=[450 * i, 0, 1, 1]))
        spec = dict(geometry=dict(width_px=MAP_PX, height_px=MAP_PX, width_m=MAP_M, height_m=MAP_M))
        matcher = VerifiedRegistrar(spec, halves, root)
        self.assertIsNotNone(matcher.localize(frame, [(halves[0], 1.)], 3., CAMERA))
        self.assertIsNone(matcher.localize(frame, [(h, 1.) for h in halves], 3., CAMERA))


class Pairs(unittest.TestCase):
    def test_agrees_with_checking_every_distance(self):
        rng = np.random.default_rng(6)
        words = np.abs(rng.normal(size=(120, 128))).astype(np.float32)
        query, tile = words[:80] + rng.normal(0, .12, (80, 128)).astype(np.float32), words[20:]
        query, tile = (x / np.linalg.norm(x, axis=1, keepdims=True) for x in (query, np.vstack([tile, tile[:5]])))
        gap = np.linalg.norm(query[:, None] - tile[None], axis=2)
        expected = [(i, j) for i, row in enumerate(gap) for j in [row.argmin()]
                    if row[j] < .8 * np.partition(row, 1)[1] and gap[:, j].argmin() == i
                    and gap[i, j] < .8 * np.partition(gap[:, j], 1)[1]]
        self.assertGreater(len(expected), 20)
        self.assertEqual(list(zip(*(x.tolist() for x in two_way_pairs(query, tile)))), expected)

    def test_too_few_points(self):
        for n, m in ((0, 5), (1, 5), (5, 1)):
            self.assertEqual(len(two_way_pairs(np.ones((n, 128), np.float32), np.ones((m, 128), np.float32))[0]), 0)


class NoAgreement(unittest.TestCase):
    def test_a_transform_without_any_agreeing_point_is_refused(self):
        rng = np.random.default_rng(1)
        image = cv2.GaussianBlur(rng.integers(0, 255, (300, 300, 3), np.uint8), (0, 0), 1.5)
        with tempfile.TemporaryDirectory() as folder:
            cv2.imwrite(folder + "/tile.png", image)
            tile = dict(id="a", image="tile.png", pixel_transform=[0, 0, 1, 1])
            spec = dict(geometry=dict(width_px=300, height_px=300, width_m=3., height_m=3.))
            for kind in (Registrar, VerifiedRegistrar):
                registrar = kind(spec, [tile], Path(folder))
                empty = lambda a, *_, **__: (np.eye(3), np.zeros((len(a), 1), np.uint8))
                with patch("cv2.findHomography", empty):
                    self.assertIsNone(registrar.match(image, tile, 2., dict(hfov_deg=73., lever_frd_m=[0, 0, 0])))


class Choice(unittest.TestCase):
    def test_original_stays_the_default(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "map.json"
            path.write_text('{"image": "x"}')

            class Retrieval:
                metadata = dict(map_sha256="x", tiles=[])

                def __init__(self, *_):
                    pass

            with patch("localnav.runtime.Retriever", Retrieval), patch("localnav.runtime.digest", return_value="x"), \
                 patch("localnav.runtime.Camera"), patch("localnav.runtime.Registrar") as old, \
                 patch("localnav.runtime.VerifiedRegistrar") as new:
                make = lambda **k: VisionRuntime(None, {}, map_path=path, output_dir=folder, publish=False, **k).close()
                make()
                self.assertEqual((old.call_count, new.call_count), (1, 0))
                make(matcher="verified")
                self.assertEqual((old.call_count, new.call_count), (1, 1))
                with self.assertRaises(ValueError):
                    make(matcher="newest")


if __name__ == "__main__":
    unittest.main()
