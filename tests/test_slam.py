from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/mapping"))
from localnav import slam_map
from localnav.slam_map import Keyframe, Link, Place, SlamMap, plane
from localnav.slam_tracker import SlamTracker
from slam_bench import CAMERA, make_floor, view


def ring(count=90, radius=1.3):
    return [(radius * math.sin(a), radius * math.cos(a), 1.2, 0.) for a in np.linspace(0, 2 * math.pi, count)]


TRUE = np.concatenate([[0], np.cumsum(.3 + .2j * np.sin(np.arange(79)))])


def long_map(metric, steady):
    """A made-up map of 80 photos with noisy links and places, without any pictures."""
    noise, m, count = np.random.default_rng(4), SlamMap(metric=metric, steady=steady), len(TRUE)
    wobble = lambda size, n: noise.normal(0, size, n) + 1j * noise.normal(0, size, n)
    m.size, m.area, m.piece = (480, 270), 480 * 270, np.zeros(count, int)
    m.a, m.b = np.exp(wobble(.01, count)), TRUE + wobble(.03, count)
    m.a[0], m.b[0] = 1, 0
    m.lean, m.height = np.zeros(count, complex), np.ones(count)
    m.keyframes = [Keyframe(b"", np.eye(3), np.zeros(0), np.zeros(0), 0., .002, bool(i % 7)) for i in range(count)]
    for i in range(1, count):
        for j in {i - 1, max(0, i - 9)}:
            q = noise.uniform(-.4, .4, 30) + 1j * noise.uniform(-.3, .3, 30)
            m.links.append(Link(j, i, q + TRUE[i] - TRUE[j] + wobble(.002, 30), q))
        if i % 5 == 0:
            m.links.append(Link(i - 1, i, step=(1 + 0j, TRUE[i] - TRUE[i - 1]), sigma=(.02, .03)))
    return m


class SlamTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.floor, cls.other = make_floor(1), make_floor(2)
        cls.noise = np.random.default_rng(1)

    def look(self, spot, floor=None):
        image = view(self.floor if floor is None else floor, *spot)
        return np.clip(image + self.noise.normal(0, 3, image.shape), 0, 255).astype(np.uint8)

    def walk(self, tracker, spots, start=0., images=None):
        return [tracker.update(start + i / 10, self.look(s) if images is None else images[i]) for i, s in enumerate(spots)]

    def errors(self, places, spots):
        found, true = np.array([p.b for p in places]), np.array([complex(s[0], s[1]) for s in spots])
        return abs((found - found[0]) - (true - true[0]))

    def new(self, **options):
        return SlamTracker(CAMERA, height_m=1.2, **options)

    def test_a_loop_closes_and_the_map_keeps_its_size(self):
        t = self.new()
        places = self.walk(t, ring())
        self.assertTrue(all(p.known for p in places))
        self.assertGreater(t.map.counts["loops"], 0)
        self.assertLess(self.errors(places, ring()).max(), .1)
        self.assertLess(max(abs(np.log(abs(t.map.a)))), .05)
        self.assertLess(t.map.memory_mb() / len(t.map.keyframes), .3)

    def test_blurred_pictures_are_carried_by_flow(self):
        t, spots = self.new(), ring()[:50]
        images = [self.look(s) for s in spots]
        for i in range(15, 35):
            images[i] = cv2.blur(images[i], (17, 1))
        places = self.walk(t, spots, images=images)
        self.assertTrue(all(p.known for p in places))
        self.assertEqual(len(set(t.map.piece)), 1)
        self.assertLess(self.errors(places, spots).max(), .15)

    def test_found_again_after_the_camera_was_covered(self):
        t, spots = self.new(), ring()[:40]
        self.walk(t, spots)
        for i in range(12):
            covered = t.update(4 + i / 10, np.full((360, 640), 20, np.uint8))
        self.assertFalse(covered.known)
        place = t.update(5.5, self.look(spots[5]))
        self.assertTrue(place.known)
        self.assertLess(abs(place.b - complex(spots[5][0] - spots[0][0], spots[5][1] - spots[0][1])), .06)

    def test_another_place_gets_its_own_piece_and_joins_only_when_seen(self):
        t, spots = self.new(), ring()
        self.walk(t, spots[:20])
        self.walk(t, [], 0)
        far = self.walk(t, spots[45:65], 10.)
        self.assertNotEqual(far[-1].piece, 0)
        back = self.walk(t, spots[65:] + spots[:10], 12.)
        self.assertEqual(back[-1].piece, 0)
        self.assertEqual(t.map.counts["joins"], 1)
        self.assertLess(abs(back[-1].b - complex(spots[9][0] - spots[0][0], spots[9][1] - spots[0][1])), .1)

    def test_another_floor_is_never_placed_on_this_map(self):
        t = self.new()
        self.walk(t, ring()[:40])
        t.map.config = replace(t.map.config, max_keyframes=1)
        for spot in ring()[:40:8]:
            t.map.last, t.map.lost_for = Place("lost"), 0
            self.assertFalse(t.map.add(self.look(spot, self.other), plane(CAMERA, 1.2)).known)

    def test_places_out_of_reach_are_not_searched(self):
        """The camera can't get from one end of the map to the other without passing what lies between."""
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        spots = [(-3. + .1 * i, 0., 1.2, 0.) for i in range(61)]
        t = self.new(metric=True)
        for i, s in enumerate(spots):
            t.update(i / 10, self.look(s), SimpleNamespace(rotation=rotation, height=1.2))
        m, far_end = t.map, self.look(spots[0])
        before = m.last, m.seconds
        level = plane(CAMERA, 1.2, rotation)
        for waited, known in ((.1, False), (2., True)):        # 6 m in 0.1 s is impossible, in 2 s it isn't.
            m.last, m.seconds = before
            place = m.add(far_end, level, None, m.seconds + waited, height=1.2)
            self.assertEqual(place.known, known)
        self.assertLess(abs(place.b), .1)

    def test_without_a_height_nothing_is_out_of_reach_once_lost(self):
        t = self.new()
        self.walk(t, [(-3. + .1 * i, 0., 1.2, 0.) for i in range(61)])
        place = t.map.add(self.look((-3., 0., 1.2, 0.)), plane(CAMERA, 1.2), None, t.map.seconds + .1)
        self.assertTrue(place.known)
        self.assertLess(abs(place.b), .1)

    def test_only_places_the_drift_allows_are_in_reach(self):
        t = self.new()
        self.walk(t, [(-3. + .1 * i, 0., 1.2, 0.) for i in range(61)])
        m = t.map
        n = len(m.keyframes) - 1
        reach = lambda **more: m._in_reach(n, m._seen(n), m.keyframes[n].matrix, **more)
        self.assertAlmostEqual(m._ways(n)[0], 6., delta=.6)
        self.assertEqual((reach()[0], reach()[n], reach(leeway=6.)[0]), (False, True, True))
        # If the path had bent back unnoticed, the first photo could be anywhere within a large drift.
        m.config = replace(m.config, drift=1.)
        self.assertTrue(reach()[0])
        m.config = replace(m.config, drift=.2)
        m.links = [l for l in m.links if 0 not in (l.a, l.b)]      # Nobody knows where an unlinked piece lies.
        self.assertTrue(reach()[0])

    def test_a_missing_height_is_carried_on(self):
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        t, spots = self.new(metric=True), [(.05 * i, 0., 1.2 + .015 * min(i, 30), 0.) for i in range(50)]
        for i, s in enumerate(spots):    # The sensor stops reading above 1.3 m, the drone climbs to 1.65 m.
            place = t.update(i / 10, self.look(s), SimpleNamespace(rotation=rotation, height=s[2] if s[2] < 1.3 else None))
        self.assertLess(abs(place.b - 2.45), .15)

    def test_a_lean_the_pixhawk_does_not_know_of_does_not_bend_the_path(self):
        """A crooked mount makes flying forward look like turning. That must not add up from photo to photo."""
        lean = math.radians(3)
        spots = [(-3. + .08 * i, 0., 1.2, 0., lean) for i in range(75)]
        t, level = self.new(metric=True), np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]])
        places = [t.update(i / 10, self.look(s), SimpleNamespace(rotation=level, height=1.2)) for i, s in enumerate(spots)]
        self.assertTrue(all(p.known for p in places))
        self.assertLess(self.errors(places, spots).max(), .15)
        self.assertLess(max(abs(np.angle(p.a)) for p in places), math.radians(4))

    def test_a_wobbling_camera_is_worked_out(self):
        """The Pixhawk says level, the camera really leans up to 5 degrees either way."""
        spots = [(*s, math.radians(5) * math.sin(i / 2)) for i, s in enumerate(ring())]
        level, rms = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]]), {}
        images = [self.look(s) for s in spots]
        for sigma in (1e-6, .05):        # Believing the Pixhawk, and not quite believing it.
            t = self.new(metric=True)
            t.map.config = replace(t.map.config, lean_sigma=sigma)
            places = [t.update(i / 10, image, SimpleNamespace(rotation=level, height=1.2)) for i, image in enumerate(images)]
            self.assertTrue(all(p.known for p in places))
            found, true = np.array([p.b for p in places]), np.array([complex(s[0], s[1]) for s in spots])
            rms[sigma] = np.sqrt((abs(found - found.mean() - true + true.mean()) ** 2).mean())
        self.assertLess(rms[.05], .5 * rms[1e-6])

    def test_map_jobs_may_run_beside_flow(self):
        spots = ring()
        with ThreadPoolExecutor(1) as pool:
            t = self.new(run=lambda work: pool.submit(work))
            places = []
            for i, s in enumerate(spots):
                places.append(t.update(i / 10, self.look(s)))
                if i % 3 == 2 or i == 0:
                    t.collect(wait=True)
            t.collect(wait=True)
            image, metres, corner = pool.submit(t.picture, (400, 300)).result()
        self.assertTrue(all(p.known for p in places[1:]))
        self.assertLess(self.errors(places[1:], spots[1:]).max(), .1)
        self.assertGreater((image != 32).any(2).mean(), .2)

    def test_a_leaning_camera_is_noticed(self):
        t = self.new(steady=True)
        for i in range(60):
            t.update(i / 10, view(self.floor, .05 * i - 1.5, 0., 1.2, 0., math.radians(14)))
        self.assertTrue(t.map.tilted())
        straight = self.new(steady=True)
        self.walk(straight, ring()[:50])
        self.assertFalse(straight.map.tilted())

    def test_most_photos_are_followed_without_sift(self):
        """Following a saved photo is the quick way. It must be used, and be as exact as SIFT on every photo."""
        images, worst = [self.look(s) for s in ring()], {}
        for points in (0, 160):
            t = self.new()
            t.map.config = replace(t.map.config, follow_points=points)
            places = self.walk(t, ring(), images=images)
            self.assertTrue(all(p.known for p in places))
            worst[points] = self.errors(places, ring()).max()
            self.assertEqual(t.map.counts["followed"] > 60, points > 0)
        self.assertLess(worst[160], worst[0] + .03)

    def test_following_puts_a_wrong_guess_right_and_refuses_other_ground(self):
        t, matrix = self.new(), plane(CAMERA, 1.2)
        t.map.add(self.look((0., 0., 1.2, 0.)), matrix)
        gray = lambda image: cv2.resize(image, t.map.size, interpolation=cv2.INTER_AREA)
        small = t.map.keyframes[0].matrix
        guess = 1 + 0j, .13 + .04j       # The camera is really at 0.10 m north, 0.06 m east.
        found = t.map._follow(0, guess, gray(self.look((.10, .06, 1.2, 0.))), small)
        self.assertLess(abs(found.b - (.10 + .06j)), .006)
        self.assertIsNone(t.map._follow(0, guess, gray(self.look((.10, .06, 1.2, 0.), self.other)), small))
        self.assertIsNone(t.map._follow(0, (1 + 0j, 50 + 0j), gray(self.look((.10, .06, 1.2, 0.))), small))

    @unittest.skipIf(slam_map.sparse is None, "SciPy isn't installed")
    def test_maps_are_solved_the_same_with_and_without_scipy(self):
        solved = []
        for metric, steady in ((True, False), (False, True), (False, False)):
            for sparse in (slam_map.sparse, None):
                with mock.patch.object(slam_map, "sparse", sparse):
                    m = long_map(metric, steady)
                    m._solve()
                    solved.append((m.a, m.b, m.sigma(len(m.a) - 1)))
            (a, b, sigma), (a2, b2, sigma2) = solved[-2:]
            self.assertLess(abs(a - a2).max() + abs(b - b2).max(), 1e-8)
            self.assertAlmostEqual(sigma, sigma2, 8)
            self.assertLess(abs(b - TRUE).max(), .5)


if __name__ == "__main__":
    unittest.main()
