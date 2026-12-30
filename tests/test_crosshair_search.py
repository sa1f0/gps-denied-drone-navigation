import asyncio
import math
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from localnav.crosshair_search import CrosshairSearch, SearchRuntime, lanes


def fly(search, until=400., see=None, step=.1):
    t, way = 0., []
    while not search.finished and t < until:
        way.append(search.path(t).copy())
        if see:
            see(t, way[-1])
        t += step
    return np.array(way), t


class LanesTest(unittest.TestCase):
    def test_every_crosshair_in_the_area_is_wholly_in_one_photo(self):
        side, height, wide = 8., 1.5, 2 * 1.5 * math.tan(math.radians(33))
        way, _ = fly(CrosshairSearch(lanes(side, height, 66.)))
        for forward in np.linspace(-3.8, 3.8, 20):
            for right in np.linspace(-3.8, 3.8, 20):
                inside = (np.abs(way - (forward, right)) <= (wide * 9 / 32 - .15, wide / 2 - .15)).all(1)
                self.assertGreaterEqual(inside.sum(), 3, (forward, right))

    def test_stays_inside_the_area(self):
        self.assertLessEqual(np.abs(lanes(8., 1.5, 66.)).max(), 4.)
        self.assertEqual({r for _, r in lanes(1., 1.5, 66.)}, {0.})


class SearchTest(unittest.TestCase):
    def setUp(self):
        self.states = []
        self.options = dict(on_state=lambda state, place: self.states.append(state))

    def test_goes_to_the_crosshair_and_hovers(self):
        search = CrosshairSearch(lanes(8., 1.5, 66.), **self.options)
        way, t = fly(search, see=lambda t, at: t > 20 and search.seen((1., 2.)))
        self.assertEqual(self.states, ["FOUND", "GOING", "OVER", "DONE"])
        self.assertLess(np.linalg.norm(way[-100:] - (1, 2), axis=1).max(), .01)
        self.assertLess(t, 50)

    def test_finishes_the_map_first_when_asked(self):
        search = CrosshairSearch(lanes(8., 1.5, 66.), map_all=True, **self.options)
        way, t = fly(search, see=lambda t, at: 20 < t < 21 and search.seen((1., 2.)))
        self.assertGreater(t, 90)
        self.assertEqual(search.next, len(search.corners))
        self.assertLess(np.linalg.norm(way[-1] - (1, 2)), .01)

    def test_says_so_when_there_is_none(self):
        search = CrosshairSearch(lanes(8., 1.5, 66.), **self.options)
        fly(search)
        self.assertEqual((self.states, search.place), (["MISSING"], None))

    def test_never_jumps(self):
        search = CrosshairSearch(lanes(8., 1.5, 66.), **self.options)
        way, _ = fly(search, see=lambda t, at: t > 30 and search.seen((1. + (t > 40) * .3, 2.)))
        self.assertLessEqual(np.linalg.norm(np.diff(way, axis=0), axis=1).max(), .051)


class LookTest(unittest.TestCase):
    def look(self, find, times=1, estimate=(1., 2.)):
        """Runs the look by itself, with a fake finder."""
        places = []
        lens = type("Lens", (), dict(full=np.eye(3), __call__=lambda self, image: image))()
        pipeline = SimpleNamespace(lens=lens)
        runtime = SearchRuntime(pipeline, None, finder=SimpleNamespace(find=find), on_place=places.append)
        runtime.origin = np.array([.5, .5])
        jpeg = cv2.imencode(".jpg", np.zeros((8, 8), np.uint8))[1].tobytes()
        pose = SimpleNamespace(rotation=np.eye(3), height=1.5)
        for i in range(times):
            asyncio.run(runtime._look(jpeg, float(i), pose, SimpleNamespace(position=np.array(estimate))))
        return runtime, places

    def test_a_finder_that_crashes_is_only_counted(self):
        def crash(*_):
            raise RuntimeError("broken")
        runtime, places = self.look(crash, 3)
        self.assertEqual((runtime.counts["look_errors"], runtime.counts["looks"], places), (3, 0, []))

    def test_the_place_counts_from_where_the_search_began(self):
        runtime, places = self.look(lambda *_: (np.array([.1, -.2]), .9), 5)
        self.assertEqual((runtime.counts["sightings"], len(places)), (5, 1))
        np.testing.assert_allclose(places[0], (.6, 1.3))


if __name__ == "__main__":
    unittest.main()
