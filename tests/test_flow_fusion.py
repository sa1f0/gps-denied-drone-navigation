"""Check the filter that joins optical flow with late map matches."""
import asyncio
from concurrent.futures import Future
import math
from types import SimpleNamespace
import unittest

import numpy as np

from localnav.flow_fusion import FlowMapFilter
from localnav.flow_odometry import Estimate
from localnav.fused_runtime import FusedRuntime, MapMatcher

MAP = np.array([40., -7.])   # Where the flight starts on the map.


def path(t):
    """Loops of about 8 m, starting at zero."""
    return np.array([2 * math.sin(.25 * t), 2 - 2 * math.cos(.25 * t)])


def fly(seconds=60, scale=1.04, heading=2., delay=1., every=1., wrong=(), maps=True, noise=.08, blind=(), seed=1,
        where=path, config=None):
    """Flow with a wrong height and heading, and matches that arrive late. Returns filter and errors."""
    rng, f = np.random.default_rng(seed), FlowMapFilter(config)
    c, s = np.cos(np.radians(heading)), np.sin(np.radians(heading))
    skew = scale * np.array([[c, -s], [s, c]])
    late, rows, last, key = [], [], np.zeros(2), 0
    for i in range(int(seconds * 20)):
        t = i / 20
        true = where(t)
        seen = skew @ true
        if np.linalg.norm(seen - last) > .4:
            last, key = seen, key + 1
        ok = not any(a <= t < b for a, b in blind)
        out = f.flow(Estimate(t, "tracking", seen if ok else np.zeros(2), np.zeros(2), 0., 90 if ok else -1, 0, "", key, ok))
        if maps and i and i % int(every * 20) == 0:
            n = i // int(every * 20)
            place = true + MAP + rng.normal(0, noise, 2) + ([3., -4.] if n in wrong else [0., 0.])
            late.append((t + delay, t, place))
        while late and late[0][0] <= t:
            _, taken, place = late.pop(0)
            rows.append(f.match(taken, *place, .1))
        rows.append((t, np.linalg.norm(out.position - true),
                     np.linalg.norm(f.map_position - true - MAP) if f.locked else math.nan, f.sigma_m))
    actions = [r for r in rows if isinstance(r, str)]
    return f, np.array([r for r in rows if not isinstance(r, str)]), actions


class FilterTest(unittest.TestCase):
    def test_flow_alone_passes_through(self):
        f, rows, _ = fly(maps=False, scale=1., heading=0.)
        self.assertLess(rows[:, 1].max(), 1e-9)
        self.assertFalse(f.locked)

    def test_matches_remove_height_and_heading_errors(self):
        alone, together = fly(maps=False)[1], fly()
        f, rows, _ = together
        self.assertGreater(alone[:, 1].max(), .15)
        self.assertLess(rows[rows[:, 0] > 20, 2].max(), .12)
        self.assertAlmostEqual(math.degrees(f.state[2]), -2., delta=1.)
        self.assertAlmostEqual(1 + f.state[3], 1 / 1.04, delta=.02)

    def test_delay_doesnt_matter_because_the_past_is_corrected(self):
        quick, slow = fly(delay=.05)[1], fly(delay=2.)[1]
        late = slow[:, 0] > 20
        self.assertLess(abs(slow[late, 2].mean() - quick[late, 2].mean()), .02)

    def test_single_wrong_matches_are_refused(self):
        f, rows, actions = fly(wrong=(10, 20, 21, 35))
        self.assertEqual(actions.count("refused"), 4)
        self.assertLess(rows[rows[:, 0] > 5, 2].max(), .3)

    def test_wrong_first_match_does_not_lock(self):
        f, rows, actions = fly(wrong=(1,))
        self.assertEqual(actions[:3], ["waiting", "waiting", "locked"])
        self.assertLess(rows[rows[:, 0] > 20, 2].max(), .15)

    def test_recovers_after_flow_was_blind_and_moved_wrongly(self):
        f, rows, _ = fly(blind=((20, 26),))
        self.assertLess(rows[rows[:, 0] > 35, 2].max(), .15)

    def test_repeated_agreement_replaces_a_wrong_position(self):
        f, _, _ = fly(seconds=20)
        wrong = f.map_position + [2., 0.]
        actions = [f.match(f.previous.time, *wrong, .1) for _ in range(3)]
        self.assertEqual(actions, ["refused", "refused", "locked"])
        np.testing.assert_allclose(f.map_position, wrong, atol=.02)

    def test_reported_error_covers_the_real_error(self):
        inside = []
        for seed in range(12):
            rows = fly(seed=seed, noise=.1)[1]
            late = rows[rows[:, 0] > 15]
            inside.append((late[:, 2] < 3 * late[:, 3]).mean())
        self.assertGreater(np.mean(inside), .95)

    def test_hovering_sends_no_jumps(self):
        f, sent = FlowMapFilter(), []
        rng = np.random.default_rng(2)
        for i in range(1200):
            e = Estimate(i / 20, "tracking", np.zeros(2), np.zeros(2), 0., 90, 0, "", 0, True)
            sent.append(f.flow(e).position)
            if i > 20 and i % 20 == 0:
                f.match(i / 20 - 1, *(MAP + rng.normal(0, .08, 2)), .1)
        steps = np.linalg.norm(np.diff(sent, axis=0), axis=1)
        self.assertLessEqual(steps.max(), .3 / 20 + 1e-9)
        self.assertLess(np.linalg.norm(sent, axis=1).max(), .2)

    def test_old_and_early_matches_are_ignored(self):
        f = FlowMapFilter()
        self.assertEqual(f.match(1., 0., 0., .1), "too_old")
        f, _, _ = fly(seconds=20)
        self.assertEqual(f.match(2., 0., 0., .1), "too_old")


class SearchTest(unittest.TestCase):
    """Which map tiles are checked, with a matcher that accepts only the tile in `right`."""

    def setUp(self):
        self.m = m = MapMatcher.__new__(MapMatcher)
        m.tiles = [dict(id=i, north_east_bounds_m=[1., i - .5, -1., i + .5]) for i in range(12)]
        m.candidates, m.tried, self.seen, self.right = 5, set(), [], {9}
        m.retriever = SimpleNamespace(search=lambda image, k: [(t, 0.) for t in m.tiles[:k]])

        def match(image, tile, *_):
            self.seen.append(tile["id"])
            return SimpleNamespace(inliers=90, inlier_ratio=.95) if tile["id"] in self.right else None
        m.registrar = SimpleNamespace(describe=lambda image: None, match=match, choose=lambda f: next(filter(None, f), None))

    def look(self, guess=None):
        self.seen.clear()
        return self.m._search(None, 1.5, {}, (0, 0, 0), guess)[0]

    def test_a_good_guess_needs_one_tile(self):
        self.assertTrue(self.look((0., 9.1)))
        self.assertEqual(self.seen, [9])

    def test_without_a_guess_every_tile_is_tried_in_turn(self):
        self.assertIsNone(self.look())
        self.assertEqual(self.seen, [0, 1, 2, 3, 4])
        self.assertTrue(self.look())
        self.assertEqual(self.seen, [5, 6, 7, 8, 9])

    def test_a_bad_guess_still_searches_the_rest(self):
        self.assertIsNone(self.look((0., 0.)))
        self.assertTrue(self.look((0., 0.)))


class RuntimeTest(unittest.TestCase):
    def test_flow_never_waits_for_the_matcher(self):
        fusion, asked = FlowMapFilter(), []
        pose = SimpleNamespace(height=1.5, angles=np.zeros(3), rotation=np.eye(3))
        pipeline = SimpleNamespace(fusion=fusion, ready=lambda t: True, orientation=lambda t: pose, rectify=lambda x: x,
            update=lambda t, image, p: fusion.flow(Estimate(t, "tracking", np.zeros(2), np.zeros(2), 0., 90, 0, "", 0, True)))
        now = [0.]

        def submit(*photo):
            asked.append((now[0], Future()))
            return asked[-1][1]
        runtime = FusedRuntime(pipeline, submit, clock=lambda: now[0])

        async def run():
            for i in range(1, 101):
                now[0] = i * .05
                if asked and now[0] - asked[-1][0] >= 1. and not asked[-1][1].done():
                    asked[-1][1].set_result(dict(found=True, north=40., east=-7., sigma_m=.1)) if len(asked) != 2 else \
                        asked[-1][1].set_exception(RuntimeError("matcher failed"))
                await runtime.process(dict(sequence=i, sensor_timestamp_ns=round(now[0] * 1e9), jpeg=b"\xff",
                                           host_received_monotonic_ns=round(now[0] * 1e9)))
        import cv2
        kept, cv2.imdecode = cv2.imdecode, lambda *a: np.zeros((4, 4), np.uint8)
        try:
            asyncio.run(run())
        finally:
            cv2.imdecode = kept
        self.assertEqual(runtime.counts["frames"], 100)
        self.assertGreaterEqual(len(asked), 4)
        self.assertEqual(runtime.counts["map_errors"], 1)
        self.assertTrue(fusion.locked)
        np.testing.assert_allclose(fusion.map_position, MAP, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
