import unittest

from localnav.grid_reachability import GridMotionPrior
from tools.grid.replay_grid_adjacency import evaluate


GRID = {f'{x}{y}': (x,y) for x in (0,4,8) for y in (0,4,8)}


class GridReachabilityTests(unittest.TestCase):
    def test_corner_can_only_reach_itself_and_its_neighbors_in_a_short_interval(self):
        prior = GridMotionPrior(GRID, max_speed_mps=1.)
        prior.start_at('00', 0.)
        self.assertEqual(prior.scope(.2).allowed, {'00','04','40','44'})
        self.assertEqual(prior.cell_gap('00','80'), 4.)
        self.assertAlmostEqual(prior.cell_gap('00','88'), 32**.5)

    def test_reachability_grows_with_elapsed_time_before_expiring(self):
        prior = GridMotionPrior(GRID, max_speed_mps=2., max_anchor_age_s=5., margin_m=0.)
        prior.start_at('00', 0.)
        self.assertNotIn('80', prior.scope(1.99).allowed)
        self.assertIn('80', prior.scope(2.).allowed)
        self.assertNotIn('88', prior.scope(2.5).allowed)
        self.assertEqual(prior.scope(5.).reason, 'anchor_expired')

    def test_only_verified_observations_establish_or_refresh_an_anchor(self):
        prior = GridMotionPrior(GRID, max_speed_mps=1.)
        prior.observe('00', 0.)
        prior.observe('00', 0.)
        self.assertEqual(prior.scope(.1).reason, 'no_confirmed_cell')
        prior.observe(None, .1)
        prior.observe('00', .2)
        prior.observe('00', .3)
        self.assertEqual(prior.scope(.4).anchor, '00')
        prior.observe('88', .4)
        self.assertEqual(prior.scope(.5).anchor, '00')
        prior.observe('40', .6)
        prior.observe('40', .7)
        self.assertEqual(prior.scope(.8).anchor, '40')
        self.assertEqual(prior.scope(.1).reason, 'timestamp_reset')
        prior.observe('00', .1)
        self.assertEqual(prior.scope(.2).reason, 'no_confirmed_cell')

    def test_false_teleport_is_removed_and_far_match_recovers_after_gap(self):
        prior = GridMotionPrior(GRID, max_speed_mps=1.)
        prior.start_at('00', 0.)
        ranking = ['88','00','04','08','40','44','48','80','84']
        examples = [dict(sequence=1,timestamp_s=.1,label='00',ranking=ranking,geometry={'00','88'}),
                    dict(sequence=2,timestamp_s=1.,label=None,ranking=ranking,geometry=set()),
                    dict(sequence=3,timestamp_s=9.,label='88',ranking=ranking,geometry={'88'})]
        baseline, _ = evaluate(examples, GRID, 5)
        gated, rows = evaluate(examples, GRID, 5, prior)
        self.assertEqual(baseline['labeled_geometry_disagrees'], 1)
        self.assertEqual(gated['labeled_geometry_disagrees'], 0)
        self.assertEqual(gated['labeled_geometry_agrees'], 2)
        self.assertEqual(rows[1]['geometry_choice'], None)
        self.assertEqual(rows[2]['gate'], 'anchor_expired')

    def test_grid_preserves_arbitrary_ids_and_rejects_camera_outside_support(self):
        points = {'lower-left': (10,20), 'lower-right': (12,20),
                  'upper-left': (10,27), 'upper-right': (12,27)}
        prior = GridMotionPrior(points, max_speed_mps=1.)
        self.assertEqual(prior.nearest_cell((11.7,29.5)), 'upper-right')
        self.assertIsNone(prior.nearest_cell((11.7,31.)))
        with self.assertRaises(ValueError):
            GridMotionPrior({'a': (0,0), 'b': (1,1)}, max_speed_mps=1.)

    def test_measured_anchor_can_prune_a_false_centre_match(self):
        coarse = GridMotionPrior(GRID, max_speed_mps=1.)
        precise = GridMotionPrior(GRID, max_speed_mps=1.)
        coarse.start_at('00', 0.)
        precise.start_at('00', 0., xy=(0.,0.))
        ranking = ['44','00','04','08','40','48','80','84','88']
        frame = dict(sequence=1,timestamp_s=.25,label='00',ranking=ranking,geometry={'00','44'})
        self.assertIn('44',coarse.scope(.25).allowed)
        self.assertNotIn('44',precise.scope(.25).allowed)
        self.assertAlmostEqual(precise.point_gap((0.,0.),'44'), 8**.5)
        self.assertEqual(evaluate([frame],GRID,5,coarse)[1][0]['geometry_choice'],'44')
        self.assertEqual(evaluate([frame],GRID,5,precise)[1][0]['geometry_choice'],'00')
        precise.observe('00', 2.)
        self.assertEqual(precise.scope(3.).reason, 'anchor_expired')
