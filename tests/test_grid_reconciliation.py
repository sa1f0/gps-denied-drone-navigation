import unittest
from tools.grid.reconcile_grid_labels import reconcile


class IntendedLabelPrecedence(unittest.TestCase):
    def test_reference_choice_wins_without_fabricating_surveyed_pixel_truth(self):
        labels=dict(rows=[dict(image='one.jpg',sample_id=438,eligible=True,negative=False,positive_reference_ids=['p80'])])
        annotations=dict(images=[dict(image='one.jpg',gcps=[dict(point_id='p84',u=50,v=60)])])
        result=reconcile(labels,annotations);c=result['rows'][0]['pixel_clicks'][0]
        self.assertEqual(c['intended_reference_id'],'p80');self.assertEqual(c['original_point_id'],'p84')
        self.assertEqual(c['u'],50);self.assertFalse(c['metric_truth_eligible'])
        self.assertEqual(labels['rows'][0]['positive_reference_ids'],['p80'])
        self.assertEqual(annotations['images'][0]['gcps'][0]['point_id'],'p84')

    def test_unassigned_is_not_an_outside_map_negative(self):
        labels=dict(rows=[dict(image='one.jpg',sample_id=438,eligible=True,negative=True,positive_reference_ids=[])])
        r=reconcile(labels,dict(images=[dict(image='one.jpg',gcps=[dict(point_id='p84',u=50,v=60)])]))
        self.assertIsNone(r['rows'][0]['pixel_clicks'][0]['intended_reference_id'])
        self.assertEqual(r['counts_selected_interval']['reviewed_without_reference_assignment'],1)


if __name__=='__main__':unittest.main()
