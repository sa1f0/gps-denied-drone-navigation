import unittest
import numpy as np
from tools.grid.map_grid_segment import project,connect,point_role,FIT_IDS


class PlanarEvidenceTests(unittest.TestCase):
    def test_graph_composition_preserves_real_correspondences(self):
        edges=[dict(i=0,j=1,inliers=80,H=[[1,0,120],[0,1,-40],[0,0,1]]),
               dict(i=1,j=2,inliers=60,H=[[1,0,-20],[0,1,80],[0,0,1]])]
        H=connect(4,edges)  # frame 3 is disconnected and must remain absent
        self.assertNotIn(3,H)
        for e in edges:
            a=np.array([[10.,20.],[300.,400.]])
            b=project(np.array(e['H']),a)
            np.testing.assert_allclose(project(H[e['i']],a),project(H[e['j']],b))

    def test_grid_y_increases_up_while_image_v_increases_down(self):
        H=np.array([[.01,0,0],[0,-.01,8],[0,0,1.]])
        np.testing.assert_allclose(project(H,[[0,0],[800,800],[400,400]]),[[0,8],[8,0],[4,4]])

    def test_complete_marker_ids_are_held_out_together(self):
        self.assertEqual(set(FIT_IDS),{'p00','p08','p80','p88'})
        self.assertEqual([point_role(id) for id in ['p04','p40','p44','p48','p84']],['check']*5)


if __name__=='__main__':unittest.main()
