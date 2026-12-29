import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest
import cv2
import numpy as np
import tools.grid.verify_ground_labels as review
from tools.pi.capture_pi_dataset import timing_summary,json_safe


class LabelEvidence(unittest.TestCase):
    def test_near_duplicate_coordinates_are_flagged_without_declaring_ground_truth(self):
        g=dict(landmark_id='xy_4_3',u=100,v=100,x_m=4,y_m=3)
        row=dict(sample_id=411,image='one.jpg',timestamp_s=2,ground_hints=[g,dict(g,landmark_id='xy_4_2.5',v=107,y_m=2.5)])
        hints,issues=review.collect(dict(rows=[row]),dict(frames=[dict(sample_id=411,image='one.jpg',timestamp_s=2)]))
        self.assertEqual(len(hints),2);self.assertEqual(issues[0]['type'],'near_duplicate_click')

    def test_pixel_consistency_comes_from_images_not_fitted_xy(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'frames').mkdir();rng=np.random.default_rng(4)
            im=rng.integers(0,256,(480,640),np.uint8);im=cv2.GaussianBlur(im,(3,3),0)
            cv2.imwrite(str(root/'frames/a.jpg'),im)
            cv2.imwrite(str(root/'frames/b.jpg'),cv2.warpAffine(im,np.float32([[1,0,12],[0,1,6]]),(640,480)))
            hints=[dict(landmark_id='same',image='a.jpg',ui_frame=381,sample_id=380,timestamp_s=0,u=200,v=200,x_m=6,y_m=6),
                   dict(landmark_id='same',image='b.jpg',ui_frame=382,sample_id=381,timestamp_s=.5,u=212,v=206,x_m=6,y_m=6)]
            with patch.object(review,'WORK',root):r=review.check_pairs(hints)[0]
            self.assertEqual(r['status'],'CONSISTENT_IN_IMAGE');self.assertLess(r['symmetric_pixel_error'],1)
            self.assertIsNone(r['ground_truth_error_m'])
            hints[1]['v']+=60
            with patch.object(review,'WORK',root):bad=review.check_pairs(hints)[0]
            self.assertEqual(bad['status'],'REVIEW_POINT_PAIR')

    def test_missing_and_regressing_sensor_timestamps_do_not_claim_synchronization(self):
        rows=[dict(sensor_timestamp_ns=t) for t in [1_000_000_000,1_050_000_000,None,1_150_000_000,1_100_000_000]]
        result=timing_summary(rows,20)
        self.assertEqual(result['missing_sensor_timestamp_frames'],1)
        self.assertEqual(result['non_monotonic_sensor_intervals'],1)
        self.assertFalse(result['imu_clock_alignment_verified'])

    def test_camera_metadata_numpy_values_are_preserved_as_json_values(self):
        self.assertEqual(json_safe({'crop':np.array([0,1,2,3]),'gain':np.float32(2)}),{'crop':[0,1,2,3],'gain':2.})


if __name__=='__main__':unittest.main()
