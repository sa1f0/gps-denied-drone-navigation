"""Geometry and evidence contracts for offline verification, not flight approval."""
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import contextlib
import io
import json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from localnav.grid_validation import (mp4_atoms,transform,fit_ground_map,
    solve_camera_pose,similarity,camera_at_size,longest_gap,match_reference_image,write_json)
from tools.grid.verify_grid_video import score,score_retrieval


class GridVerification(unittest.TestCase):
    def test_payload_strings_are_not_movie_index_atoms(self):
        def box(tag,data):return struct.pack('>I4s',8+len(data),tag)+data
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'v.mp4'
            p.write_bytes(box(b'ftyp',b'isom')+box(b'mdat',b'fake moov inside compressed bytes'))
            self.assertFalse(mp4_atoms(p)['top_level_moov'])
            p.write_bytes(p.read_bytes()+box(b'moov',b'index'))
            self.assertTrue(mp4_atoms(p)['top_level_moov'])
            p.write_bytes(p.read_bytes()[:-2])
            self.assertFalse(mp4_atoms(p)['top_level_moov'])
            self.assertTrue(mp4_atoms(p)['errors'])

    def test_ground_mapping_uses_measured_controls_and_checks(self):
        uv=np.array([[10,10],[110,10],[110,110],[10,110],[60,60]],float)
        xyz=np.array([[0,8,0],[8,8,0],[8,0,0],[0,0,0],[4,4,0]],float)
        fit=np.array([True,True,True,True,False])
        H,hull,quality=fit_ground_map(uv,xyz,fit,(120,120,3))
        np.testing.assert_allclose(transform([[60,60]],H),[[4,4]],atol=1e-8)
        self.assertLess(quality['check_errors_m'][0],1e-6)
        with self.assertRaises(ValueError):fit_ground_map(uv[:3],xyz[:3],fit[:3],(120,120,3))

    def test_camera_center_is_not_the_image_center_ground_intersection(self):
        K=np.array([[650,0,319.5],[0,650,239.5],[0,0,1]],float)
        # A camera 1.5 m high, tilted ten degrees, viewing a surveyed plane.
        angle=np.deg2rad(10)
        R=cv2.Rodrigues(np.array([0,angle,0.]))[0]@np.diag([1.,-1.,-1.])
        C=np.array([4.,4.,1.5]);t=-R@C
        world=np.array([[x,y,0] for x in (3,4,5) for y in (3,4,5)],float)
        uv=cv2.projectPoints(world,cv2.Rodrigues(R)[0],t,K,np.zeros(5))[0].reshape(-1,2)
        pose=solve_camera_pose(uv,world,K)
        self.assertIsNotNone(pose)
        np.testing.assert_allclose(pose['camera_xyz_m'],C,atol=1e-5)
        optical=R.T@np.array([0,0,1.])
        intersection=C-C[2]/optical[2]*optical
        self.assertGreater(np.linalg.norm(intersection[:2]-C[:2]),.25)

    def test_unknown_crop_cannot_reuse_camera_calibration(self):
        camera=dict(size=(1920,1080),K=np.array([[1000,0,959.5],[0,1000,539.5],[0,0,1.]]),D=np.zeros(5))
        K,D=camera_at_size(camera,(960,540))
        self.assertEqual(K[0,2],479.5)
        with self.assertRaises(ValueError):camera_at_size(camera,(640,480))

    def test_sfm_similarity_preserves_metric_scale_and_handedness(self):
        source=np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,.2]],float)
        R=cv2.Rodrigues(np.array([.2,-.1,.4]))[0]
        target=3.2*source@R.T+np.array([4,8,1])
        s,r,t=similarity(source,target)
        np.testing.assert_allclose(s*source@r.T+t,target,atol=1e-10)
        self.assertGreater(np.linalg.det(r),.999)
        with self.assertRaises(ValueError):similarity(source[:2],target[:2])
        with self.assertRaises(ValueError):similarity([[0,0,0],[1,0,0],[2,0,0]],[[0,0,0],[2,0,0],[4,0,0]])

    def test_gaps_include_start_and_end_without_holding_an_old_fix(self):
        self.assertEqual(longest_gap([],0,10),10)
        self.assertEqual(longest_gap([2,3,4],0,10),6)

    def test_reference_match_carries_no_invented_camera_position(self):
        rng=np.random.default_rng(5)
        image=rng.integers(0,256,(480,640,3),dtype=np.uint8)
        image=cv2.GaussianBlur(image,(3,3),0)
        sift=cv2.SIFT_create(nfeatures=1500)
        ref=dict(id='p44',coarse_xy_m=[4,4],anchor_processed_uv=[320,240],
            features=sift.detectAndCompute(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),None))
        shifted=cv2.warpAffine(image,np.float32([[1,0,7],[0,1,-3]]),(640,480))
        result=match_reference_image(shifted,ref,sift,cv2.BFMatcher(cv2.NORM_L2))
        self.assertIsNotNone(result)
        np.testing.assert_allclose(result['projected_marker_uv'],[327,237],atol=.3)
        self.assertNotIn('camera_xyz_m',result)
        with patch('cv2.findHomography',side_effect=lambda a,b,*args,**kwargs:(np.eye(3),np.zeros((len(a),1),np.uint8))):
            self.assertIsNone(match_reference_image(shifted,ref,sift,cv2.BFMatcher(cv2.NORM_L2)))

    def test_low_error_cannot_hide_rejections_or_accepted_negatives(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp);run=base/'runs'/'fixture';run.mkdir(parents=True)
            write_json(run/'run.json',dict(frames_manifest_sha256='fixture'))
            rows=[dict(sample_id=i,timestamp_s=float(i),status='CAMERA_POSE' if i!=1 else 'COARSE_ONLY',
                metric_qualified=i!=1,camera_xyz_m=[1,2,1],candidates=[{'id':'p04'},{'id':'p00'}]) for i in range(3)]
            (run/'predictions.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
            labels=dict(role='evaluation_truth',frames_manifest_sha256='fixture',rows=[
                dict(sample_id=i,timestamp_s=float(i),camera_xyz_m=[1,2,1],negative=i==2,reference_source='unit_fixture') for i in range(3)])
            write_json(base/'truth.json',labels)
            p=dict(work=base,resolve=lambda v:base/v,acceptance=dict(wrong_fix_error_m=1,min_labeled_frames=2,
                min_negative_frames=1,min_coverage=.8,p95_error_m=.5,max_wrong_fix_fraction=.01))
            with contextlib.redirect_stdout(io.StringIO()):score(SimpleNamespace(name='fixture',truth='truth.json'),p)
            result=json.loads((run/'score.json').read_text())
            self.assertEqual(result['horizontal_p95_m'],0)
            self.assertEqual(result['labeled_frame_coverage'],.5)
            self.assertEqual(result['accepted_negative_locations'],1)
            self.assertFalse(result['pilot_dataset_gate_passed'])
            self.assertFalse(result['flight_readiness'])
            write_json(base/'labels.json',dict(role='retrieval_labels',frames_manifest_sha256='fixture',rows=[
                dict(sample_id=0,timestamp_s=0.,eligible=True,positive_reference_ids=['p00']),
                dict(sample_id=2,timestamp_s=2.,eligible=True,negative=True)]))
            with contextlib.redirect_stdout(io.StringIO()):score_retrieval(SimpleNamespace(name='fixture',labels='labels.json'),p)
            result=json.loads((run/'retrieval_score.json').read_text())
            self.assertEqual(result['recall']['1'],0)
            self.assertEqual(result['recall']['3'],1)
            self.assertEqual(result['false_verified_reference_acceptances'],1)
            self.assertFalse(result['position_accuracy_established'])
            write_json(base/'policy.json',dict(hard_negative_evaluation_enabled=False))
            p['label_policy']='policy.json'
            with contextlib.redirect_stdout(io.StringIO()):score_retrieval(SimpleNamespace(name='fixture',labels='labels.json'),p)
            result=json.loads((run/'retrieval_score.json').read_text())
            self.assertEqual(result['unassigned_within_map_frames'],1)
            self.assertEqual(result['labeled_negative_queries'],0)
            self.assertIsNone(result['false_verified_reference_acceptances'])


if __name__=='__main__':unittest.main()
