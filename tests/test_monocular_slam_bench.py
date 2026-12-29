import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from tools.grid.monocular_slam_bench import prepare, score


class MonocularSlamBenchTests(unittest.TestCase):
    def test_prepare_keeps_variable_intervals_and_only_exports_cam0(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            image = np.full((16, 24, 3), 80, dtype=np.uint8)
            for name in ('a.jpg', 'b.jpg', 'c.jpg'):
                self.assertTrue(cv2.imwrite(str(root/name), image))
            manifest = root/'manifest.json'
            manifest.write_text(json.dumps({'frames': [
                {'timestamp_s': 0.025, 'image': 'a.jpg'},
                {'timestamp_s': 0.088, 'image': 'b.jpg'},
                {'timestamp_s': 0.194, 'image': 'c.jpg'}]}))
            output = root/'ready'
            self.assertEqual(prepare(manifest, output)['resolution_px'], [24, 16])
            timestamps = (output/'cam0/data.csv').read_text().splitlines()[1:]
            self.assertEqual([line.split(',')[0] for line in timestamps], ['25000000', '88000000', '194000000'])
            self.assertTrue((output/'cam0/data/194000000.png').is_file())
            self.assertFalse((output/'cam1').exists())

    def test_score_recovers_scale_without_hiding_missing_frames(self):
        points = [(0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,0)]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            frames, truth, estimated = (root/f'{name}.txt' for name in ('frames','truth','estimated'))
            frames.write_text(''.join(f'{i} image{i}.png\n' for i in range(len(points))))
            truth.write_text(''.join(f'{i} {x} {y} {z} 0 0 0 1\n' for i,(x,y,z) in enumerate(points)))
            estimated.write_text(''.join(f'{i} {7-2*y} {5+2*x} 0 0 0 0 1\n'
                                          for i,(x,y,_) in enumerate(points) if i not in (5,6)))
            output = root/'score'
            result = score(frames, estimated, truth, output, 4., .005, .05, 'frame')
            self.assertEqual(result['status'], 'scored')
            self.assertAlmostEqual(result['sim3_scale'], .5)
            self.assertAlmostEqual(result['held_out_position_rmse_m'], 0.)
            self.assertEqual(result['longest_run_without_exported_pose_frames'], 2)
            self.assertAlmostEqual(result['held_out_fraction_of_frames_with_truth'], 3/5)
            with (output/'frames.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[5]['pose_exported'], 'False')
            self.assertEqual(rows[5]['aligned_x_m'], '')
            self.assertEqual(rows[5]['held_out_error_m'], '')

    def test_empty_pose_export_writes_an_unscorable_report(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            frames, truth, estimated = (root/f'{name}.txt' for name in ('frames','truth','estimated'))
            frames.write_text('0\n1\n2\n')
            truth.write_text('0 0 0 0 0 0 0 1\n1 1 0 0 0 0 0 1\n2 1 1 0 0 0 0 1\n')
            estimated.write_text('')
            result = score(frames, estimated, truth, root/'score', 1., .005, .05, 'frame')
            self.assertEqual(result['status'], 'unscorable')
            self.assertEqual(result['pose_export_fraction'], 0.)
            self.assertEqual(result['longest_run_without_exported_pose_frames'], 3)
