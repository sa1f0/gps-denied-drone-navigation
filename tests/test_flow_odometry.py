"""Check mapless motion against rendered views with known camera positions."""
import unittest

import cv2
import numpy as np

from localnav.field_replay import NADIR_TO_BODY
from localnav.flow_odometry import DEGRADED, LOST, TRACKING, WAITING, FlowOdometry
from localnav.geometry import body_to_ned

SIZE = (640, 360)
FOCAL = 640 / (2 * np.tan(np.deg2rad(33)))
CAMERA = np.array([[FOCAL, 0., 319.5], [0., FOCAL, 179.5], [0., 0., 1.]])
PIXELS_PER_M = 250


def make_ground(seed=3, extent_m=10.):
    """A random surface whose centre is north 0, east 0. Rows run south, columns run east."""
    size = int(extent_m * PIXELS_PER_M)
    rng = np.random.default_rng(seed)
    ground = np.full((size, size), 150, np.uint8)
    for _ in range(int(extent_m ** 2 * 60)):
        centre = tuple(int(v) for v in rng.integers(0, size, 2))
        cv2.circle(ground, centre, int(rng.integers(2, 12)), int(rng.integers(20, 235)), -1)
    return cv2.GaussianBlur(ground, (3, 3), 0)


def camera_rotation(roll=0., pitch=0., yaw=0.):
    return body_to_ned(roll, pitch, yaw) @ NADIR_TO_BODY


def render(ground, north, east, height, rotation, camera=CAMERA, size=SIZE):
    half = ground.shape[0] / 2
    to_ned = np.array([[0., -1 / PIXELS_PER_M, (half - .5) / PIXELS_PER_M - north],
                       [1 / PIXELS_PER_M, 0., -(half - .5) / PIXELS_PER_M - east],
                       [0., 0., height]])
    return cv2.warpPerspective(ground, camera @ rotation.T @ to_ned, size, flags=cv2.INTER_LINEAR)


class FlowOdometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ground = make_ground()

    def fly(self, poses, flow=None, start=0., fps=20., blank=(), height_scale=1.):
        flow = flow or FlowOdometry(CAMERA)
        results = []
        for index, (north, east, height, roll, pitch, yaw) in enumerate(poses):
            rotation = camera_rotation(roll, pitch, yaw)
            image = render(self.ground, north, east, height, rotation)
            if index in blank:
                image[:] = 127
            results.append(flow.update(start + index / fps, image, rotation, height * height_scale))
        return flow, results

    def test_straight_leg_with_tilt(self):
        t = np.linspace(0, 1, 81)
        poses = [(2 * a, 0., 1.5, .05 * np.sin(20 * a), .05 * np.cos(17 * a) - .05, .4) for a in t]
        _, results = self.fly(poses)
        self.assertTrue(all(r.state == TRACKING for r in results))
        np.testing.assert_allclose(results[-1].position, [2., 0.], atol=.02)
        np.testing.assert_allclose(results[40].velocity, [.5, 0.], atol=.08)

    def test_a_bright_sheet_does_not_hide_faint_ground(self):
        rng = np.random.default_rng(5)
        size = int(10 * PIXELS_PER_M)
        faint = 110 + cv2.resize(rng.normal(0, 6, (size // 6, size // 6)).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
        middle = size // 2
        faint[middle - 40:middle + 40, middle + 20:middle + 80] = 250
        faint[middle - 15:middle + 15, middle + 35:middle + 65] = 5
        kept, self.ground = self.ground, np.clip(faint, 0, 255).astype(np.uint8)
        try:
            _, results = self.fly([(.5 * a, 0., 1.5, 0., 0., 0.) for a in np.linspace(0, 1, 21)])
        finally:
            self.ground = kept
        self.assertTrue(all(r.state == TRACKING for r in results))
        np.testing.assert_allclose(results[-1].position, [.5, 0.], atol=.02)

    def test_hover_does_not_accumulate_error(self):
        rng = np.random.default_rng(1)
        wander = np.cumsum(rng.normal(0, .004, (400, 2)), axis=0)
        wander -= wander[0]
        _, results = self.fly([(n, e, 1.2, 0., 0., 0.) for n, e in wander])
        errors = [np.linalg.norm(r.position - w) for r, w in zip(results, wander)]
        self.assertLess(max(errors), .02)
        self.assertLess(results[-1].sigma_m, .15)

    def test_l_shape_turning_through_180_degrees(self):
        leg = [(1.5 * a, 0., 1.5, 0., 0., np.deg2rad(150 + 60 * a)) for a in np.linspace(0, 1, 61)]
        leg += [(1.5, 1.5 * a, 1.5, 0., 0., np.deg2rad(-150)) for a in np.linspace(0, 1, 61)[1:]]
        _, results = self.fly(leg)
        np.testing.assert_allclose(results[60].position, [1.5, 0.], atol=.03)
        np.testing.assert_allclose(results[-1].position, [1.5, 1.5], atol=.03)

    def test_height_error_scales_distance(self):
        _, results = self.fly([(2 * a, 0., 1.5, 0., 0., 0.) for a in np.linspace(0, 1, 61)], height_scale=1.1)
        self.assertAlmostEqual(results[-1].position[0], 2.2, delta=.03)

    def test_brief_blank_is_flagged_then_recovers(self):
        poses = [(.01 * i, 0., 1.5, 0., 0., 0.) for i in range(40)]
        _, results = self.fly(poses, blank=(20, 21, 22))
        self.assertTrue(all(r.quality == -1 for r in results[20:23]))
        self.assertTrue(all(r.state != TRACKING for r in results[20:23]))
        self.assertEqual(results[-1].reset_count, 0)
        np.testing.assert_allclose(results[-1].position, [.39, 0.], atol=.02)

    def test_long_loss_is_reported_and_relocalised(self):
        poses = [(.01 * i, 0., 1.5, 0., 0., 0.) for i in range(30)]
        poses += [(.29 + .02 * i, .01 * i, 1.5, 0., 0., .3) for i in range(20)]
        _, results = self.fly(poses, blank=range(30, 45))
        self.assertEqual(results[44].state, LOST)
        self.assertEqual(results[44].quality, -1)
        self.assertEqual(results[-1].state, TRACKING)
        self.assertEqual(results[-1].reset_count, 1)
        np.testing.assert_allclose(results[-1].position, poses[-1][:2], atol=.04)

    def test_unrecognised_place_resumes_with_larger_uncertainty(self):
        flow, first = self.fly([(-3., .01 * i, 1.5, 0., 0., 0.) for i in range(20)])
        _, second = self.fly([(3., .01 * i, 1.5, 0., 0., 0.) for i in range(20)], flow, start=4.)
        self.assertEqual(second[0].quality, -1)
        self.assertEqual(second[-1].state, TRACKING)
        self.assertEqual(second[-1].reset_count, 1)
        self.assertGreater(second[-1].sigma_m, first[-1].sigma_m + 1.)

    def test_missing_inputs_wait_and_old_frames_change_nothing(self):
        flow = FlowOdometry(CAMERA)
        rotation = camera_rotation()
        image = render(self.ground, 0, 0, 1.5, rotation)
        self.assertEqual(flow.update(0., image, None, 1.5).state, WAITING)
        self.assertEqual(flow.update(.05, image, rotation, None).state, WAITING)
        self.assertEqual(flow.update(.10, image, rotation, .15).state, WAITING)
        self.assertEqual(flow.update(.15, image, rotation, 1.5).state, TRACKING)
        moved = render(self.ground, .1, 0, 1.5, rotation)
        stale = flow.update(.15, moved, rotation, 1.5)
        self.assertEqual((stale.quality, stale.reason), (-1, "stale_frame"))
        np.testing.assert_allclose(flow.update(.20, image, rotation, 1.5).position, [0, 0], atol=.005)

    def test_degraded_height_is_labelled(self):
        flow = FlowOdometry(CAMERA)
        rotation = camera_rotation()
        image = render(self.ground, 0, 0, 1.5, rotation)
        flow.update(0., image, rotation, 1.5)
        self.assertEqual(flow.update(.05, image, rotation, 1.5, degraded=True).state, DEGRADED)

    def test_mask_excludes_features(self):
        flow = FlowOdometry(CAMERA)
        rotation = camera_rotation()
        image = render(self.ground, 0, 0, 1.5, rotation)
        self.assertEqual(flow.update(0., image, rotation, 1.5, mask=np.zeros_like(image)).state, WAITING)


if __name__ == "__main__":
    unittest.main()
