import math
import asyncio
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from localnav.geometry import MapGeometry, camera_gsd, ground_point_to_vehicle
from localnav.mavlink import odometry_fields,position_target
from localnav.mavlink import Link
from localnav.tracking import PlanarTracker


class NavigationContracts(unittest.TestCase):
    def test_map_coordinates_do_not_depend_on_altitude(self):
        map_geometry = MapGeometry(1000,1000,20,20)
        self.assertEqual(map_geometry.pixel_to_ne(499.5,499.5),(0.,0.))
        self.assertEqual(map_geometry.pixel_to_ne(599.5,399.5),(2.,2.))
        self.assertEqual(map_geometry.pixel_to_ne(-.5,-.5),(10.,-10.))
        self.assertAlmostEqual(camera_gsd(10,66,640)/camera_gsd(5,66,640),2.)

    def test_corner_origin(self):
        self.assertEqual(MapGeometry(100,100,20,20,"north_west").pixel_to_ne(-.5,-.5),(0.,0.))

    def test_tilt_and_lever_are_removed_in_ned(self):
        result = ground_point_to_vehicle(5*math.tan(.2),0,5,0,.2,0,[0,0,0])
        np.testing.assert_allclose(result,[0,0],atol=1e-8)
        np.testing.assert_allclose(ground_point_to_vehicle(1,2,5,0,0,0,[.1,.2,0]),[.9,1.8])

    def test_wire_contract(self):
        fields = odometry_fields(1,2,-5,(0,0,math.pi/2),.2,12.5,reset=256)
        self.assertEqual(fields["frame_id"],20)
        self.assertEqual(fields["child_frame_id"],12)
        self.assertEqual(fields["time_usec"],12500000)
        self.assertEqual(fields["reset_counter"],0)
        self.assertAlmostEqual(fields["pose_covariance"][0],.04)
        self.assertAlmostEqual(sum(x*x for x in fields["q"]),1.)
        target = position_target(1,2,-5)
        self.assertEqual(target["coordinate_frame"],1)
        self.assertEqual(target["type_mask"]&7,0)
        self.assertEqual(target["type_mask"]&56,56)
        with self.assertRaises(ValueError):
            position_target(float("nan"),0,0)

    def test_flow_tracks_translation_and_invalidates_uniform_frame(self):
        rng = np.random.default_rng(4)
        image = rng.integers(0,256,(480,640,3),dtype=np.uint8)
        image = cv2.GaussianBlur(image,(3,3),0)
        tracker = PlanarTracker()
        self.assertFalse(tracker.update(image))
        shifted = cv2.warpAffine(image,np.float32([[1,0,3],[0,1,-2]]),(640,480))
        self.assertTrue(tracker.update(shifted))
        point = tracker.cumulative@np.array([320.,240.,1.])
        np.testing.assert_allclose(point[:2]/point[2],[323.,238.],atol=.2)
        self.assertFalse(tracker.update(np.full_like(image,128)))

    def test_home_initialization_uses_absolute_integer_coordinates(self):
        async def check():
            class TestLink(Link):
                async def send(self,name,fields):
                    self.sent = (name,fields)
                    self.pending[fields["command"]].set_result(0)
            link = TestLink()
            await link.home({"latitude_deg":-35.363262,"longitude_deg":149.165237,"altitude_m":584.})
            name,fields = link.sent
            self.assertEqual(name,"COMMAND_INT")
            self.assertEqual(fields["frame"],0)
            self.assertEqual(fields["x"],-353632620)
            self.assertEqual(fields["y"],1491652370)
            self.assertEqual(fields["z"],584.)
        asyncio.run(check())


if __name__ == "__main__":
    unittest.main()
