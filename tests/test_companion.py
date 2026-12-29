import asyncio
import json
import contextlib
import io
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from localnav.companion import relative_height,version_string,doctor,barometer
from localnav.geometry import MapGeometry
from localnav.tiling import axis_starts,metric_tile_size
from localnav.runtime import VisionRuntime


class CompanionContracts(unittest.TestCase):
    def test_grid_covers_boundaries_with_overlap(self):
        starts = axis_starts(103,30,.5)
        self.assertEqual(starts[0],0)
        self.assertEqual(starts[-1]+30,103)
        covered = set()
        for start in starts:
            covered.update(range(start,start+30))
        self.assertEqual(covered,set(range(103)))
        self.assertEqual(axis_starts(20,30,.5),[0])
        with self.assertRaises(ValueError):
            axis_starts(100,30,1)

    def test_grid_uses_physical_map_scale(self):
        geometry = {"width_px":2000,"height_px":1000,"width_m":100,"height_m":50}
        self.assertEqual(metric_tile_size(geometry,10,15),(200,300))

    def test_barometer_sign_and_invalid_pressure(self):
        self.assertAlmostEqual(relative_height(1013.25,1013.25),0)
        self.assertGreater(relative_height(1013.0,1013.25),0)
        self.assertLess(relative_height(1013.5,1013.25),0)
        with self.assertRaises(ValueError):
            relative_height(0,1013.25)

    def test_firmware_encoding(self):
        self.assertEqual(version_string({"flight_sw_version":(4<<24)|(6<<16)|(3<<8)|255}),
                         "4.6.3 (type 255)")
        self.assertIsNone(version_string({}))

    def test_vision_publication_is_explicit_and_shadow_only_records(self):
        async def check(directory,publish):
            image = np.zeros((480,640,3),np.uint8)
            frame = SimpleNamespace(image=image,sequence=1,received=time.monotonic())
            class Source:
                def __init__(self,config): pass
                def read_latest(self): return frame
                def close(self): pass
            class Retrieval:
                def __init__(self,*args): self.metadata = {"map_sha256":"x","tiles":[]}
            class Registration:
                def __init__(self,spec,*args): self.geometry = MapGeometry(**spec["geometry"])
            class Link:
                def __init__(self): self.sent = []
                async def send(self,*args): self.sent.append(args)
            link = Link()
            spec = {"geometry":{"width_px":1024,"height_px":1024,"width_m":20,"height_m":20},"image":"unused"}
            path = Path(directory)/"map.json"
            path.write_text(json.dumps(spec))
            with patch("localnav.runtime.Camera",Source),patch("localnav.runtime.Retriever",Retrieval),\
                 patch("localnav.runtime.Registrar",Registration),patch("localnav.runtime.digest",return_value="x"):
                vision = VisionRuntime(link,{"hfov_deg":66,"lever_frd_m":[0,0,0]},
                    map_path=path,output_dir=directory,publish=publish)
            class Tracker:
                generation = 0
                cumulative = np.eye(3)
                def update(self,image): return True
            vision.tracker = Tracker()
            vision.sensors = lambda:(5,(0,0,0))
            vision.absolute = np.eye(3)
            vision.absolute_time = time.monotonic()
            vision.last_macro = time.monotonic()+100
            vision.last_fix = SimpleNamespace(sigma_m=.15)
            task = asyncio.create_task(vision.run())
            try:
                deadline = time.monotonic()+2
                while not vision.visual_count and time.monotonic()<deadline:
                    await asyncio.sleep(.01)
                self.assertEqual(vision.visual_count,1)
                self.assertEqual([message[0] for message in link.sent],["ODOMETRY"] if publish else [])
                self.assertTrue((Path(directory)/"vision.jsonl").read_text())
            finally:
                task.cancel()
                await asyncio.gather(task,return_exceptions=True)
                vision.close()
        for publish in (False,True):
            with tempfile.TemporaryDirectory() as directory:
                asyncio.run(check(directory,publish))

    def test_diagnostics_only_request_telemetry_and_preserve_pressure(self):
        async def check(directory):
            class Parameters:
                async def get_param_int(self,name): return 1
            class Link:
                status_text = []
                system = SimpleNamespace(param=Parameters())
                latest = {"AUTOPILOT_VERSION":(time.monotonic(),{"flight_sw_version":(4<<24)|(6<<16)|(3<<8)|255}),
                    "SCALED_PRESSURE":(time.monotonic(),{"press_abs":1013.25,"temperature":2500}),
                    "SYS_STATUS":(time.monotonic(),{"onboard_control_sensors_health":8}),
                    "HEARTBEAT":(time.monotonic(),{"base_mode":0})}
                def __init__(self): self.commands = []
                async def command(self,command,*args,**kwargs): self.commands.append(command)
                def fresh(self,name,*args): return self.latest.get(name,(None,None))[1]
            link = Link()
            with contextlib.redirect_stdout(io.StringIO()):
                await doctor(link,Path(directory),0)
                await barometer(link,Path(directory),.01,0)
            self.assertTrue(all(command in (511,512) for command in link.commands))
            data = json.loads((Path(directory)/"doctor.json").read_text())
            self.assertTrue(data["barometer_reported_healthy"])
            self.assertFalse(data["armed_by_this_tool"])
            self.assertIn("1013.25",(Path(directory)/"barometer.csv").read_text())
        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(check(directory))


if __name__ == "__main__":
    unittest.main()
