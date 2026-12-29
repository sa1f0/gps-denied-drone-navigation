"""Live camera -> map registration + image tracking -> EKF external navigation."""
import asyncio
from collections import deque
import json
import math
from pathlib import Path
import time
import cv2
import numpy as np
from .camera import Camera
from .geometry import ground_point_to_vehicle, camera_gsd
from .mavlink import odometry_fields
from .registration import Registrar
from .registration_verified import VerifiedRegistrar
from .retrieval import Retriever, digest
from .tracking import PlanarTracker


class VisionRuntime:
    def __init__(self,link,camera,known_pad=False,launch_height=.2,
                 map_path="config/map.json",index_dir="data/faiss_index",
                 drone_encoder="weights/onnx/drone.onnx",output_dir="output",publish=True,
                 matcher="original"):
        self.link = link
        self.camera_config = camera
        self.publish = publish
        if known_pad and not publish:
            raise ValueError("Shadow mode cannot use a launch-position prior")
        self.spec = json.loads(Path(map_path).read_text())
        self.retrieval = Retriever(index_dir,drone_encoder)
        if digest(self.spec["image"]) != self.retrieval.metadata["map_sha256"]:
            raise ValueError("Map image changed after index generation")
        if matcher not in ("original","verified"):
            raise ValueError("matcher must be original or verified")
        kind = Registrar if matcher == "original" else VerifiedRegistrar
        self.registrar = kind(self.spec,self.retrieval.metadata["tiles"],Path.cwd())
        self.source = Camera(camera)
        self.tracker = PlanarTracker()
        self.absolute = None
        self.absolute_time = 0.
        self.macro_task = None
        self.last_macro = 0.
        self.sequence = -1
        self.last_visual = 0.
        self.visual_count = 0
        self.visual_times = deque(maxlen=30)
        self.known_pad = known_pad
        self.launch_height = launch_height
        self.boot = time.monotonic()
        self.reference_pressure = None
        self.last_fix = None
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True,exist_ok=True)
        self.log = (self.output_dir/"vision.jsonl").open("w")

    def sensors(self):
        baro = self.link.fresh("SCALED_PRESSURE")
        attitude = self.link.fresh("ATTITUDE")
        if not baro or not attitude:
            return None
        pressure = float(baro["press_abs"])
        orientation = tuple(float(attitude[x]) for x in ("roll","pitch","yaw"))
        if pressure<=0 or not math.isfinite(pressure) or not all(math.isfinite(x) for x in orientation):
            return None
        if self.reference_pressure is None:
            self.reference_pressure = pressure
        altitude = 44330.*(1-(pressure/self.reference_pressure)**.190295)+self.launch_height
        return altitude, orientation

    def _match(self,frame,altitude,attitude):
        candidates = self.retrieval.search(frame.image,5)
        return self.registrar.localize(frame.image,candidates,altitude,self.camera_config,attitude)

    async def run(self):
        while True:
            now = time.monotonic()
            sensors = self.sensors()
            if sensors is None:
                await asyncio.sleep(.02)
                continue
            altitude, attitude = sensors
            if self.macro_task and self.macro_task.done():
                fix, anchor, generation, timestamp = self.macro_task.result()
                self.macro_task = None
                if fix and generation == self.tracker.generation and now-timestamp < 1.:
                    # cumulative T maps anchor pixels to current pixels.
                    self.absolute = fix.homography @ anchor
                    self.absolute_time = timestamp
                    self.last_fix = fix
            frame = self.source.read_latest()
            if frame and frame.sequence != self.sequence and now-frame.received < .25:
                self.sequence = frame.sequence
                tracking_ok = await asyncio.to_thread(self.tracker.update,frame.image)
                if not tracking_ok:
                    self.absolute = None
                if not self.macro_task and now-self.last_macro > .6 and altitude > .5:
                    anchor = self.tracker.cumulative.copy()
                    generation = self.tracker.generation
                    async def match_job(frame=frame,altitude=altitude,attitude=attitude,anchor=anchor,generation=generation):
                        result = await asyncio.to_thread(self._match,frame,altitude,attitude)
                        return result,anchor,generation,frame.received
                    self.macro_task = asyncio.create_task(match_job())
                    self.last_macro = now
                if self.absolute is not None and now-self.absolute_time < 1.2:
                    H = self.absolute @ np.linalg.inv(self.tracker.cumulative)
                    h,w = frame.image.shape[:2]
                    point = cv2.perspectiveTransform(np.float32([[[(w-1)/2,(h-1)/2]]]),H)[0,0]
                    g = self.registrar.geometry
                    if not (-.5 <= point[0] < g.width_px-.5 and -.5 <= point[1] < g.height_px-.5):
                        self.absolute = None
                        continue
                    n,e = g.pixel_to_ne(*point)
                    try:
                        n,e = ground_point_to_vehicle(n,e,altitude,*attitude,self.camera_config["lever_frd_m"])
                    except ValueError:
                        continue
                    if self.last_visual and self.last_ne is not None:
                        dt = frame.received-self.last_visual
                        if dt <= 0 or np.linalg.norm(np.array([n,e])-self.last_ne) > .3+3*dt:
                            self.absolute = None
                            continue
                    sigma = self.last_fix.sigma_m + .15*(now-self.absolute_time)
                    if self.publish:
                        await self.link.send("ODOMETRY",odometry_fields(n,e,-altitude,attitude,sigma,frame.received,
                                                                       reset=0))
                    self.last_visual = frame.received
                    self.last_ne = np.array([n,e])
                    self.visual_count += 1
                    self.visual_times.append(frame.received)
                    self.log.write(json.dumps({"time":now,"kind":"visual","n":float(n),"e":float(e),
                        "altitude":altitude,"sigma":sigma,"age":now-frame.received,
                        "gsd":camera_gsd(altitude,self.camera_config["hfov_deg"],w)})+"\n")
                    self.log.flush()
                    if self.visual_count%10 == 0:
                        cv2.imwrite(str(self.output_dir/"camera_latest.png"),frame.image)
            # Declared surveyed launch-pad prior permits GPS-free initialization/vertical takeoff.
            # Ends permanently after first real image fix; never uses simulator pose.
            if self.known_pad and self.visual_count == 0 and now-self.boot < 45 and altitude < 3.:
                await self.link.send("ODOMETRY",odometry_fields(0.,0.,-altitude,attitude,.3,now,quality=70))
            await asyncio.sleep(.02)

    last_ne = None

    def healthy(self):
        if len(self.visual_times) < 10 or time.monotonic()-self.last_visual >= .5:
            return False
        return (len(self.visual_times)-1)/(self.visual_times[-1]-self.visual_times[0]) >= 4.

    def close(self):
        self.source.close()
        self.log.close()
        if self.macro_task:
            self.macro_task.cancel()
