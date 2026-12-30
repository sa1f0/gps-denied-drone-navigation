"""The live map in the X500 Station app: SLAM on the Pi, pictures of the map for the laptop.

It never sends anything to the Pixhawk. The station also stops it before a mission, so the Pi's time goes to
the vision that holds the drone.

    camera pictures -> `add` -> one thread that runs flow and SLAM -> place and a drawing, through `emit`
"""
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
import json
import math
from pathlib import Path
import queue
import threading
import time

import cv2
import numpy as np

from .dataset import camera_arm_timestamp
from .flow_pipeline import FlowPipeline, Lens
from .slam_map import SlamConfig
from .slam_tracker import SlamTracker


class StationMap:
    """`metric` is True with a Pixhawk: its tilt, heading and height are used. Without one, hold the camera level."""

    def __init__(self, emit, config, *, metric, height_m=1.2, clock=time.monotonic, drawing=(1000, 700), max_photos=400):
        self.emit, self.config, self.metric, self.height_m = emit, config, metric, height_m
        self.clock, self.drawing = clock, drawing
        self.pipeline = FlowPipeline(config)          # Only for the Pixhawk's tilt, heading and height.
        self.pictures, self.stopped = queue.Queue(maxsize=2), threading.Event()
        self.limit = max_photos
        self.tracker = self.lens = self.shape = None
        self.pool = ThreadPoolExecutor(1)
        self.drawn_at, self.told_at, self.draw_job, self.draw_every = -math.inf, -math.inf, None, 1.
        self.seen = self.known = 0
        self.problem, self.done_at = None, []
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def receive(self, name, fields, received_s):
        self.pipeline.receive(name, fields, received_s)

    async def add(self, item):
        """One camera picture. With a Pixhawk, wait a moment for the tilt measured just after it."""
        stamp, pose = camera_arm_timestamp(item) / 1e9, None
        if self.metric:
            end = self.clock() + .06
            while not self.pipeline.ready(stamp) and self.clock() < end:
                await asyncio.sleep(.004)
            pose = self.pipeline.orientation(stamp)
        if self.pictures.full():
            try:
                self.pictures.get_nowait()
            except queue.Empty:
                pass
        try:
            self.pictures.put_nowait((stamp, item["jpeg"], pose))
        except queue.Full:
            pass

    # The map's own thread ----------------------------------------------------------------

    def _run(self):
        while not self.stopped.is_set():
            try:
                stamp, jpeg, pose = self.pictures.get(timeout=.2)
            except queue.Empty:
                continue
            try:
                self._picture(stamp, jpeg, pose)
            except Exception as error:
                self.problem = str(error) or repr(error)
                self.emit("error", action="map", text=f"The map stopped: {self.problem}")
                return

    def _picture(self, stamp, jpeg, pose):
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if self.lens is None:
            self.lens = Lens(self.config, image.shape[1::-1])
            self.tracker = SlamTracker(self.lens.small, height_m=self.height_m, metric=self.metric, steady=not self.metric,
                                       config=SlamConfig(max_keyframes=self.limit), run=self.pool.submit)
        image = cv2.resize(self.lens(image), self.lens.small_size, interpolation=cv2.INTER_AREA)
        place = self.tracker.update(stamp, image, pose)
        self.seen, self.known = self.seen + 1, self.known + place.known
        now = time.monotonic()
        self.done_at = [t for t in self.done_at if now - t < 2] + [now]
        if now - self.told_at > .2:
            self.told_at = now
            self.emit("map_place", **self.numbers(place))
        self._draw(now, place)

    def numbers(self, place):
        m, outline = self.tracker.map, []
        if place.known and m.view is not None:
            outline = [[round(float(z.real), 3), round(float(z.imag), 3)] for z in m.outline(place)]
        return dict(state=place.state, known=place.known, north=round(place.b.real, 3), east=round(place.b.imag, 3), piece=place.piece,
                    outline=outline, photos=len(m.keyframes), pieces=len(np.unique(m.piece)), loops=m.counts["loops"],
                    known_share=self.known / max(1, self.seen), rate_hz=len(self.done_at) / 2, metric=self.metric,
                    full=len(m.keyframes) >= self.limit, tilted=m.tilted())

    def _draw(self, now, place):
        """A new drawing about once a second, less often when the map is large and drawing takes longer."""
        if self.draw_job:
            if not self.draw_job.done():
                return
            job, self.draw_job = self.draw_job, None
            image, metres, corner, piece, took = job.result()
            self.draw_every = max(1., 6 * took)
            if metres:
                data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])[1]
                self.emit("map_picture", jpeg=base64.b64encode(data).decode("ascii"), metres_per_pixel=metres,
                          north=corner[0], west=corner[1], piece=piece)
        elif now - self.drawn_at > self.draw_every and len(self.tracker.map.keyframes):
            self.drawn_at, piece = now, place.piece

            def work():
                began = time.monotonic()
                return *self._picture_of(place, self.drawing), piece, time.monotonic() - began

            self.draw_job = self.pool.submit(work)

    def _picture_of(self, place, size):
        """The map with the path. The app draws the camera's view on top, because that moves more often."""
        return self.tracker.map.picture(size, track=self.tracker.path(place.piece), place=replace(place, state="lost"))

    # Saving and stopping -----------------------------------------------------------------

    def save(self, folder):
        """Write the map, its size and the path. Call it from any thread but the map's own."""
        if not self.tracker or not self.tracker.map.keyframes:
            raise RuntimeError("There is no map to save yet.")
        place, folder = self.tracker.place(), Path(folder) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        def work():
            image, metres, corner = self._picture_of(place, (2400, 1800))
            path = self.tracker.path(place.piece)
            folder.mkdir(parents=True)
            data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
            (folder / "map.jpg").write_bytes(data)
            details = dict(metres_per_pixel=metres, top_left_north_m=corner[0], top_left_east_m=corner[1], height_and_heading_from_pixhawk=self.metric,
                           photos=len(self.tracker.map.keyframes), known_share=self.known / max(1, self.seen), counts=self.tracker.map.counts,
                           path_north_east_m=[[round(p.real, 3), round(p.imag, 3)] for p in path])
            (folder / "map.json").write_text(json.dumps(details, indent=1), encoding="utf-8")
            return data

        return folder.name, self.pool.submit(work).result(timeout=60)

    def close(self):
        self.stopped.set()
        self.thread.join(timeout=5)
        self.pool.shutdown(wait=True, cancel_futures=True)
