"""Optical flow at camera speed, with map matching beside it in a separate process.

One camera feeds both. Flow always goes first. Whenever the matcher is free it gets the newest
photo, and its answer is used at the time that photo was taken. See flow_fusion.py.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
import os
from pathlib import Path
import time

from .dataset import camera_arm_timestamp
from .flow_fusion import FlowMapFilter
from .flow_pipeline import FlowPipeline, Lens
from .flow_runtime import FlowRuntime

_matcher = None


class MapMatcher:
    """Finds the camera's position on the map from one photo.

    With a guess, the nearest map tiles are checked first and a strong match ends the search.
    Without one, the network ranks all tiles and each photo checks the best few not yet tried.
    Plain ground looks alike to the network, so the right tile may be far down its list.
    """

    STRONG = 50, .8   # Inliers and their share.

    def __init__(self, map_path, index_dir, encoder, config, candidates=5, root="."):
        from .registration_verified import VerifiedRegistrar
        from .retrieval import Retriever, digest
        self.config, self.candidates, self.lens, self.tried = config, candidates, None, set()
        spec, root = json.loads(Path(map_path).read_text(encoding="utf-8")), Path(root)
        self.retriever = Retriever(index_dir, encoder)
        if digest(root / spec["image"]) != self.retriever.metadata["map_sha256"]:
            raise ValueError("The map image changed after its index was made")
        self.tiles = self.retriever.metadata["tiles"]
        self.registrar = VerifiedRegistrar(spec, self.tiles, root)

    def _nearest(self, guess, count=3):
        def distance(tile):
            north, west, south, east = tile["north_east_bounds_m"]
            return math.hypot((north + south) / 2 - guess[0], (west + east) / 2 - guess[1])
        return sorted(self.tiles, key=distance)[:count]

    def _untried(self, image):
        ranked = [tile for tile, _ in self.retriever.search(image, len(self.tiles))]
        fresh = [tile for tile in ranked if tile["id"] not in self.tried]
        if not fresh:
            self.tried, fresh = set(), ranked
        self.tried.update(tile["id"] for tile in fresh[:self.candidates])
        return fresh[:self.candidates]

    def _search(self, image, height, camera, tilt, guess):
        features, fixes = self.registrar.describe(image), []
        check = lambda tile: self.registrar.match(image, tile, height, camera, tilt, features)
        checked = 0
        for tile in self._nearest(guess) if guess is not None else ():
            checked += 1
            fix = check(tile)
            if fix and fix.inliers >= self.STRONG[0] and fix.inlier_ratio >= self.STRONG[1]:
                self.tried = set()
                return fix, checked
            fixes.append(fix)
        if not any(fixes):
            tiles = self._untried(image)
            checked += len(tiles)
            fixes += map(check, tiles)
        fix = self.registrar.choose(fixes)
        if fix:
            self.tried = set()
        return fix, checked

    def __call__(self, jpeg, height, angles, guess=None):
        import cv2
        import numpy as np
        from .geometry import ground_point_to_vehicle
        started = time.perf_counter()
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        size = image.shape[1::-1]
        self.lens = self.lens or Lens(self.config, size)
        image = self.lens(image)
        tilt = (0., 0., angles[2]) if self.config.stabilised else tuple(map(float, angles))
        focal, cx, cy = self.lens.full[0, 0], self.lens.full[0, 2], self.lens.full[1, 2]
        camera = dict(hfov_deg=math.degrees(2 * math.atan(size[0] / (2 * focal))), lever_frd_m=[0., 0., 0.])
        fix, checked = self._search(image, height, camera, tilt, guess)
        result = dict(found=False)
        if fix:
            # The lens centre is not exactly the middle of the image once the camera is calibrated.
            u, v = cv2.perspectiveTransform(np.float64([[[cx, cy]]]), fix.homography)[0, 0]
            north, east = ground_point_to_vehicle(*self.registrar.geometry.pixel_to_ne(u, v), height, *tilt, [0., 0., 0.])
            result = dict(found=True, north=float(north), east=float(east), sigma_m=fix.sigma_m, inliers=fix.inliers,
                          ratio=fix.inlier_ratio)
        return result | dict(tiles_checked=checked, match_s=time.perf_counter() - started)


def _start(threads, settings):
    global _matcher
    import cv2
    cv2.setNumThreads(threads)
    if hasattr(os, "nice"):
        os.nice(5)   # Flow comes first when the processor is busy.
    _matcher = MapMatcher(**settings)


def match_photo(*photo):
    return _matcher(*photo)


def _ready():
    return _matcher is not None


def map_process(threads=2, **settings):
    """A separate process with the network and the map already loaded."""
    names = "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"
    before = {name: os.environ.get(name) for name in names}
    os.environ.update(dict.fromkeys(names, str(threads)))
    try:
        pool = ProcessPoolExecutor(1, multiprocessing.get_context("spawn"), _start, (threads, settings))
        try:
            pool.submit(_ready).result(timeout=120)
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        return pool
    finally:
        for name, value in before.items():
            os.environ.pop(name) if value is None else os.environ.update({name: value})


class FusedPipeline(FlowPipeline):
    def __init__(self, config=None, fusion=None):
        super().__init__(config)
        self.fusion = FlowMapFilter(fusion)

    def update(self, time, rectified, pose, mask=None):
        return self.fusion.flow(super().update(time, rectified, pose, mask))


class FusedRuntime(FlowRuntime):
    """`submit(jpeg, height, angles, guess)` starts a match and returns a future."""

    def __init__(self, pipeline, submit, *, every_s=.5, **options):
        super().__init__(pipeline, **options)
        self.submit, self.every_s = submit, every_s
        self.job = None
        self.last_match = -math.inf
        self.match_ages = []

    async def process(self, frame):
        stamp = camera_arm_timestamp(frame) / 1e9
        self._collect()
        await super().process(frame)
        self._collect()
        if self.job is None and stamp - self.last_match >= self.every_s:
            pose = self.pipeline.orientation(stamp)
            if pose.height is not None:
                self.last_match = stamp
                self.job = stamp, self.submit(frame["jpeg"], pose.height, tuple(pose.angles),
                                               self.pipeline.fusion.guess)

    def _collect(self):
        if self.job is None or not self.job[1].done():
            return
        (stamp, future), self.job = self.job, None
        fusion, row = self.pipeline.fusion, dict(t=stamp, done_s=self.clock(), event="map_match")
        try:
            row |= future.result()
        except Exception as error:   # Flow carries on without the map.
            row |= dict(found=False, error=repr(error))
            self.counts["map_errors"] += 1
        row["action"] = fusion.match(stamp, row["north"], row["east"], row["sigma_m"]) if row["found"] else "not_found"
        self.counts[f"map_{row['action']}"] += 1
        self.match_ages.append(row["done_s"] - stamp)
        if self.recorder:
            position = fusion.map_position
            self.recorder.add("events", row | dict(map_position=position.tolist() if position is not None else None,
                heading_error_deg=math.degrees(fusion.state[2]), scale_error=float(fusion.state[3])))

    def summary(self):
        ages = sorted(self.match_ages)
        return super().summary() | dict(map_matches=len(ages), map_age_s_p50=ages[len(ages) // 2] if ages else None)
