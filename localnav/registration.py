from dataclasses import dataclass
import math
import cv2
import numpy as np
from .geometry import MapGeometry, camera_gsd, ground_point_to_vehicle


@dataclass
class Fix:
    north: float
    east: float
    inliers: int
    inlier_ratio: float
    reprojection_px: float
    coverage: float
    sigma_m: float
    tile_id: str
    camera_gsd_m: float
    homography: np.ndarray


class Registrar:
    def __init__(self, map_spec, tiles, root):
        self.geometry = MapGeometry(**map_spec["geometry"])
        self.sift = cv2.SIFT_create(nfeatures=2000)
        self.matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
        self.cache = {}
        for tile in tiles:
            image = cv2.imread(str(root / tile["image"]))
            if image is None:
                raise FileNotFoundError(tile["image"])
            kp, desc = self.sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
            self.cache[tile["id"]] = (kp, desc, image.shape[:2])

    def match(self, frame, tile, altitude_m, camera, attitude=(0., 0., 0.), features=None):
        if altitude_m < .3 or max(abs(attitude[0]), abs(attitude[1])) > math.radians(25):
            return None
        h, w = frame.shape[:2]
        kp, desc = features if features is not None else self.sift.detectAndCompute(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
        sat_kp, sat_desc, shape = self.cache[tile["id"]]
        if desc is None or sat_desc is None or min(len(desc), len(sat_desc)) < 16:
            return None
        pairs = self.matcher.knnMatch(desc, sat_desc, k=2)
        matches = [p[0] for p in pairs if len(p) == 2 and p[0].distance < .8 * p[1].distance]
        if len(matches) < 16:
            return None
        source = np.float32([kp[m.queryIdx].pt for m in matches])
        target = np.float32([sat_kp[m.trainIdx].pt for m in matches])
        H, mask = cv2.findHomography(source, target, cv2.RANSAC, 3., maxIters=2000, confidence=.995)
        if H is None or mask is None or not np.isfinite(H).all():
            return None
        accepted = mask.ravel().astype(bool)
        inliers = int(accepted.sum())
        if inliers < 16:   # RANSAC can return a transform that no point agrees with.
            return None
        ratio = inliers / len(matches)
        coverage = cv2.contourArea(cv2.convexHull(source[accepted])) / (w * h)
        if ratio < .45 or coverage < .12:
            return None
        def project(points):
            return cv2.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), H).reshape(-1, 2)
        center = project([[(w-1)/2, (h-1)/2]])[0]
        corners = project([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
        if not np.isfinite(corners).all() or not cv2.isContourConvex(corners.astype(np.float32)):
            return None
        if not (-.5 <= center[0] < shape[1]-.5 and -.5 <= center[1] < shape[0]-.5):
            return None
        reprojection = float(np.median(np.linalg.norm(project(source[accepted]) - target[accepted], axis=1)))
        if reprojection > 2.5:
            return None
        u0, v0, sx, sy = tile["pixel_transform"]
        # Reject wrong scale even if a repeated texture produces a plausible homography.
        map_corners = corners * [sx, sy] + [u0, v0]
        footprint = float(np.linalg.norm((map_corners[1]-map_corners[0]) *
                                         [self.geometry.width_m/self.geometry.width_px,
                                          self.geometry.height_m/self.geometry.height_px]))
        gsd = camera_gsd(altitude_m, camera["hfov_deg"], w)
        expected = gsd * w
        if not .55 < footprint / expected < 1.8:
            return None
        u, v = center * [sx, sy] + [u0, v0]
        if not (-.5 <= u < self.geometry.width_px-.5 and -.5 <= v < self.geometry.height_px-.5):
            return None
        north, east = self.geometry.pixel_to_ne(u, v)
        north, east = ground_point_to_vehicle(north, east, altitude_m, *attitude,
                                              camera["lever_frd_m"])
        sigma = max(.15, reprojection * max(sx*self.geometry.width_m/self.geometry.width_px,
                                           sy*self.geometry.height_m/self.geometry.height_px))
        map_transform = np.array([[sx, 0, u0], [0, sy, v0], [0, 0, 1.]])
        return Fix(float(north), float(east), inliers, ratio, reprojection, coverage, sigma, tile["id"], gsd,
                   map_transform @ H)

    def localize(self, frame, candidates, altitude, camera, attitude=(0., 0., 0.)):
        features = self.sift.detectAndCompute(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),None)
        fixes = [self.match(frame, tile, altitude, camera, attitude,features) for tile, _ in candidates]
        fixes = sorted((f for f in fixes if f), key=lambda f: f.inliers*f.coverage, reverse=True)
        if not fixes:
            return None
        # Independent candidate agreement; do not accept competing repeated-pattern locations.
        if any(math.hypot(f.north-fixes[0].north, f.east-fixes[0].east) > .75
               and f.inliers > .7*fixes[0].inliers for f in fixes[1:]):
            return None
        return fixes[0]
