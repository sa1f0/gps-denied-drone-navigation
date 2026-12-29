"""Local feature registration to a measured, flat orthophoto for field replay."""

from collections import OrderedDict
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .geometry import MapGeometry
from .feature_matching import flann, indexed_ratio_matches, reciprocal_ratio, trained_flann
from .retrieval import Encoder, digest
from .tiling import axis_starts, metric_tile_size


ENU_TO_NED = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])


def root_features(image, sift):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(gray)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is not None:
        descriptors = np.sqrt(descriptors / (descriptors.sum(axis=1, keepdims=True) + 1e-12))
    return keypoints, descriptors


def mutual_ratio_matches(matcher, query, reference, ratio=.8):
    forward = matcher.knnMatch(query, reference, k=2)
    backward = matcher.knnMatch(reference, query, k=2)
    return reciprocal_ratio(forward, backward, ratio)


def project(points, matrix):
    return cv2.perspectiveTransform(np.asarray(points, dtype=np.float64).reshape(-1, 1, 2), matrix).reshape(-1, 2)


def hull_area(points):
    return cv2.contourArea(cv2.convexHull(points.astype(np.float32))) if len(points) >= 3 else 0.


@dataclass(frozen=True)
class MapWindow:
    x: int
    y: int
    width: int
    height: int

    @property
    def name(self):
        return f"{self.x},{self.y}:{self.width}x{self.height}"

    def crop(self, image):
        return image[self.y:self.y + self.height, self.x:self.x + self.width]


def overlapping_windows(geometry, widths_m):
    dimensions = dict(width_px=geometry.width_px, height_px=geometry.height_px,
                      width_m=geometry.width_m, height_m=geometry.height_m)
    windows = {}
    for width_m in widths_m:
        width, height = metric_tile_size(dimensions, width_m, width_m)
        for y in axis_starts(geometry.height_px, height, .5):
            for x in axis_starts(geometry.width_px, width, .5):
                window = MapWindow(x, y, width, height)
                windows[window] = None
    return list(windows)


class FieldMap:
    """Search an orthophoto and verify shortlisted alignments in measured map coordinates."""

    def __init__(self, specification, *, search="whole", widths_m=(8., 16., 24.),
                 top_k=5, encoders=None, estimator="magsac", reuse_match_indexes=True):
        started = perf_counter()
        specification = Path(specification).resolve()
        spec = json.loads(specification.read_text(encoding="utf-8-sig"))
        if spec.get("simulation_scale_only", True) or not spec.get("north_up_confirmed"):
            raise ValueError("Supply a measured, north-up field map from prepare_field_map.py.")
        source_geometry = MapGeometry(**spec["geometry"])
        image_path = specification.parent / Path(spec["image"]).name
        image = cv2.imdecode(np.frombuffer(image_path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (source_geometry.height_px, source_geometry.width_px):
            raise ValueError("The orthophoto is unreadable or its dimensions disagree with map.json.")
        height, width = image.shape[:2]
        scale = min(1., 2200 / max(width, height))
        if scale < 1.:
            width, height = round(width * scale), round(height * scale)
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        self.geometry = MapGeometry(width, height, source_geometry.width_m, source_geometry.height_m,
                                    source_geometry.origin)
        if self.geometry.origin != "center":
            raise ValueError("Field replay expects a map with a centre origin.")
        self.origin = spec.get("ekf_origin")
        self.image = image
        self.search = search
        self.windows = ([MapWindow(0, 0, width, height)] if search == "whole"
                        else overlapping_windows(self.geometry, widths_m))
        self.top_k = top_k
        self.estimator = {"magsac": cv2.USAC_MAGSAC, "ransac": cv2.RANSAC}[estimator]
        self.sift = cv2.SIFT_create(nfeatures=3200, contrastThreshold=.015)
        self.matcher = flann()
        self.reuse_match_indexes = reuse_match_indexes
        self.reference_indexes = OrderedDict()
        self.features = {window: root_features(window.crop(image), self.sift) for window in self.windows}
        if not any(descriptors is not None and len(descriptors) >= 16 for _, descriptors in self.features.values()):
            raise ValueError("The orthophoto has too few local features for registration.")
        self.query_encoder = self.embeddings = None
        if search == "cnn":
            self.prepare_shortlist(encoders)
        self.setup_ms = (perf_counter() - started) * 1000

    def prepare_shortlist(self, encoders):
        if encoders is None:
            raise ValueError("Select the ONNX directory containing drone.onnx, sat.onnx and export.json.")
        directory = Path(encoders)
        metadata = json.loads((directory / "export.json").read_text(encoding="utf-8-sig"))
        for name in ("sat", "drone"):
            if digest(directory / f"{name}.onnx") != metadata.get(f"{name}_sha256"):
                raise ValueError("Use the drone and reference ONNX files with their matching export.json.")
        reference_encoder = Encoder(directory / "sat.onnx")
        self.embeddings = np.vstack([reference_encoder(window.crop(self.image))[0] for window in self.windows])
        del reference_encoder
        self.query_encoder = Encoder(directory / "drone.onnx")

    def candidate_windows(self, frame):
        if self.query_encoder is None:
            return [(window, None) for window in self.windows]
        # The encoder returns unit-length vectors, so the dot product is cosine similarity.
        scores = self.embeddings @ self.query_encoder(frame)[0]
        ranked = np.argsort(-scores, kind="stable")[:self.top_k]
        return [(self.windows[index], float(scores[index])) for index in ranked]

    def match(self, frame, intrinsics, expected_rotation, expected_agl):
        started = perf_counter()
        candidates = self.candidate_windows(frame)
        rank_ms = (perf_counter() - started) * 1000 if self.query_encoder is not None else None
        features = root_features(frame, self.sift)
        query = features[1]
        query_index = trained_flann(query) if self.reuse_match_indexes and query is not None and len(query) >= 16 else None
        observations = []
        for window, similarity in candidates:
            result = self.match_window(frame.shape[:2], features, window, intrinsics, expected_rotation,
                                       expected_agl, query_index=query_index)
            observations.append(result | {"window": window.name, "similarity": similarity})
        diagnostics = {"candidates": len(observations), "candidate_ids": [row["window"] for row in observations],
                       "candidate_scores": [row["similarity"] for row in observations],
                       "candidate_statuses": [row["reason"] for row in observations], "retrieval_ms": rank_ms}
        passing = [row for row in observations if row["reason"] == "geometry_passed"]
        if not passing:
            result = max(observations, key=lambda row: (row["inliers"], row["matches"]))
            return result | diagnostics
        strongest = max(passing, key=lambda row: (row["inliers"], row["coverage"], -row["reprojection_px"]))
        if any(np.linalg.norm(row["position"] - strongest["position"]) > 1. for row in passing):
            return {"reason": "conflicting_map_windows", "inliers": strongest["inliers"]} | diagnostics
        return strongest | diagnostics

    def reference_index(self, window, descriptors):
        if window not in self.reference_indexes:
            if len(self.reference_indexes) >= 16:
                self.reference_indexes.popitem(last=False)
            self.reference_indexes[window] = trained_flann(descriptors)
        self.reference_indexes.move_to_end(window)
        return self.reference_indexes[window]

    def match_window(self, shape, features, window, intrinsics, expected_rotation, expected_agl, *, query_index=None):
        keypoints, descriptors = features
        result = {"reason": "too_few_features", "matches": 0, "inliers": 0}
        if descriptors is None or len(descriptors) < 16:
            return result
        reference_points, reference_descriptors = self.features[window]
        if reference_descriptors is None or len(reference_descriptors) < 16:
            return result | {"reason": "too_few_reference_features"}
        if query_index is None:
            matches = mutual_ratio_matches(self.matcher, descriptors, reference_descriptors)
        else:
            reference_index = self.reference_index(window, reference_descriptors)
            matches = indexed_ratio_matches(query_index, reference_index, descriptors, reference_descriptors)
        result.update(reason="too_few_mutual_matches", matches=len(matches))
        if len(matches) < 16:
            return result
        query = np.float32([keypoints[item.queryIdx].pt for item in matches])
        reference = np.float32([reference_points[item.trainIdx].pt for item in matches])
        warp, mask = cv2.findHomography(query, reference, self.estimator, 3., maxIters=3000, confidence=.995)
        result["reason"] = "invalid_homography"
        if warp is None or mask is None or not np.isfinite(warp).all():
            return result
        keep = mask.ravel().astype(bool)
        query, reference = query[keep], reference[keep]
        height, width = shape
        coverage = hull_area(query) / (width * height)
        result.update(reason="weak_consensus", inliers=len(query), coverage=coverage,
                      inlier_ratio=len(query) / len(matches))
        if len(query) < 16 or result["inlier_ratio"] < .45 or coverage < .08:
            return result

        corners = np.float64([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
        depth = corners @ warp[2, :2] + warp[2, 2]
        result["reason"] = "implausible_footprint"
        if not (np.all(depth > 0) or np.all(depth < 0)):
            return result
        footprint = project(corners, warp).astype(np.float32)
        if not np.isfinite(footprint).all() or not cv2.isContourConvex(footprint):
            return result
        area = cv2.contourArea(footprint, oriented=True)
        if area <= 0 or hull_area(reference) < .08 * area:
            return result
        w, h = window.width, window.height
        reference_corners = np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
        overlap, _ = cv2.intersectConvexConvex(footprint, reference_corners)
        if overlap < .35 * area:
            return result
        try:
            reverse_error = np.linalg.norm(project(reference, np.linalg.inv(warp)) - query, axis=1)
        except np.linalg.LinAlgError:
            return result
        result["symmetric_error_px"] = float(max(np.median(reverse_error),
                                                 np.median(np.linalg.norm(project(query, warp) - reference, axis=1))))
        if not np.isfinite(result["symmetric_error_px"]) or result["symmetric_error_px"] > 3.:
            return result | {"reason": "large_transfer_error"}

        # OpenCV's pose solver takes 3D world points in right-handed east/north/up.
        world = np.array([(east, north, 0.) for north, east in
                          (self.geometry.pixel_to_ne(u + window.x, v + window.y) for u, v in reference)])
        poses = planar_poses(world, query, intrinsics, expected_rotation, expected_agl)
        if not poses:
            return result | {"reason": "pose_failed_checks"}
        position, height_agl, error = poses[0]
        if len(poses) > 1 and poses[1][2] <= error + .4 and np.linalg.norm(poses[1][0] - position) > .75:
            return result | {"reason": "ambiguous_planar_pose"}
        if (abs(position[0]) > self.geometry.height_m / 2 or abs(position[1]) > self.geometry.width_m / 2):
            return result | {"reason": "camera_outside_map"}
        return result | {"reason": "geometry_passed", "position": position, "map_agl_m": height_agl,
                         "reprojection_px": error}


def planar_poses(world, query, intrinsics, expected_rotation, expected_agl):
    try:
        found, rotations, translations, _ = cv2.solvePnPGeneric(
            world, query, intrinsics, None, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return []
    poses = []
    for rotation, translation in zip(rotations, translations):
        if not found or not (np.isfinite(rotation).all() and np.isfinite(translation).all()):
            continue
        matrix = cv2.Rodrigues(rotation)[0]
        camera = (-matrix.T @ translation).ravel()
        agl = float(camera[2])
        direction = ENU_TO_NED @ matrix.T
        if agl < .35 or direction[2, 2] < .75:
            continue
        if np.any((world @ matrix.T + translation.ravel())[:, 2] <= 0):
            continue
        if expected_agl is not None and abs(agl - expected_agl) > max(.75, .30 * expected_agl):
            continue
        if expected_rotation is not None:
            cos_angle = (np.trace(expected_rotation.T @ direction) - 1) / 2
            if cos_angle < np.cos(np.deg2rad(22)):
                continue
        reprojection = cv2.projectPoints(world, rotation, translation, intrinsics, None)[0]
        error = float(np.median(np.linalg.norm(reprojection.reshape(-1, 2) - query, axis=1)))
        if np.isfinite(error) and error <= 2.5:
            poses.append((camera[[1, 0]], agl, error))
    return sorted(poses, key=lambda pose: pose[2])
