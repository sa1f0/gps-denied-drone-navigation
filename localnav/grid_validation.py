"""Offline grid evaluation geometry. This module never connects to an autopilot.

XY are the user's local grid axes and Z is up. They are deliberately not called
North/East until the orientation of the physical grid has been measured.
"""
from pathlib import Path
import hashlib
import json
import math
import struct

import cv2
import numpy as np

from .geometry import similarity


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def mp4_atoms(path):
    """Inspect top-level boxes, not random 'moov' byte strings in compressed data."""
    path = Path(path)
    total, offset, boxes, errors = path.stat().st_size, 0, [], []
    with path.open("rb") as f:
        for _ in range(10000):
            if offset == total:
                break
            f.seek(offset)
            h = f.read(16)
            if len(h) < 8:
                errors.append(f"Incomplete box header at {offset}")
                break
            size, raw = struct.unpack(">I4s", h[:8])
            header = 8
            if size == 1:
                if len(h) < 16:
                    errors.append("Incomplete extended box size")
                    break
                size, header = struct.unpack(">Q", h[8:16])[0], 16
            elif size == 0:
                size = total - offset
            tag = raw.decode("ascii", errors="replace")
            complete = size >= header and offset + size <= total
            boxes.append(dict(offset=offset, type=tag, size=size, complete=complete))
            if not complete:
                errors.append(f"Invalid or truncated box at {offset}")
                break
            offset += size
    return dict(file_bytes=total, boxes=boxes, errors=errors,
                top_level_moov=any(b["type"] == "moov" and b["complete"] for b in boxes))


def load_camera(path):
    data = read_json(path)
    if data.get("model") != "pinhole":
        raise ValueError("Use a pinhole calibration of the actual decoded recording mode; fisheye needs its own rectification")
    K = np.asarray(data["camera_matrix"], np.float64)
    D = np.asarray(data["distortion"], np.float64)
    size = tuple(data["image_size"])
    if K.shape != (3, 3) or len(size) != 2 or min(size) <= 0 or not np.isfinite(K).all():
        raise ValueError("Invalid camera calibration")
    if K[0, 0] <= 0 or K[1, 1] <= 0 or D.size not in (4, 5, 8, 12, 14) or not np.isfinite(D).all():
        raise ValueError("Invalid focal lengths or distortion coefficients")
    return dict(K=K, D=D, size=size, metadata=data)


def camera_at_size(camera, size):
    """Only resize the same full image; reject undocumented crops/aspect changes."""
    w, h = size
    sw, sh = camera["size"]
    if abs(w / h - sw / sh) > 1e-3:
        raise ValueError("Calibration aspect ratio differs from image; calibrate the actual crop/readout mode")
    sx, sy = w / sw, h / sh
    K = camera["K"].copy()
    K[0, 0] *= sx
    K[1, 1] *= sy
    K[0, 2] = (K[0, 2] + .5) * sx - .5
    K[1, 2] = (K[1, 2] + .5) * sy - .5
    return K, camera["D"]


def read_image(path, max_edge=1280, camera=None):
    raw = cv2.imread(str(path))
    if raw is None:
        raise ValueError(f"Cannot read image: {path}")
    h, w = raw.shape[:2]
    scale = min(1., max_edge / max(w, h))
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    image = cv2.resize(raw, (nw, nh), interpolation=cv2.INTER_AREA) if scale < 1 else raw.copy()
    # Explicit pixel-center resize transform; annotations refer to raw image pixels.
    A = np.array([[nw / w, 0, (nw / w - 1) / 2],
                  [0, nh / h, (nh / h - 1) / 2], [0, 0, 1.]], np.float64)
    K = None
    if camera is not None:
        K0, D = camera_at_size(camera, (w, h))
        K = A @ K0
        image = cv2.undistort(image, K, D, None, K)
    return image, A, K


def transform(points, H):
    points = np.asarray(points, np.float64).reshape(-1, 2)
    q = np.column_stack((points, np.ones(len(points)))) @ np.asarray(H).T
    if np.any(np.abs(q[:, 2]) < 1e-10):
        raise ValueError("Projection at infinity")
    result = q[:, :2] / q[:, 2:3]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite projection")
    return result


def annotation_points(gcps, grid, A=None, camera=None, raw_size=None, K=None):
    uv, xyz, roles = [], [], []
    for item in gcps:
        point = grid[item["point_id"]]
        uv.append([item["u"], item["v"]])
        xyz.append(point)
        roles.append(item.get("role", "fit"))
    uv = np.asarray(uv, np.float64).reshape(-1, 2)
    xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
    if camera is not None and len(uv):
        K0, D = camera_at_size(camera, raw_size)
        uv = cv2.undistortPoints(uv.reshape(-1, 1, 2), K0, D, P=K0).reshape(-1, 2)
    if A is not None and len(uv):
        uv = transform(uv, A)
    return uv, xyz, np.array([r == "fit" for r in roles], bool)


def fit_ground_map(uv, xyz, fit, image_shape):
    if fit.sum() < 4 or len(np.unique(uv[fit], axis=0)) < 4:
        raise ValueError("At least four distinct visible ground controls are required for a reference homography")
    if np.ptp(xyz[:, 2]) > 1e-6:
        raise ValueError("Ground homography supports one plane Z=0 only")
    if cv2.contourArea(cv2.convexHull(xyz[fit, :2].astype(np.float32))) < .01:
        raise ValueError("Ground controls are collinear or too close")
    H, _ = cv2.findHomography(uv[fit], xyz[fit, :2], 0)
    if H is None or not np.isfinite(H).all():
        raise ValueError("Degenerate ground control geometry")
    residual = np.linalg.norm(transform(uv, H) - xyz[:, :2], axis=1)
    hull = cv2.convexHull(uv[fit].astype(np.float32))
    fraction = cv2.contourArea(hull) / (image_shape[0] * image_shape[1])
    if fraction < .02:
        raise ValueError("Controls span less than two percent of the image; geometry is too weak")
    return H, hull, dict(fit_points=int(fit.sum()), check_points=int((~fit).sum()),
                         fit_rmse_m=float(np.sqrt(np.mean(residual[fit] ** 2))),
                         check_errors_m=residual[~fit].tolist(), control_coverage=float(fraction))


def solve_camera_pose(uv, xyz, K, max_reprojection=3., min_inliers=6):
    """Camera center C=-R.T*t in grid XYZ, not the optical-axis ground point."""
    uv, xyz = np.asarray(uv, np.float64), np.asarray(xyz, np.float64)
    if len(uv) < max(4, min_inliers):
        return None
    if cv2.contourArea(cv2.convexHull(uv.astype(np.float32))) < 16:
        return None
    ok, r, t, mask = cv2.solvePnPRansac(xyz, uv, K, np.zeros(5),
        iterationsCount=200, reprojectionError=max_reprojection, confidence=.999,
        flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or mask is None or len(mask) < min_inliers:
        # Some OpenCV builds fail their EPnP RANSAC initializer on regular
        # coplanar controls. The planar iterative initializer is also valid;
        # retain it only if the actual pixel residuals meet the same gate.
        ok, r, t = cv2.solvePnP(xyz, uv, K, np.zeros(5), flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        predicted = cv2.projectPoints(xyz,r,t,K,np.zeros(5))[0].reshape(-1,2)
        ids = np.flatnonzero(np.linalg.norm(predicted-uv,axis=1)<=max_reprojection)
        if len(ids)<min_inliers:
            return None
    else:
        ids = mask.ravel()
    r, t = cv2.solvePnPRefineLM(xyz[ids], uv[ids], K, np.zeros(5), r, t)
    R, _ = cv2.Rodrigues(r)
    C = (-R.T @ t).ravel()
    depths = (xyz[ids] @ R.T + t.ravel())[:, 2]
    projected, _ = cv2.projectPoints(xyz[ids], r, t, K, np.zeros(5))
    errors = np.linalg.norm(projected.reshape(-1, 2) - uv[ids], axis=1)
    if C[2] <= 0 or not np.isfinite(C).all() or np.any(depths <= 0) or np.percentile(errors, 95) > max_reprojection:
        return None
    return dict(camera_xyz_m=C.tolist(), rotation_world_to_camera=R.tolist(),
                pnp_inliers=int(len(ids)), pnp_reprojection_p95_px=float(np.percentile(errors, 95)))


def register_ground(frame, reference, sift, matcher, camera_K=None, min_inliers=16, features=None):
    kp, desc = features if features is not None else sift.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
    rkp, rd = reference["features"]
    if desc is None or rd is None or min(len(desc), len(rd)) < min_inliers:
        return None, "too_few_features"
    pairs = matcher.knnMatch(desc, rd, k=2)
    good = [a for pair in pairs if len(pair) == 2 for a, b in [pair] if a.distance < .8 * b.distance]
    # Only the declared ground-control hull may be treated as planar ground.
    hull = reference["ground_hull"]
    good = [m for m in good if cv2.pointPolygonTest(hull, rkp[m.trainIdx].pt, False) >= 0]
    if len(good) < min_inliers:
        return None, "too_few_ground_matches"
    src = np.float32([kp[m.queryIdx].pt for m in good])
    dst = np.float32([rkp[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3., maxIters=3000, confidence=.999)
    if H is None or mask is None or not np.isfinite(H).all():
        return None, "homography_failed"
    keep = mask.ravel().astype(bool)
    count, ratio = int(keep.sum()), float(keep.mean())
    if count < min_inliers or ratio < .45:
        return None, "too_few_geometric_inliers"
    coverage = cv2.contourArea(cv2.convexHull(src[keep])) / (frame.shape[0] * frame.shape[1])
    if count < min_inliers or ratio < .45 or coverage < .08:
        return None, "weak_or_clustered_inliers"
    err = float(np.median(np.linalg.norm(transform(src[keep], H) - dst[keep], axis=1)))
    if err > 2.5:
        return None, "large_reprojection_error"
    total_H = reference["pixel_to_grid"] @ H
    h, w = frame.shape[:2]
    pixel = [camera_K[0, 2], camera_K[1, 2]] if camera_K is not None else [(w - 1) / 2, (h - 1) / 2]
    in_ref = transform([pixel], H)[0]
    if cv2.pointPolygonTest(hull, tuple(in_ref.astype(float)), False) < 0:
        return None, "center_outside_surveyed_ground"
    ground = transform([pixel], total_H)[0]
    result = dict(reference_id=reference["id"], ground_xy_m=ground.tolist(),
                  inliers=count, inlier_ratio=ratio, coverage=float(coverage),
                  reprojection_median_px=err)
    if camera_K is not None:
        xy = transform(dst[keep], reference["pixel_to_grid"])
        pose = solve_camera_pose(src[keep], np.column_stack((xy, np.zeros(len(xy)))), camera_K)
        if pose is not None:
            result.update(pose)
    return result, "accepted"


def match_reference_image(frame, reference, sift, matcher, min_inliers=16, features=None):
    """Verify a place-image match without inventing a metric image-to-ground map."""
    kp, desc = features if features is not None else sift.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
    rkp, rd = reference["features"]
    if desc is None or rd is None or min(len(desc), len(rd)) < min_inliers:
        return None
    pairs = matcher.knnMatch(desc, rd, k=2)
    good = [a for pair in pairs if len(pair) == 2 for a, b in [pair] if a.distance < .8 * b.distance]
    if len(good) < min_inliers:
        return None
    src = np.float32([kp[m.queryIdx].pt for m in good])
    dst = np.float32([rkp[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3., maxIters=3000, confidence=.999)
    if H is None or mask is None or not np.isfinite(H).all():
        return None
    keep = mask.ravel().astype(bool)
    n, ratio = int(keep.sum()), float(keep.mean())
    if n < min_inliers or ratio < .45:
        return None
    coverage = cv2.contourArea(cv2.convexHull(src[keep])) / (frame.shape[0]*frame.shape[1])
    if n < min_inliers or ratio < .45 or coverage < .08:
        return None
    result = dict(reference_id=reference["id"], inliers=n, inlier_ratio=ratio,
                  coverage=float(coverage), query_to_reference=H.tolist(),
                  reference_xy_m=reference.get("coarse_xy_m"))
    if reference.get("anchor_processed_uv"):
        try:
            uv = transform([reference["anchor_processed_uv"]], np.linalg.inv(H))[0]
        except (ValueError, np.linalg.LinAlgError):
            return None
        h,w = frame.shape[:2]
        if not 0<=uv[0]<w or not 0<=uv[1]<h:
            return None
        result["projected_marker_uv"] = uv.tolist()
    return result


def longest_gap(times, start, end):
    values = sorted(t for t in times if start <= t <= end)
    return max(np.diff([start, *values, end]).tolist(), default=0.)


