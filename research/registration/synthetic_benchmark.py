#!/usr/bin/env python3
"""Synthetic SIFT/FAISS benchmark for GPS-denied UAV visual geolocalization.

Examples:
  python synthetic_benchmark.py --reference-dir maps --views 20
  python synthetic_benchmark.py --coordinate 31.95,35.91,16 --coordinate 24.4,54.4,16
"""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.request import urlopen

import cv2
import faiss
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


@dataclass
class MapReference:
    name: str
    image: np.ndarray


@dataclass
class FrameResult:
    map_name: str
    reference_image: np.ndarray
    frame: np.ndarray
    homography_true: np.ndarray
    homography_est: np.ndarray | None
    matches: list[cv2.DMatch]
    keypoints_frame: list[cv2.KeyPoint]
    keypoints_map: list[cv2.KeyPoint]
    inlier_mask: np.ndarray | None
    mre: float
    inlier_ratio: float
    extraction_ms: float
    faiss_ms: float
    ransac_ms: float


def _procedural_map(width: int = 1400, height: int = 1000, seed: int = 7) -> np.ndarray:
    """Create a richly textured fallback map that gives SIFT useful landmarks."""
    rng = np.random.default_rng(seed)
    image = np.zeros((height, width, 3), np.uint8)
    image[:] = (55, 105, 70)
    for _ in range(180):
        x, y = int(rng.integers(0, width)), int(rng.integers(0, height))
        color = (int(rng.integers(35, 120)), int(rng.integers(70, 170)), int(rng.integers(35, 110)))
        cv2.circle(image, (x, y), int(rng.integers(5, 32)), color, -1)
    for _ in range(40):
        x1, y1 = int(rng.integers(0, width)), int(rng.integers(0, height))
        x2, y2 = int(rng.integers(0, width)), int(rng.integers(0, height))
        cv2.line(image, (x1, y1), (x2, y2), (125, 125, 115), int(rng.integers(2, 8)))
    for y in range(80, height, 125):
        for x in range(80, width, 150):
            w, h = int(rng.integers(45, 110)), int(rng.integers(30, 90))
            cv2.rectangle(image, (x, y), (min(width - 1, x + w), min(height - 1, y + h)),
                          (145, 145, 135), -1)
            cv2.rectangle(image, (x, y), (min(width - 1, x + w), min(height - 1, y + h)),
                          (55, 55, 55), 2)
    return cv2.GaussianBlur(image, (3, 3), 0)


def _tile_xy(lat: float, lon: float, zoom: int) -> tuple[int, int]:
    n = 2 ** zoom
    x = int((lon + 180.0) / 360.0 * n)
    lat_rad = math.radians(max(-85.0511, min(85.0511, lat)))
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return x % n, max(0, min(n - 1, y))


def fetch_esri_3x3(lat: float, lon: float, zoom: int, tile_size: int = 256) -> np.ndarray:
    """Fetch and stitch a 3x3 Esri World Imagery neighborhood using urllib."""
    center_x, center_y = _tile_xy(lat, lon, zoom)
    n = 2 ** zoom
    canvas = np.zeros((tile_size * 3, tile_size * 3, 3), np.uint8)
    for row, dy in enumerate((-1, 0, 1)):
        for col, dx in enumerate((-1, 0, 1)):
            x, y = (center_x + dx) % n, max(0, min(n - 1, center_y + dy))
            url = f"https://server.arcgisonline.com/ArcGIS/rest/services/" \
                  f"World_Imagery/MapServer/tile/{zoom}/{y}/{x}"
            with urlopen(url, timeout=20) as response:
                data = np.frombuffer(response.read(), np.uint8)
            tile = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if tile is None:
                raise RuntimeError(f"Unable to decode Esri tile: {url}")
            tile = cv2.resize(tile, (tile_size, tile_size))
            canvas[row * tile_size:(row + 1) * tile_size,
                   col * tile_size:(col + 1) * tile_size] = tile
    return canvas


def load_references(directory: str | None, coordinates: Iterable[tuple[float, float, int]],
                    seed: int) -> list[MapReference]:
    references: list[MapReference] = []
    if directory:
        root = Path(directory)
        if not root.is_dir():
            raise FileNotFoundError(f"Reference directory does not exist: {root}")
        for path in sorted(p for p in root.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is not None:
                references.append(MapReference(path.stem, image))
    for index, (lat, lon, zoom) in enumerate(coordinates, 1):
        references.append(MapReference(f"Esri_{index}_{lat:.4f}_{lon:.4f}",
                                       fetch_esri_3x3(lat, lon, zoom)))
    if not references:
        references.append(MapReference("Procedural_Fallback", _procedural_map(seed=seed)))
    return references


def synthesize_view(reference: np.ndarray, rng: np.random.Generator,
                    frame_size: tuple[int, int] = (640, 480)) -> tuple[np.ndarray, np.ndarray]:
    frame_w, frame_h = frame_size
    map_h, map_w = reference.shape[:2]
    scale = float(rng.uniform(0.3, 0.9))
    source_w = min(map_w - 4, max(80, int(frame_w / scale)))
    source_h = min(map_h - 4, max(80, int(frame_h / scale)))
    x0 = int(rng.integers(2, max(3, map_w - source_w - 1)))
    y0 = int(rng.integers(2, max(3, map_h - source_h - 1)))
    src = np.float32([[x0, y0], [x0 + source_w, y0], [x0 + source_w, y0 + source_h], [x0, y0 + source_h]])

    # Perspective and roll perturbations approximate 5-35 degree oblique views.
    roll = math.radians(float(rng.uniform(-35, 35)))
    pitch = math.radians(float(rng.uniform(5, 35)))
    shear = math.tan(pitch) * 0.22
    cx, cy = frame_w / 2.0, frame_h / 2.0
    dst = np.float32([[0, 0], [frame_w - 1, 0], [frame_w - 1, frame_h - 1], [0, frame_h - 1]])
    dst[:, 0] += (dst[:, 1] - cy) * shear
    rotation = np.array([[math.cos(roll), -math.sin(roll)], [math.sin(roll), math.cos(roll)]])
    dst = (dst - [cx, cy]) @ rotation.T + [cx, cy]
    dst += rng.normal(0, 8, dst.shape).astype(np.float32)
    dst[:, 0] = np.clip(dst[:, 0], -frame_w * 0.25, frame_w * 1.25)
    dst[:, 1] = np.clip(dst[:, 1], -frame_h * 0.25, frame_h * 1.25)
    dst = dst.astype(np.float32)
    forward = cv2.getPerspectiveTransform(src, dst)
    frame = cv2.warpPerspective(reference, forward, (frame_w, frame_h), borderMode=cv2.BORDER_REFLECT)

    if rng.random() < 0.8:
        kernel = int(rng.integers(3, 10)) | 1
        motion_kernel = np.zeros((kernel, kernel), np.float32)
        motion_kernel[kernel // 2, :] = 1.0 / kernel
        angle = float(rng.uniform(-25, 25))
        rotation_matrix = cv2.getRotationMatrix2D((kernel / 2 - 0.5, kernel / 2 - 0.5), angle, 1)
        motion_kernel = cv2.warpAffine(motion_kernel, rotation_matrix, (kernel, kernel))
        total = float(motion_kernel.sum())
        if total > 0:
            motion_kernel /= total
        frame = cv2.filter2D(frame, -1, motion_kernel)
    alpha, beta = float(rng.uniform(0.75, 1.25)), float(rng.uniform(-25, 25))
    frame = cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)
    noise = rng.normal(0, 5.0, frame.shape).astype(np.float32)
    frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return frame, np.linalg.inv(forward).astype(np.float64)


def _corners(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    return np.float32([[[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]])


def evaluate_frame(reference: MapReference, frame: np.ndarray, h_true: np.ndarray,
                   sift: cv2.SIFT, index: faiss.IndexFlatL2,
                   reference_keypoints: list[cv2.KeyPoint]) -> FrameResult:
    start = time.perf_counter()
    query_keypoints, query_descriptors = sift.detectAndCompute(frame, None)
    extraction_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    pairs = [] if query_descriptors is None else index.search(
        query_descriptors.astype(np.float32), 2)
    faiss_ms = (time.perf_counter() - start) * 1000
    good: list[cv2.DMatch] = []
    if query_descriptors is not None and index.ntotal >= 2:
        distances, indices = pairs
        for row in range(len(distances)):
            d0, d1 = float(distances[row, 0]), float(distances[row, 1])
            if np.isfinite(d1) and d0 < 0.75 * d1:
                good.append(cv2.DMatch(row, int(indices[row, 0]), d0))

    h_est, mask, ransac_ms = None, None, 0.0
    if len(good) >= 4:
        src = np.float32([query_keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([reference_keypoints[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        start = time.perf_counter()
        h_est, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        ransac_ms = (time.perf_counter() - start) * 1000
    true_corners = cv2.perspectiveTransform(_corners(frame), h_true)
    estimated_corners = (cv2.perspectiveTransform(_corners(frame), h_est)
                         if h_est is not None else np.full_like(true_corners, np.nan))
    mre = float(np.mean(np.linalg.norm(true_corners - estimated_corners, axis=2))) \
        if h_est is not None else float("inf")
    inliers = int(mask.sum()) if mask is not None else 0
    return FrameResult(reference.name, reference.image, frame, h_true, h_est, good, query_keypoints,
                       reference_keypoints, mask, mre, inliers / len(good) if good else 0.0,
                       extraction_ms, faiss_ms, ransac_ms)


def _build_index(reference: np.ndarray, sift: cv2.SIFT) -> tuple[faiss.IndexFlatL2, list[cv2.KeyPoint]]:
    keypoints, descriptors = sift.detectAndCompute(reference, None)
    if descriptors is None or len(descriptors) < 2:
        raise RuntimeError("Reference image has fewer than two SIFT descriptors.")
    index = faiss.IndexFlatL2(descriptors.shape[1])
    index.add(descriptors.astype(np.float32))
    return index, keypoints


def _save_debug(result: FrameResult, path: Path) -> None:
    matches_mask = result.inlier_mask.ravel().tolist() if result.inlier_mask is not None else None
    overlay = cv2.drawMatches(result.frame, result.keypoints_frame,
                              result.reference_image, result.keypoints_map,
                              result.matches, None, matchesMask=matches_mask,
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite(str(path), overlay)


def parse_coordinate(value: str) -> tuple[float, float, int]:
    parts = value.split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("coordinate must be lat,lon,zoom")
    return float(parts[0]), float(parts[1]), int(parts[2])


def run(args: argparse.Namespace) -> None:
    references = load_references(args.reference_dir, args.coordinate, args.seed)
    rng = np.random.default_rng(args.seed)
    sift = cv2.SIFT_create()
    results: list[FrameResult] = []
    for reference in references:
        index, map_keypoints = _build_index(reference.image, sift)
        for _ in range(args.views):
            frame, h_true = synthesize_view(reference.image, rng, (args.frame_width, args.frame_height))
            result = evaluate_frame(reference, frame, h_true, sift, index, map_keypoints)
            results.append(result)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    valid = [r for r in results if math.isfinite(r.mre)]
    if valid:
        _save_debug(min(valid, key=lambda r: r.mre), args.output_dir / "debug_best.jpg")
        _save_debug(max(valid, key=lambda r: r.mre), args.output_dir / "debug_worst.jpg")
    print("\nSynthetic UAV Visual Geolocalization Benchmark")
    print("=" * 112)
    print(f"{'Map':<30} {'Frames':>6} {'MRE px':>10} {'Inlier %':>10} {'Success %':>10} "
          f"{'Extract ms':>12} {'FAISS ms':>10} {'RANSAC ms':>11}")
    print("-" * 112)
    for reference in references:
        group = [r for r in results if r.map_name == reference.name]
        mean = lambda values: float(np.mean(values)) if values else 0.0
        print(f"{reference.name[:30]:<30} {len(group):>6} {mean([r.mre for r in group if math.isfinite(r.mre)]):>10.2f} "
              f"{100 * mean([r.inlier_ratio for r in group]):>9.2f}% "
              f"{100 * mean([r.mre < 10 for r in group]):>9.2f}% "
              f"{mean([r.extraction_ms for r in group]):>12.2f} {mean([r.faiss_ms for r in group]):>10.2f} "
              f"{mean([r.ransac_ms for r in group]):>11.2f}")
    print("-" * 112)
    print(f"Artifacts: {args.output_dir / 'debug_best.jpg'} and {args.output_dir / 'debug_worst.jpg'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", help="Directory of .jpg/.png/.tif satellite maps.")
    parser.add_argument("--coordinate", action="append", type=parse_coordinate, default=[],
                        help="Esri map center as lat,lon,zoom (repeatable).")
    parser.add_argument("--views", type=int, default=20, help="Random frames per map (default: 20).")
    parser.add_argument("--output-dir", type=Path, default=Path("synthetic_benchmark_output"))
    parser.add_argument("--frame-width", type=int, default=640)
    parser.add_argument("--frame-height", type=int, default=480)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.views < 1 or args.frame_width < 64 or args.frame_height < 64:
        parser.error("views must be positive and frame dimensions must be at least 64 pixels")
    run(args)


if __name__ == "__main__":
    main()
