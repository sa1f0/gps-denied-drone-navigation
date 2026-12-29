"""Amman retrieval baseline + SIFT/RANSAC geometric verification.

This reports two distinct estimates:
1. neural retrieval baseline (cross-view embedding similarity);
2. geometric projection of the query center onto the retrieved overhead image.

The RANSAC estimate is marked untrusted when there are too few inliers or the
homography is degenerate. Ground/video references are useful for development,
but do not constitute an aerial benchmark.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms


def distance_m(lat1, lon1, lat2, lon2):
    radius = 6371000.0
    lat1, lat2 = math.radians(lat1), math.radians(lat2)
    dlat = lat2 - lat1
    dlon = math.radians(lon2 - lon1)
    value = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(value))


def load_model(checkpoint: Path, device: torch.device):
    spec = importlib.util.spec_from_file_location("model", Path(__file__).resolve().parents[1] / "training/pseudo_siamese.py")
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load pseudo-Siamese model.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.CrossViewGeoLocalizer(embedding_dim=512).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def transform():
    return transforms.Compose([
        transforms.Resize((256, 256)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def embedding(model, path: Path, satellite: bool, device, preprocess):
    with torch.no_grad():
        image = preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
        vector = model.sat_net(image) if satellite else model.drone_net(image)
        return F.normalize(vector, dim=1).cpu().numpy()[0]


def sift_projection(query: Path, gallery: Path):
    q = cv2.imread(str(query), cv2.IMREAD_GRAYSCALE)
    g = cv2.imread(str(gallery), cv2.IMREAD_GRAYSCALE)
    if q is None or g is None:
        return {"status": "image_load_failed"}
    sift = cv2.SIFT_create()
    qk, qd = sift.detectAndCompute(q, None)
    gk, gd = sift.detectAndCompute(g, None)
    if qd is None or gd is None:
        return {"status": "no_descriptors", "good_matches": 0, "inliers": 0}
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=80))
    pairs = matcher.knnMatch(qd, gd, k=2)
    good = [m for m, n in pairs if m.distance < 0.78 * n.distance]
    result = {"status": "insufficient_matches", "good_matches": len(good), "inliers": 0}
    if len(good) < 8:
        return result
    src = np.float32([qk[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([gk[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if homography is None or mask is None:
        return result
    inliers = int(mask.sum())
    center = np.float32([[[q.shape[1] / 2, q.shape[0] / 2]]])
    projected = cv2.perspectiveTransform(center, homography)[0, 0]
    corners = np.float32([[[0, 0], [q.shape[1] - 1, 0],
                            [q.shape[1] - 1, q.shape[0] - 1], [0, q.shape[0] - 1]]])
    projected_corners = cv2.perspectiveTransform(corners, homography)[0]
    result.update({
        "status": "trusted" if inliers >= 12 else "low_inlier_count",
        "inliers": inliers, "projected_x": float(projected[0]),
        "projected_y": float(projected[1]), "projected_corners": projected_corners,
        "matches": good, "keypoints_query": qk, "keypoints_gallery": gk, "mask": mask,
    })
    return result


def site_lookup(manifest):
    return {site["id"]: site for site in manifest["sites"]}


def plot_result(query, gallery, result, baseline, output):
    q = cv2.cvtColor(cv2.imread(str(query)), cv2.COLOR_BGR2RGB)
    g = cv2.cvtColor(cv2.imread(str(gallery)), cv2.COLOR_BGR2RGB)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(q)
    axes[0].plot(q.shape[1] / 2, q.shape[0] / 2, "+", color="cyan", markersize=16)
    axes[0].set_title(f"Query: {query.name}\nTrue site: {query.parent.parent.name}")
    axes[0].axis("off")
    axes[1].imshow(g)
    axes[1].plot(g.shape[1] / 2, g.shape[0] / 2, "P", color="red", markersize=12)
    if "projected_x" in result:
        corners = np.vstack([result["projected_corners"], result["projected_corners"][0]])
        axes[1].plot(corners[:, 0], corners[:, 1], color="yellow", linewidth=2)
        axes[1].plot(result["projected_x"], result["projected_y"], "o", color="cyan", markersize=10)
        axes[1].plot([g.shape[1] / 2, result["projected_x"]],
                     [g.shape[0] / 2, result["projected_y"]], "--", color="yellow")
    axes[1].set_title(f"Baseline: {baseline}\nSIFT/RANSAC: {result['status']}")
    axes[1].axis("off")
    fig.suptitle(f"Amman Geolocation: {result.get('inliers', 0)} RANSAC inliers / "
                 f"{result.get('good_matches', 0)} good matches")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def run(dataset: Path, checkpoint: Path, output: Path, limit: int, manifest_path: Path | None = None):
    selected_manifest = manifest_path or (dataset / "manifest_clean.json")
    if not selected_manifest.exists():
        selected_manifest = dataset / "manifest.json"
    manifest = json.loads(selected_manifest.read_text(encoding="utf-8"))
    sites = site_lookup(manifest)
    gallery = {r["site_id"]: dataset / r["path"] for r in manifest["records"]
               if r["modality"] == "satellite"}
    queries = [(dataset / r["path"], r["site_id"]) for r in manifest["records"]
               if r["modality"] in {"ground_reference", "video_frame_reference"}][:limit]
    if not gallery or not queries:
        raise ValueError("Manifest needs satellite records and query/reference records.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(checkpoint, device)
    preprocess = transform()
    gallery_vectors = {site_id: embedding(model, path, True, device, preprocess)
                       for site_id, path in gallery.items()}
    rows = []
    output.mkdir(parents=True, exist_ok=True)
    for index, (query, true_site) in enumerate(queries):
        q_vector = embedding(model, query, False, device, preprocess)
        scores = sorted(((float(q_vector @ vector), site_id) for site_id, vector in gallery_vectors.items()), reverse=True)
        baseline_score, baseline_site = scores[0]
        geometric = sift_projection(query, gallery[baseline_site])
        row = {
            "query": str(query.relative_to(dataset)), "true_site": true_site,
            "baseline_site": baseline_site, "baseline_score": baseline_score,
            "baseline_correct": baseline_site == true_site,
            "ransac_status": geometric["status"], "good_matches": geometric.get("good_matches", 0),
            "ransac_inliers": geometric.get("inliers", 0),
            "baseline_error_m": distance_m(
                sites[baseline_site]["lat"], sites[baseline_site]["lon"],
                sites[true_site]["lat"], sites[true_site]["lon"],
            ),
        }
        if "projected_x" in geometric:
            # Coordinates are an image-center displacement only; exact lat/lon
            # requires a calibrated orthophoto transform, not a square crop.
            row["projected_x_px"] = geometric["projected_x"]
            row["projected_y_px"] = geometric["projected_y"]
            row["delta_x_px"] = geometric["projected_x"] - 512
            row["delta_y_px"] = geometric["projected_y"] - 512
            # The export uses a 0.007-degree square around the site center.
            # This is a diagnostic coordinate estimate, not a calibrated pose.
            delta = 0.0035
            row["ransac_lat"] = sites[baseline_site]["lat"] + (
                0.5 - geometric["projected_y"] / 1024.0
            ) * 2 * delta
            row["ransac_lon"] = sites[baseline_site]["lon"] + (
                geometric["projected_x"] / 1024.0 - 0.5
            ) * 2 * delta
            row["ransac_error_m"] = distance_m(
                row["ransac_lat"], row["ransac_lon"],
                sites[true_site]["lat"], sites[true_site]["lon"],
            )
        rows.append(row)
        plot_result(query, gallery[baseline_site], geometric, f"{baseline_site} ({baseline_score:.3f})",
                    output / f"{index:04d}_{true_site}_{baseline_site}.png")
        error_text = f"baseline_error={row['baseline_error_m']:.0f}m"
        if "ransac_error_m" in row:
            error_text += f" ransac_error={row['ransac_error_m']:.0f}m"
        print(f"{query.name}: baseline={baseline_site} ({baseline_score:.3f}) {error_text} | "
              f"SIFT={geometric['status']} inliers={geometric.get('inliers', 0)}")
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader()
        writer.writerows(rows)
    print(f"device={device} manifest={selected_manifest.name} queries={len(rows)} "
          f"plots={output} results={output / 'results.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/amman"))
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/geo_model_best.pth"))
    parser.add_argument("--output", type=Path, default=Path("amman_sift_results"))
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--manifest", type=Path, help="Explicit manifest; otherwise use manifest_clean.json when present.")
    args = parser.parse_args()
    run(args.dataset, args.checkpoint, args.output, max(1, args.limit), args.manifest)
