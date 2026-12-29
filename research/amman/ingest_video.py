"""Extract deduplicated frames from an authorized promotional video.

Use only videos you are allowed to download/use (for example, an official
university video with written permission or a compatible Creative Commons
license). Frames are ground/oblique references, not substitutes for UAV
queries or overhead imagery.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ingest(video: Path, dataset: Path, site_id: str, source_url: str,
           license_name: str, every_seconds: float, max_frames: int) -> int:
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {
        "dataset": "amman-campus-cross-view", "version": 1, "sites": [], "records": []
    }
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(fps * every_seconds))
    output_dir = dataset / site_id / "video_reference"
    output_dir.mkdir(parents=True, exist_ok=True)
    count = frame_number = 0
    while count < max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_number % step == 0:
            output = output_dir / f"frame_{frame_number:07d}.jpg"
            if not output.exists():
                if not cv2.imwrite(str(output), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise RuntimeError(f"Unable to write frame: {output}")
            manifest["records"].append({
                "id": f"{site_id}_video_{frame_number:07d}", "site_id": site_id,
                "modality": "video_frame_reference",
                "path": str(output.relative_to(dataset)), "source_url": source_url,
                "license": license_name, "sha256": digest(output),
            })
            count += 1
        frame_number += 1
    capture.release()
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Extracted {count} frames into {output_dir}")
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=Path("data/amman"))
    parser.add_argument("--site-id", required=True, choices=["htu", "khbp", "ju", "gju", "psut"])
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--license", required=True, dest="license_name")
    parser.add_argument("--every-seconds", type=float, default=2.0)
    parser.add_argument("--max-frames", type=int, default=100)
    args = parser.parse_args()
    raise SystemExit(0 if ingest(
        args.video, args.dataset, args.site_id, args.source_url,
        args.license_name, max(0.1, args.every_seconds), max(1, args.max_frames)
    ) else 1)
