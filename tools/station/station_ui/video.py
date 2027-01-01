"""Turns the pictures of a copied recording into one video file that any player opens. No Qt needed."""
import json
from pathlib import Path

import cv2
import numpy as np


def make_video(folder):
    """Writes video.mp4 beside the pictures, at the speed they were taken. Returns its path, or None without pictures."""
    folder = Path(folder)
    try:
        lines = (folder / "frames.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    rows = []
    for line in lines:
        try:
            r = json.loads(line)
            rows.append((r["host_received_monotonic_ns"] / 1e9, folder / r["image"]))
        except (ValueError, KeyError, TypeError):
            continue                  # A line cut off by a power loss.
    rows = [(t, path) for t, path in rows if path.is_file()]
    if len(rows) < 2:
        return None
    rate = (len(rows) - 1) / max(rows[-1][0] - rows[0][0], 1e-3)
    target, part, video, size = folder / "video.mp4", folder / "video.part.mp4", None, None
    try:
        for _, path in rows:
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            if video is None:
                size = image.shape[1::-1]
                video = cv2.VideoWriter(str(part), cv2.VideoWriter_fourcc(*"mp4v"), float(np.clip(rate, 1, 60)), size)
                if not video.isOpened():
                    raise RuntimeError("this computer can't write video files")
            video.write(image if image.shape[1::-1] == size else cv2.resize(image, size))
    finally:
        if video is not None:
            video.release()
    if video is None:
        return None
    part.replace(target)
    return target
