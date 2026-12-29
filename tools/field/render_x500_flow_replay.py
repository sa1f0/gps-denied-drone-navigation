"""Make a side-by-side replay of actual flight frames and the offline optical-flow trace."""

import argparse
import csv
from itertools import groupby
import json
from pathlib import Path
import sys

import cv2
import numpy as np


def render(dataset, samples, output):
    sys.path.append(str(Path(__file__).resolve().parents[2] / "output/offline_dependencies"))
    import imageio_ffmpeg

    images = {}
    with (dataset / "frames.jsonl").open(encoding="utf-8") as metadata:
        for line in metadata:
            try:
                frame = json.loads(line)
            except json.JSONDecodeError:
                continue
            images[frame["sequence"]] = dataset / frame["image"]
    with samples.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    def label(canvas, text, at, color=(228, 235, 240), size=.62):
        cv2.putText(canvas, text, at, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    width, height = 1080, 600
    color_track, color_gap = (231, 211, 111), (102, 154, 255)
    writer = imageio_ffmpeg.write_frames(str(output), (width, height), fps=10, codec="libx264",
                                        pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=7,
                                        ffmpeg_log_level="error", output_params=["-movflags", "+faststart"])
    writer.send(None)
    try:
        for run, block in groupby(rows, key=lambda row: row["run"]):
            run_rows = list(block)
            points = np.array([[float(row["display_x_px"]), float(row["display_y_px"])] for row in run_rows])
            center = (points.max(axis=0) + points.min(axis=0)) / 2
            span = max(float(np.ptp(points, axis=0).max()), 1)
            screen = np.rint((points - center) * 345 / span + [856, 307]).astype(int)
            background = np.full((height, width, 3), (32, 27, 23), dtype=np.uint8)
            cv2.rectangle(background, (657, 112), (1056, 503), (51, 43, 34), -1)
            for offset in range(41, 380, 48):
                cv2.line(background, (657+offset, 113), (657+offset, 501), (70, 60, 47), 1)
                cv2.line(background, (658, 112+offset), (1055, 112+offset), (70, 60, 47), 1)
            label(background, f"X500   /   ALT HOLD PASS {run}", (24, 39), size=.82)
            label(background, "Downward Pi camera", (24, 98))
            label(background, "Relative image motion", (657, 98))
            label(background, "Hollow marker: loss of tracking", (659, 531), color_gap, .51)
            label(background, "Image-plane trace. Position across gaps is unknown.", (24, 570), size=.5)
            start, end = (float(run_rows[i]["t"]) for i in (0, -1))
            cv2.line(background, (24, 535), (624, 535), (116, 105, 91), 2)
            for row in run_rows[1:]:
                if row["tracked"] != "True":
                    x = round(24 + 600 * (float(row["t"])-start) / max(.1, end-start))
                    cv2.line(background, (x, 531), (x, 539), color_gap, 1)
            trail = background.copy()
            fixed = tuple(screen[0])
            for i, row in enumerate(run_rows):
                sequence = int(row["sequence"])
                timestamp = float(row["t"])
                tracked = row["tracked"] == "True"
                current = tuple(screen[i])
                if tracked:
                    cv2.line(trail, tuple(screen[i-1]), current, color_track, 2, cv2.LINE_AA)
                    fixed = current
                if i and not tracked and run_rows[i-1]["tracked"] == "True":
                    cv2.circle(trail, fixed, 5, color_gap, 1, cv2.LINE_AA)
                canvas = trail.copy()
                image = cv2.imread(str(images[sequence]))
                if image is None:
                    raise RuntimeError(f"Cannot read source frame {sequence}")
                canvas[112:449, 24:624] = cv2.resize(image, (600,337), interpolation=cv2.INTER_AREA)
                if tracked:
                    cv2.circle(canvas, fixed, 5, color_track, -1, cv2.LINE_AA)
                    state = f"TRACKING   /   {row['inliers']} inliers"
                else:
                    cv2.circle(canvas, fixed, 7, color_gap, 2, cv2.LINE_AA)
                    state = "FLOW GAP   /   last displayed point held" if i else "INITIALIZING"
                label(canvas, state, (25, 480), color_track if tracked else color_gap)
                label(canvas, f"{timestamp:.2f} s   |   frame {sequence}", (25, 506), size=.49)
                cursor = round(24 + 600 * (timestamp-start) / max(.1, end-start))
                cv2.circle(canvas, (cursor,535), 4, (247, 251, 252), -1, cv2.LINE_AA)
                writer.send(np.ascontiguousarray(canvas[:, :, ::-1]))
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "samples", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    render(args.dataset, args.samples, args.output)
