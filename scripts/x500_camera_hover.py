"""Pan a virtual nadir camera using only synthetic images. No vehicle interface."""

import csv
import math

import cv2
import numpy as np


WIDTH, HEIGHT, SIZE = 320, 240, 800
CENTER = np.array([(WIDTH - 1) / 2, (HEIGHT - 1) / 2])
DT = 0.1
DURATION = 10.0
LOSS_START, LOSS_END = 4.0, 6.0
SEEDS = (11, 29, 43)
CONDITIONS = ("clear", "marker_hidden", "low_texture", "camera_blackout")


def pavement(rng, pixels_per_m):
    fine = rng.normal(0, 16, (SIZE, SIZE)).astype(np.float32)
    coarse = cv2.resize(rng.normal(0, 24, (40, 40)).astype(np.float32), (SIZE, SIZE))
    image = np.clip(150 + fine + coarse, 40, 220).astype(np.uint8)
    spacing = max(14, round(0.42 * pixels_per_m))
    for index in range(spacing // 2, SIZE, spacing):
        cv2.line(image, (index, 0), (index, SIZE - 1), 76, 1)
        cv2.line(image, (0, index), (SIZE - 1, index), 76, 1)
    surface = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    marked = surface.copy()
    center = (SIZE // 2, SIZE // 2)
    cv2.drawMarker(marked, center, (35, 228, 42), cv2.MARKER_CROSS,
                   max(9, round(0.24 * pixels_per_m)), max(3, round(0.045 * pixels_per_m)))
    return surface, marked


def marker_mask(frame):
    return cv2.inRange(frame, (0, 175, 0), (90, 255, 100))


def marker_offset(mask):
    _, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    candidates = centroids[1:][stats[1:, cv2.CC_STAT_AREA] >= 12]
    return candidates[0] - CENTER if len(candidates) == 1 else None


def background_flow(previous, image, previous_mask):
    background = cv2.bitwise_not(cv2.dilate(previous_mask, np.ones((9, 9), np.uint8)))
    points = cv2.goodFeaturesToTrack(previous, 80, 0.015, 7, mask=background)
    if points is None or len(points) < 10:
        return None, 0
    moved, forward, _ = cv2.calcOpticalFlowPyrLK(previous, image, points, None)
    if moved is None:
        return None, 0
    returned, backward, _ = cv2.calcOpticalFlowPyrLK(image, previous, moved, None)
    if returned is None:
        return None, 0
    round_trip = np.linalg.norm((returned - points).reshape(-1, 2), axis=1)
    keep = forward.ravel().astype(bool) & backward.ravel().astype(bool) & (round_trip < 0.8)
    vectors = (moved - points).reshape(-1, 2)[keep]
    if len(vectors) < 10:
        return None, len(vectors)
    median = np.median(vectors, axis=0)
    inliers = vectors[np.linalg.norm(vectors - median, axis=1) <= 1.3]
    if len(inliers) < max(10, math.ceil(len(points) * 0.45)):
        return None, len(inliers)
    return np.median(inliers, axis=0), len(inliers)


class ImageTracker:
    def __init__(self):
        self.previous = self.mask = self.offset = None

    def step(self, frame):
        if frame is None:
            self.previous = self.mask = self.offset = None
            return None, "no_frame", 0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = marker_mask(frame)
        direct = marker_offset(mask)
        motion, count = (None, 0)
        if self.previous is not None:
            motion, count = background_flow(self.previous, gray, self.mask)
        self.previous, self.mask = gray, mask
        if direct is not None:
            self.offset = direct
            return self.offset, "marker", count
        if motion is not None and self.offset is not None:
            self.offset = self.offset + motion
            return self.offset, "flow", count
        self.offset = None
        return None, "unavailable", count


def annotated(frame, label, error_m, estimate):
    preview = np.full((HEIGHT, WIDTH, 3), 24, dtype=np.uint8) if frame is None else frame.copy()
    cv2.drawMarker(preview, tuple(np.rint(CENTER).astype(int)), (255, 225, 90),
                   cv2.MARKER_CROSS, 22, 1)
    if estimate is not None:
        cv2.circle(preview, tuple(np.rint(CENTER + estimate).astype(int)), 7, (30, 195, 255), 1)
    cv2.rectangle(preview, (0, 0), (WIDTH, 31), (32, 39, 48), -1)
    cv2.putText(preview, label, (8, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (245, 247, 248), 1, cv2.LINE_AA)
    cv2.putText(preview, f"True marker error {error_m:.2f} m", (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (224, 235, 245), 1, cv2.LINE_AA)
    return preview


def run_trial(condition, seed, height):
    # Only the scene and scoring code know the simulated camera position and height.
    pixels_per_m = WIDTH / (2 * height * math.tan(math.radians(66 / 2)))
    rng = np.random.default_rng(seed)
    surface, marked = pavement(rng, pixels_per_m)
    textureless = np.full_like(surface, 150)
    origin = np.array([SIZE // 2, SIZE // 2], dtype=float)
    angle = rng.uniform(0, 2 * math.pi)
    direction = np.array([math.cos(angle), math.sin(angle)])
    position = direction * (0.48 * pixels_per_m)
    velocity = np.zeros(2)
    tracker = ImageTracker()
    rows, previews = [], []
    for index in range(round(DURATION / DT)):
        now = index * DT
        in_loss_window = LOSS_START <= now < LOSS_END
        degraded = condition != "clear" and in_loss_window
        if degraded and condition == "camera_blackout":
            frame = None
        else:
            ground = marked
            if degraded:
                ground = textureless if condition == "low_texture" else surface
            frame = cv2.getRectSubPix(ground, (WIDTH, HEIGHT), tuple(origin + position))
        estimate, source, tracks = tracker.step(frame)
        # An image-space correction moves only this virtual viewport.
        correction = np.zeros(2) if estimate is None else np.clip(1.7 * estimate, -35, 35)
        velocity = 0.65 * velocity + 0.35 * correction
        push = (0.17 if in_loss_window else 0.025) * pixels_per_m * direction
        error = float(np.linalg.norm(position) / pixels_per_m)
        rows.append({"condition": condition, "seed": seed, "elapsed_s": round(now, 3),
                     "loss_window": in_loss_window, "source": source, "flow_inliers": tracks,
                     "true_x_m": position[0] / pixels_per_m, "true_y_m": position[1] / pixels_per_m,
                     "true_error_m": error, "true_error_px": error * pixels_per_m,
                     "estimated_error_px": None if estimate is None else float(np.linalg.norm(estimate)),
                     "estimate_error_m": None if estimate is None else
                     float(np.linalg.norm(estimate + position) / pixels_per_m)})
        if seed == SEEDS[0] and index in (0, 50, 80):
            previews.append(annotated(frame, f"{condition.replace('_', ' ')} | {now:.1f} s | {source}",
                                      error, estimate))
        position = position + DT * (velocity + push)

    hold = [row for row in rows if row["elapsed_s"] >= 3]
    lost = [row for row in hold if row["source"] in ("unavailable", "no_frame")]
    window = [row for row in hold if row["loss_window"]]
    recovered = next((row["elapsed_s"] - LOSS_END for row in hold
                      if row["elapsed_s"] >= LOSS_END and row["true_error_m"] <= 0.15
                      and row["source"] == "marker"), None)
    errors = [row["true_error_m"] for row in hold]
    # These checks score the virtual experiment, including intentional tracking failures.
    expected_loss = condition in ("low_texture", "camera_blackout")
    loss_behavior = all(row["source"] in ("unavailable", "no_frame") for row in window) if expected_loss else not lost
    recovered_in_time = recovered is not None and recovered <= 2
    passed = bool(loss_behavior and recovered_in_time and max(errors) < 1)
    summary = {"condition": condition, "seed": seed, "max_error_m": max(errors),
               "p95_error_m": float(np.percentile(errors, 95)), "final_error_m": errors[-1],
               "loss_window_max_error_m": max(row["true_error_m"] for row in window),
               "tracking_unavailable_s": round(len(lost) * DT, 3),
               "flow_only_s": round(sum(row["source"] == "flow" for row in hold) * DT, 3),
               "recovery_s": None if recovered is None else round(recovered, 3), "passed": passed}
    return rows, summary, previews


def run_camera_hold(folder, height):
    cv2.setNumThreads(1)
    folder.mkdir()
    summaries, montage = [], []
    with (folder / "trajectory.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for condition in CONDITIONS:
            for seed in SEEDS:
                rows, summary, previews = run_trial(condition, seed, height)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                summaries.append(summary)
                if previews:
                    montage.append(cv2.hconcat(previews))
            worst = max(row["max_error_m"] for row in summaries if row["condition"] == condition)
            print(f"camera_hold: {condition}, worst error over three trials {worst:.3f} m", flush=True)
    if not cv2.imwrite(str(folder / "preview.png"), cv2.vconcat(montage)):
        raise RuntimeError("Could not save the camera-hold preview")
    return {"case": "camera_hold", "passed": all(row["passed"] for row in summaries),
            "target_altitude_m": height, "gps_input": False, "flight_controller": False,
            "hold_window_s": [3, DURATION], "loss_window_s": [LOSS_START, LOSS_END],
            "trials": summaries, "preview": "preview.png"}
