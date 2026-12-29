"""Review an X500 field session offline. The camera estimates never reach the aircraft."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from localnav.grid_validation import match_reference_image, read_image, transform
from localnav.retrieval import Encoder, digest
from tools.grid.track_grid_motion import ImageMotion


def records(path, stats, key):
    for line in path.open(encoding="utf-8"):
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            stats[key] += 1


def load_session(folder):
    start = json.loads((folder / "session.json").read_text())["host_start_monotonic_ns"]
    stats = Counter()
    messages, text, transitions, frames = Counter(), [], [], []
    params = {}
    for row in records(folder / "telemetry.jsonl", stats, "invalid_telemetry_rows"):
        name, fields = row["message"], row["fields"]
        t = (row["received_monotonic_ns"] - start) / 1e9
        messages[name] += 1
        if name == "HEARTBEAT":
            state = [fields["custom_mode"], bool(fields["base_mode"] & 128), fields["system_status"]]
            if not transitions or state != transitions[-1][1:]:
                transitions.append([round(t, 3), *state])
        elif name == "STATUSTEXT":
            text.append([round(t, 3), fields["text"]])
        elif name == "PARAM_VALUE":
            params[fields["param_id"]] = fields["param_value"]

    def fields_at(frame, name, max_age):
        item = frame["telemetry"].get(name, {})
        return item.get("fields", {}) if item.get("age_ms", np.inf) <= max_age else {}

    for row in records(folder / "frames.jsonl", stats, "invalid_frame_rows"):
        path = folder / row["image"]
        sensor_time = row.get("sensor_timestamp_ns")
        if not path.is_file() or not isinstance(sensor_time, int):
            stats["unusable_frame_rows"] += 1
            continue
        heartbeat = fields_at(row, "HEARTBEAT", 1500)
        attitude = fields_at(row, "ATTITUDE", 250)
        height = fields_at(row, "GLOBAL_POSITION_INT", 400).get("relative_alt")
        distance = fields_at(row, "DISTANCE_SENSOR:0", 350) or fields_at(row, "DISTANCE_SENSOR", 350)
        range_cm = distance.get("current_distance", 0)
        valid_range = (distance.get("orientation") == 25 and distance.get("signal_quality") != -1 and 0 < range_cm
                       and distance["min_distance"] <= range_cm < distance["max_distance"])
        frame = dict(sequence=row["sequence"], t=(sensor_time - start) / 1e9, path=path,
                     mode=heartbeat.get("custom_mode"), armed=bool(heartbeat.get("base_mode", 0) & 128),
                     active=heartbeat.get("system_status") == 4,
                     exposure_ms=row["metadata"]["ExposureTime"] / 1000,
                     focus=row["metadata"].get("LensPosition"),
                     fc_height_m=height / 1000 if height is not None else None,
                     range_m=range_cm / 100 if valid_range else None,
                     body_rate_deg_s=float(np.degrees(np.linalg.norm([attitude[k] for k in
                         ("rollspeed", "pitchspeed", "yawspeed")]))) if "rollspeed" in attitude else None)
        frames.append(frame)

    windows = []
    for i, (t, mode, armed, status) in enumerate(transitions):
        if mode == 2 and armed and status == 4:
            windows.append((t, transitions[i+1][0] if i+1 < len(transitions) else frames[-1]["t"]))
    all_frames = {f["sequence"]: f for f in frames}
    return all_frames, windows, dict(stats) | dict(message_counts=dict(messages),
        frames_with_metadata=len(frames), image_files=sum(1 for _ in (folder / "frames").glob("*.jpg")),
        armed_frames=sum(f["armed"] for f in frames), disarmed_or_unknown_frames=sum(not f["armed"] for f in frames),
        telemetry_transitions=transitions, status_text=text, parameters=params)


def sharpness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    y0, x0 = np.array(gray.shape) // 5
    crop = gray[y0:-y0, x0:-x0]
    return float(cv2.Laplacian(crop, cv2.CV_32F).var())


def run_flow(all_frames, windows, output, audited_pixels):
    rows, stats, examples, pixel_checks = [], [], [], []
    for run, (start, end) in enumerate(windows, 1):
        tracker = ImageMotion()
        last, local_zero, plot_zero, display = None, None, np.zeros(2), np.zeros(2)
        selected = [f for f in all_frames.values() if start <= f["t"] < end and f["armed"] and f["mode"] == 2]
        # Sample the nominal 20 Hz camera at 10 Hz, retaining manual audit frames.
        selected = [f for f in selected if f["sequence"] % 2 == 0 or f["sequence"] in audited_pixels]
        representative = None
        last_anchor = None
        partial = []
        for frame in selected:
            image = cv2.imread(str(frame["path"]))
            if image is None:
                continue
            image = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
            long_gap = last is not None and frame["t"] - last > .25
            if long_gap:
                tracker.previous = None
            measured = tracker.update(image)
            local = np.array(measured["relative_plane_uv"])
            if not measured["tracked"]:
                local_zero, plot_zero = local, display.copy()
                last_anchor = None
            display = plot_zero + local - local_zero
            row = {k: v for k, v in frame.items() if k not in ("path", "mode", "armed", "active")}
            row.update(run=run, tracked=measured["tracked"], segment=measured["segment"],
                       inliers=measured["inliers"], coverage=measured["coverage"],
                       sharpness=sharpness(image), display_x_px=float(display[0]), display_y_px=float(display[1]))
            rows.append(row)
            partial.append(row)
            last = frame["t"]
            if measured["tracked"]:
                homography = measured["incremental_homography"]
                if last_anchor:
                    start_frame, projected = last_anchor
                    last_anchor = (start_frame, transform([projected], homography)[0])
                if frame["sequence"] in audited_pixels:
                    observed = np.array(audited_pixels[frame["sequence"]], dtype=float)
                    if last_anchor:
                        start_frame, projected = last_anchor
                        pixel_checks.append(dict(from_frame=start_frame, to_frame=frame["sequence"],
                            predicted_px=projected.tolist(), observed_px=observed.tolist(),
                            error_px=float(np.linalg.norm(projected - observed))))
                    last_anchor = (frame["sequence"], observed)
                if measured["coverage"] >= .25 and (representative is None or row["inliers"] > representative[0]["inliers"]):
                    representative = (row, image.copy(), measured["points"])
            elif frame["sequence"] in audited_pixels:
                last_anchor = (frame["sequence"], np.array(audited_pixels[frame["sequence"]], dtype=float))
        if not partial:
            continue
        blocks = [[r for r in partial if r["segment"] == segment] for segment in
                  sorted({r["segment"] for r in partial})]
        stats.append(dict(run=run, interval_s=[start, end], attempts=len(partial)-1,
                          accepted=sum(r["tracked"] for r in partial),
                          longest_continuous_s=max(b[-1]["t"]-b[0]["t"] for b in blocks),
                          range_samples=sum(r["range_m"] is not None for r in partial)))
        if representative:
            examples.append(representative)
    write_csv(output / "flow_samples.csv", rows)
    return rows, stats, examples, pixel_checks


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plausible_footprint(match, query_shape, reference_shape):
    """Reject matches that fold or collapse an image into a small stripe or point."""
    h, w = query_shape[:2]
    rh, rw = reference_shape[:2]
    query_corners = np.float64([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])
    matrix = np.asarray(match["query_to_reference"])
    depth = query_corners @ matrix[2, :2] + matrix[2, 2]
    if not (np.all(depth > 0) or np.all(depth < 0)):
        return False
    footprint = np.float32(transform(query_corners, matrix))
    if not np.isfinite(footprint).all() or not cv2.isContourConvex(footprint):
        return False
    area = cv2.contourArea(footprint, oriented=True)
    if not .03 * rw * rh < area < 5 * rw * rh:
        return False
    ref_corners = np.float32([[0, 0], [rw-1, 0], [rw-1, rh-1], [0, rh-1]])
    overlap, _ = cv2.intersectConvexConvex(footprint, ref_corners)
    return overlap > .04 * rw * rh


def run_retrieval(frames, flow_rows, references, audit, output):
    models = ROOT / "weights/onnx"
    export = json.loads((models / "export.json").read_text())
    if any(digest(models / f"{name}.onnx") != export[f"{name}_sha256"] for name in ("sat", "drone")):
        raise ValueError("Campus run requires both encoders from the same model export")
    drone, sat = Encoder(models / "drone.onnx"), Encoder(models / "sat.onnx")
    sift = cv2.SIFT_create(nfeatures=2000)
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
    gallery, embeddings = {}, []
    for path in sorted(references.glob("*.jfif")):
        image, _, _ = read_image(path, max_edge=960)
        gallery[path.stem] = dict(id=path.stem, image=image, features=sift.detectAndCompute(
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None))
        embeddings.append(sat(image)[0])
    if len(gallery) != 9:
        raise ValueError("Expected all nine labeled reference images")
    ids = list(gallery)
    samples = set(audit)
    for run in {r["run"] for r in flow_rows}:
        run_frames = [r for r in flow_rows if r["run"] == run]
        epoch = -1
        for row in run_frames:
            if int(row["t"]) == epoch:
                continue
            samples.add(row["sequence"])
            epoch = int(row["t"])
    rows, example_matches = [], {}
    for seq in sorted(samples):
        frame = frames[seq]
        image, _, _ = read_image(frame["path"], max_edge=960)
        scores = np.asarray(embeddings) @ drone(image)[0]
        ranked = np.argsort(scores)[::-1]
        candidates = [ids[i] for i in ranked[:5]]
        features = sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
        matches = [match_reference_image(image, gallery[ref], sift, matcher, features=features) for ref in candidates]
        matches = sorted((m for m in matches if m), key=lambda m: m["inliers"] * m["coverage"], reverse=True)
        plausible = [m for m in matches if plausible_footprint(m, image.shape, gallery[m["reference_id"]]["image"].shape)]
        row = dict(sequence=seq, time_s=frame["t"], marker_label=audit.get(seq, ""), top1=candidates[0],
                   top3=" ".join(candidates[:3]), rank=(list(ids[i] for i in ranked).index(audit[seq]) + 1
                         if seq in audit else None), similarity=float(scores[ranked[0]]),
                   similarity_gap=float(scores[ranked[0]] - scores[ranked[1]]),
                   registration=plausible[0]["reference_id"] if len(plausible) == 1 else "",
                   registration_candidates=" ".join(m["reference_id"] for m in matches),
                   inliers=matches[0]["inliers"] if matches else None)
        rows.append(row)
        if len(matches) == 1:
            example_matches[seq] = matches[0] | {"footprint_passed": len(plausible) == 1}
    write_csv(output / "model_predictions.csv", rows)
    return rows, gallery, example_matches, export


def guided_rows(path, output):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    valid = [r for r in rows if all(v is not None for v in r.values())]
    if not valid:
        raise ValueError("GUIDED CSV has no full records")
    time = [float(r["seconds"]) for r in valid]
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 4.7), sharex=True, layout="constrained")
    axes[0].plot(time, [float(r["height_m"]) for r in valid], "o-", ms=3, label="FC relative altitude")
    axes[0].plot(time, [float(r["pressure_height_change_m"]) for r in valid], color="#be6b36", alpha=.7,
                 label="Pressure-relative height")
    axes[0].set(ylabel="Height (m)")
    axes[0].legend(loc="upper left")
    axes[1].step(time, [float(r["mode"]) for r in valid], where="post")
    axes[1].set(yticks=[4], yticklabels=["GUIDED"], ylim=(3.7,4.3), xlabel="Seconds since companion route started")
    if len(valid) < len(rows):
        for ax in axes:
            ax.axvline(float(rows[-1]["seconds"]), color="#a24233", ls="--")
        axes[1].text(float(rows[-1]["seconds"])-.1, 4.19, "Partial row", ha="right", color="#a24233")
    fig.suptitle("GUIDED incident recording ends during takeoff", weight="bold")
    fig.savefig(output / "guided_timeline.png", dpi=145)
    plt.close(fig)
    return dict(rows=len(rows), complete_rows=len(valid), last_complete=valid[-1], last_row=rows[-1],
                modes=sorted({r["mode"] for r in rows}), phases=sorted({r["phase"] for r in rows}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "guided-csv", "references", "audit", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(781)
    plt.style.use("seaborn-v0_8-whitegrid")
    audit = json.loads(args.audit.read_text())
    refs = {int(k): v for k, v in audit["marker_ids"].items()}
    pixels = {int(k): v for k, v in audit["marker_pixels_at_640x360"].items()}
    frames, windows, inventory = load_session(args.dataset)
    flow, stats, examples, pixel_checks = run_flow(frames, windows, args.output, pixels)
    print(f"Optical flow complete, {len(flow)} samples", flush=True)
    retrieval, gallery, matches, export = run_retrieval(frames, flow, args.references, refs, args.output)
    print(f"Model complete, {len(retrieval)} query frames", flush=True)
    from tools.field.x500_field_figures import build_figures
    build_figures(args.output, frames, flow, examples, retrieval, gallery, matches, pixel_checks, audit.get("smear_pair"))
    result = dict(inventory=inventory, guided=guided_rows(args.guided_csv, args.output), flow=stats,
                  pixel_checks=pixel_checks, retrieval_samples=len(retrieval),
                  accepted_registrations=sum(bool(r["registration"]) for r in retrieval),
                  raw_registration_candidates=sum(bool(r["registration_candidates"]) for r in retrieval),
                  audited_frames=[r for r in retrieval if r["marker_label"]], model_export=export)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
