"""Plots for the offline X500 field review."""

import cv2
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def finish(figure, title, path):
    figure.suptitle(title, weight="bold", fontsize=14)
    figure.savefig(path, dpi=155, facecolor="white")
    plt.close(figure)


def mode_and_flow(rows, path):
    flights = sorted({row["run"] for row in rows})
    figure, panels = plt.subplots(3, len(flights), sharex="col", figsize=(12, 7), squeeze=False, layout="constrained")
    for run, (height, quality, flow) in zip(flights, panels.T):
        selected = [row for row in rows if row["run"] == run]
        time = np.array([r["t"] for r in selected])
        tracked = np.array([r["tracked"] for r in selected], dtype=bool)
        height.set_title(f"Alt Hold pass {run}", loc="left", weight="bold")
        height.plot(time, [r["fc_height_m"] for r in selected], color="#246e9b", label="FC height relative to home")
        height.scatter(time, [r["range_m"] for r in selected], s=3, color="#cf7a31", alpha=.65,
                       label="Downward range when in bounds")
        height.set_ylabel("Reported m")
        height.legend(loc="upper right", fontsize=8)
        quality.plot(time, [r["sharpness"] for r in selected], color="#14756a", lw=1)
        quality.set_yscale("log")
        quality.set_ylabel("Image sharpness\n(relative score)")
        flow.scatter(time[tracked], np.asarray([r["inliers"] for r in selected])[tracked], color="#246e9b", s=4)
        flow.scatter(time[1:][~tracked[1:]], np.zeros(sum(~tracked[1:])), marker="|", s=37, color="#ce5a35", label="Rejected step")
        flow.set(xlabel="Seconds since recorder start", ylabel="Flow inliers")
        flow.legend(loc="upper left", fontsize=8)
    finish(figure, "What the camera and Pixhawk recorded during the Alt Hold passes", path)


def flow_path(rows, path):
    flights = sorted({row["run"] for row in rows})
    fig, axes = plt.subplots(1, len(flights), figsize=(11, 5.6), squeeze=False, layout="constrained")
    for run, ax in zip(flights, axes[0]):
        selected = [row for row in rows if row["run"] == run]
        segments = sorted({r["segment"] for r in selected})
        plotted = []
        colors = ("#186f95", "#47845e", "#735a9c", "#c17732")
        for segment in segments:
            batch = [r for r in selected if r["segment"] == segment]
            if len(batch) < 2:
                continue
            x = np.array([r["display_x_px"] for r in batch])
            y = -np.array([r["display_y_px"] for r in batch])
            plotted.append((x, y))
            ax.plot(x, y, color=colors[segment % len(colors)], lw=1, alpha=.82)
            if segment:
                ax.scatter(x[0], y[0], s=28, facecolors="white", edgecolors="#af4b31", zorder=3)
        if plotted:
            ax.scatter(plotted[0][0][0], plotted[0][1][0], marker="s", color="#144f6c", s=34, zorder=4)
            ax.scatter(plotted[-1][0][-1], plotted[-1][1][-1], marker="x", color="#243348", s=34, zorder=4)
        ax.set_title(f"Alt Hold pass {run}", loc="left", weight="bold")
        ax.set(xlabel="Display X (image pixels)", ylabel="Display Y (image pixels)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(handles=[Line2D([], [], marker="o", mfc="white", mec="#af4b31", ls="none", label="Tracking resumed after a gap"),
                          Line2D([], [], marker="s", color="#144f6c", ls="none", label="First tracked point"),
                          Line2D([], [], marker="x", color="#243348", ls="none", label="Last tracked point")], fontsize=8)
    finish(fig, "2D motion with gaps and no jump to the origin", path)


def gallery_image(ax, image, title):
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax.set_title(title, loc="left", fontsize=9)
    ax.set_axis_off()


def retrieval_examples(frames, predictions, gallery, verified, path):
    audited = [r for r in predictions if r["marker_label"]]
    correct = sorted((r for r in audited if r["rank"] == 1), key=lambda r: -r["similarity_gap"])
    by_label = {}
    for row in correct:
        by_label.setdefault(row["marker_label"], row)
    choices = list(by_label.values())[:3]
    options = sorted((r for r in audited if r["rank"] != 1), key=lambda r: (r["rank"], r["similarity_gap"]))
    if options:
        choices.append(options[0])
    figure, panels = plt.subplots(len(choices), 3, figsize=(10.5, 2.32 * len(choices)), squeeze=False, layout="constrained")
    for row, panel in zip(choices, panels):
        image = cv2.imread(str(frames[row["sequence"]]["path"]))
        gallery_image(panel[0], image, f"Pi frame {row['sequence']} at {row['time_s']:.1f} s")
        ref = row["marker_label"]
        gallery_image(panel[1], gallery[row["top1"]]["image"], f"Model's first choice {row['top1']} · {row['similarity']:.2f}")
        registered = verified.get(row["sequence"])
        reg_text = (f"SIFT accepted {registered['reference_id']}" if registered and registered["footprint_passed"]
                    else "No verified registration")
        gallery_image(panel[2], gallery[ref]["image"], f"Marker read by eye {ref}\n{reg_text}")
    finish(figure, "Actual field images, model choices and manual marker IDs", path)


def retrieval_summary(predictions, gallery, path):
    ids = list(gallery)
    audit = [r for r in predictions if r["marker_label"]]
    array = np.zeros((len(ids), len(ids)), dtype=int)
    for row in audit:
        array[ids.index(row["marker_label"]), ids.index(row["top1"])] += 1
    fig, (matrix, scores) = plt.subplots(1, 2, figsize=(10, 4.75), layout="constrained")
    matrix.imshow(array, cmap="Blues", vmin=0, vmax=max(1, array.max()))
    matrix.set(xticks=range(len(ids)), xticklabels=ids, yticks=range(len(ids)), yticklabels=ids,
               xlabel="Model's first choice", ylabel="Marker read by eye")
    matrix.grid(False)
    for i, j in zip(*np.where(array)):
        matrix.text(j, i, str(array[i,j]), ha="center", va="center", color="white" if array[i,j] > array.max()*.5 else "#142333")
    for label, color, test in [("Correct first choice", "#18755f", lambda r:r["rank"] == 1),
                               ("Wrong first choice", "#b94e32", lambda r:r["rank"] != 1)]:
        subset = [r for r in audit if test(r)]
        scores.scatter([r["similarity"] for r in subset], [r["similarity_gap"] for r in subset], s=28, alpha=.8,
                       label=label, color=color)
    scores.set(xlabel="Top cosine similarity", ylabel="Margin over second choice")
    scores.legend(fontsize=8)
    finish(fig, "Marker audit across the nine-reference model gallery", path)


def flow_examples(examples, pixel_checks, frames, output):
    if examples:
        fig, panel = plt.subplots(1, len(examples), figsize=(10, 3.3), squeeze=False, layout="constrained")
        for ax, (row, image, points) in zip(panel[0], examples):
            for xy in points:
                cv2.circle(image, tuple(np.rint(xy).astype(int)), 2, (49,225,85), -1, cv2.LINE_AA)
            gallery_image(ax, image, f"Pass {row['run']} · frame {row['sequence']} · {row['inliers']} consistent tracks")
        finish(fig, "Examples of motion supported by visible texture", output / "flow_examples.jpg")
    if pixel_checks:
        fig, panels = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
        successful = sorted(pixel_checks, key=lambda item: item["error_px"])
        for ax, r in zip(panels, (successful[0], successful[-1])):
            image = cv2.resize(cv2.imread(str(frames[r["to_frame"]]["path"])), (640,360))
            x,y = np.rint(r["observed_px"]).astype(int)
            mark = tuple(np.rint(r["predicted_px"]).astype(int))
            cv2.circle(image, (x,y), 8, (85,231,83), 2, cv2.LINE_AA)
            cv2.drawMarker(image, mark, (44,118,255), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)
            crop = image[max(0,y-52):y+53,max(0,x-91):x+92]
            gallery_image(ax, crop, f"Frame {r['from_frame']} to {r['to_frame']} · {r['error_px']:.1f} px")
        finish(fig, "Marker 84 image transfer · green measured, orange predicted", output / "marker_transfer.jpg")


def smear(frames, pair, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    for slot, seq in zip(ax, pair):
        frame = frames[seq]
        image = cv2.imread(str(frame["path"]))
        gallery_image(slot, image, f"Frame {seq} · {frame['exposure_ms']:.2f} ms exposure · LensPosition {frame['focus']:.1f}")
    waited = abs(frames[pair[-1]]["t"] - frames[pair[0]]["t"])
    finish(fig, f"Two views of the same marker, {waited:.1f} seconds apart", path)


def registration_candidate(output, frames, gallery, matches):
    seq, result = max(matches.items(), key=lambda item: item[1]["inliers"])
    query = cv2.imread(str(frames[seq]["path"]))
    shrink = min(1, 960 / max(query.shape[:2]))
    query = cv2.resize(query, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    ref = gallery[result["reference_id"]]["image"]
    matrix = np.asarray(result["query_to_reference"], dtype=float)
    size = ref.shape[1::-1]
    warped = cv2.warpPerspective(query, matrix, size)
    mask = cv2.warpPerspective(np.full(query.shape[:2], 255, dtype=np.uint8), matrix, size)
    blended = np.where(mask[..., None] != 0, cv2.addWeighted(warped, .62, ref, .38, 0), ref)
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained")
    gallery_image(ax[0], query, f"Pi frame {seq}")
    gallery_image(ax[1], ref, f"Retrieved reference {result['reference_id']}")
    outcome = "Footprint check passed" if result["footprint_passed"] else "Footprint check rejected warp"
    gallery_image(ax[2], blended, f"{result['inliers']} RANSAC inliers · {outcome}")
    finish(fig, "Repeated grate texture can produce a misleading geometric match", output / "registration_candidate.jpg")


def build_figures(output, frames, flow, examples, retrieval, gallery, matches, pixel_checks, smear_pair):
    mode_and_flow(flow, output / "althold_timeline.png")
    flow_path(flow, output / "flow_path.png")
    flow_examples(examples, pixel_checks, frames, output)
    retrieval_summary(retrieval, gallery, output / "model_audit.png")
    retrieval_examples(frames, retrieval, gallery, matches, output / "model_examples.jpg")
    if matches:
        registration_candidate(output, frames, gallery, matches)
    if smear_pair:
        smear(frames, smear_pair, output / "smear_comparison.jpg")
