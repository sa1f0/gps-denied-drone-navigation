"""Draw the figures and print the numbers in docs/guides/sift_and_ransac.md.

Uses three photos stored in docs/images/sift_ransac/: a frame from the drone, a phone photo of
the same place, and a phone photo of a different place with the same paving.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from localnav.feature_matching import flann
from localnav.field_registration import mutual_ratio_matches, project

PHOTOS = ROOT / "docs/images/sift_ransac"
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
STEPS = [  # name, points kept, contrast limit, contrast boost, RootSIFT, both directions
    ("Plain SIFT", 2000, .04, False, False, False),
    ("Accept fainter points", 4000, .015, False, False, False),
    ("Boost local contrast", 4000, .015, True, False, False),
    ("RootSIFT", 4000, .015, True, True, False),
    ("Match both ways", 4000, .015, True, True, True)]


def features(image, count, contrast, boost, root):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if boost:
        gray = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(gray)
    points, words = cv2.SIFT_create(nfeatures=count, contrastThreshold=contrast).detectAndCompute(gray, None)
    if root:
        words = np.sqrt(words / (words.sum(axis=1, keepdims=True) + 1e-12))
    return points, words


def match(a, b, both, ratio=.8):
    cv2.setRNGSeed(1)
    if both:
        found = mutual_ratio_matches(flann(), a[1], b[1], ratio)
    else:
        found = [p[0] for p in flann().knnMatch(a[1], b[1], k=2)
                 if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    return found, np.float32([a[0][m.queryIdx].pt for m in found]), np.float32([b[0][m.trainIdx].pt for m in found])


def ransac(source, target):
    if len(source) < 4:
        return None, np.zeros(len(source), bool)
    cv2.setRNGSeed(1)
    H, mask = cv2.findHomography(source, target, cv2.RANSAC, 3., maxIters=5000, confidence=.999)
    return H, np.zeros(len(source), bool) if mask is None else mask.ravel().astype(bool)


def show(ax, image, title):
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax.set_title(title, loc="left", color=INK, fontsize=13)
    ax.axis("off")


def save(figure, folder, name):
    figure.savefig(folder / name, dpi=110, facecolor="white", bbox_inches="tight", pad_inches=.15,
                   **(dict(pil_kwargs=dict(quality=88)) if name.endswith("jpg") else {}))
    plt.close(figure)


def draw_points(folder, drone, plain, tuned):
    figure, axes = plt.subplots(1, 2, figsize=(14, 4.4), layout="constrained")
    for ax, (points, _), name in zip(axes, (plain, tuned), ("Plain SIFT", "After tuning")):
        show(ax, drone, f"{name}: {len(points):,} points")
        for p in sorted(points, key=lambda p: -p.response)[:350]:
            r, t = max(p.size * 1.5, 5), np.radians(p.angle)
            ax.add_patch(plt.Circle(p.pt, r, fill=False, color=BLUE, lw=1.3))
            ax.plot([p.pt[0], p.pt[0] + r * np.cos(t)], [p.pt[1], p.pt[1] + r * np.sin(t)], color=BLUE, lw=1.3)
        ax.set(xlim=(0, drone.shape[1]), ylim=(drone.shape[0], 0))
    save(figure, folder, "keypoints.jpg")


def patch(image, point, size=160):
    # The square SIFT describes, turned so the point's main direction faces right.
    width = 12 * point.size / 2
    turn = cv2.getRotationMatrix2D(point.pt, point.angle, size / width)
    turn[:, 2] += size / 2 - np.array(point.pt)
    return cv2.warpAffine(image, turn, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def draw_descriptor(folder, images, sets, found, keep):
    good = [m for m, k in zip(found, keep) if k]
    chosen = min((m for m in good if sets[0][0][m.queryIdx].size > 9), key=lambda m: m.distance, default=good[0])
    figure, axes = plt.subplots(2, 2, figsize=(12, 5), width_ratios=(1, 4), layout="constrained")
    for row, image, (points, words), index, name in zip(axes, images, sets, (chosen.queryIdx, chosen.trainIdx),
                                                        ("Drone frame", "Phone photo")):
        show(row[0], patch(image, points[index]), name)
        for i in range(1, 4):
            row[0].axhline(i * 40, color="white", lw=.8)
            row[0].axvline(i * 40, color="white", lw=.8)
        row[1].bar(range(128), words[index], color=BLUE, width=.8)
        row[1].set(xlim=(-1, 128), ylim=(0, .3), yticks=(0, .1, .2, .3), xticks=range(0, 129, 16))
        row[1].spines[["top", "right"]].set_visible(False)
        row[1].tick_params(colors=MUTED)
    axes[0, 1].set_title("Its 128 RootSIFT numbers", loc="left", color=INK, fontsize=13)
    axes[1, 1].set_xlabel("Position in the list: 16 squares × 8 directions", color=MUTED)
    save(figure, folder, "descriptor.png")


def draw_matches(folder, drone, photo, source, target, keep):
    figure, axes = plt.subplots(1, 2, figsize=(14, 7), width_ratios=(1.6, 1), layout="constrained")
    show(axes[0], drone, "Drone frame")
    show(axes[1], photo, "Phone photo of the same place")
    for wanted, colour in ((False, ORANGE), (True, BLUE)):
        for a, b in zip(source[keep == wanted], target[keep == wanted]):
            figure.add_artist(ConnectionPatch(a, b, "data", "data", axesA=axes[0], axesB=axes[1], color=colour, lw=.9, alpha=.75))
        for ax, points in zip(axes, (source, target)):
            ax.plot(*points[keep == wanted].T, "o", color=colour, ms=4)
    handles = [plt.Line2D([], [], color=BLUE, marker="o", label=f"{keep.sum()} agree on one alignment (inliers)"),
               plt.Line2D([], [], color=ORANGE, marker="o", label=f"{(~keep).sum()} do not (outliers)")]
    figure.legend(handles=handles, loc="outside lower left", ncols=2, frameon=False, fontsize=13)
    save(figure, folder, "ransac_matches.jpg")


def draw_alignment(folder, drone, photo, fits):
    figure, axes = plt.subplots(1, 2, figsize=(11, 7.4), layout="constrained")
    h, w = drone.shape[:2]
    for ax, (name, H) in zip(axes, fits):
        warped = cv2.warpPerspective(drone, H, photo.shape[1::-1])
        inside = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, photo.shape[1::-1]) > 0
        mixed = photo.copy()
        mixed[inside] = cv2.addWeighted(photo, .35, warped, .65, 0)[inside]
        show(ax, mixed, name)
        edge = project([[0, 0], [w, 0], [w, h], [0, h], [0, 0]], H)
        ax.plot(*edge.T, color=BLUE, lw=2)
        ax.set(xlim=(0, photo.shape[1]), ylim=(photo.shape[0], 0))
    save(figure, folder, "alignment.jpg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/sift_ransac_guide")
    folder = parser.parse_args().output
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    drone, photo, wrong = (cv2.imread(str(PHOTOS / f"{n}.jpg")) for n in ("drone_frame", "same_place", "different_place"))
    table = []
    for name, count, contrast, boost, root, both in STEPS:
        sets = [features(image, count, contrast, boost, root) for image in (drone, photo, wrong)]
        row = dict(step=name, drone_points=len(sets[0][0]))
        for label, other in (("same", sets[1]), ("different", sets[2])):
            found, source, target = match(sets[0], other, both)
            H, keep = ransac(source, target)
            row[label] = dict(matches=len(found), inliers=int(keep.sum()))
            if label == "same":
                right = found, source, target, H, keep
        table.append(row)
        if name == "Plain SIFT":
            plain = sets[0]
        if name == "RootSIFT":
            draw_points(folder, drone, plain, sets[0])
            found, source, target, H, keep = right
            draw_descriptor(folder, (drone, photo), sets[:2], found, keep)
            draw_matches(folder, drone, photo, source, target, keep)
            everything, _ = cv2.findHomography(source, target, 0)
            draw_alignment(folder, drone, photo, (("Fitted to every match", everything), ("Fitted with RANSAC", H)))
            median = {n: float(np.median(np.linalg.norm(project(source[keep], M) - target[keep], axis=1)))
                      for n, M in (("every_match", everything), ("ransac", H))}
    print(json.dumps(dict(steps=table, median_inlier_error_px=median), indent=1))


if __name__ == "__main__":
    main()
