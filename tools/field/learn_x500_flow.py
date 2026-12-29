"""Lesson 2. Measure a known image shift, then try the same method on a flight pair."""

import argparse
from pathlib import Path

import cv2
import numpy as np


def read_frame(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read image {path}")
    return cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)


def estimate_shift(first, second):
    gray_a = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(second, cv2.COLOR_BGR2GRAY)
    points_a = cv2.goodFeaturesToTrack(gray_a, 450, .01, 7)
    result = dict(corners=0, consistent=0, inliers=0, ratio=0.0, coverage=0.0, accepted=False)
    if points_a is None:
        return result
    result["corners"] = len(points_a)

    settings = dict(winSize=(25, 25), maxLevel=4)
    points_b, forward_ok, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, points_a, None, **settings)
    if points_b is None:
        return result
    back, backward_ok, _ = cv2.calcOpticalFlowPyrLK(gray_b, gray_a, points_b, None, **settings)
    if back is None:
        return result

    round_trip_px = np.linalg.norm(back - points_a, axis=2).ravel()
    keep = (forward_ok.ravel() == 1) & (backward_ok.ravel() == 1) & (round_trip_px < 1.0)
    source, destination = points_a[keep], points_b[keep]
    result["consistent"] = len(source)
    if len(source) < 25:
        return result

    matrix, mask = cv2.findHomography(source, destination, cv2.RANSAC, 2.0, maxIters=1500, confidence=.995)
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return result

    inliers = mask.ravel().astype(bool)
    height, width = gray_a.shape
    area_px2 = cv2.contourArea(cv2.convexHull(source[inliers])) if inliers.sum() >= 3 else 0.0
    result.update(inliers=int(inliers.sum()), ratio=float(inliers.mean()), coverage=area_px2 / (height * width),
                  source=source[inliers], destination=destination[inliers])
    if result["inliers"] < 25 or result["ratio"] < .65 or result["coverage"] < .10 or np.linalg.cond(matrix) >= 1e7:
        return result

    center = np.float32([[[(width - 1) / 2, (height - 1) / 2]]])
    moved_center = cv2.perspectiveTransform(center, matrix)
    result.update(accepted=True, scene_shift_px=(moved_center - center).reshape(2))
    return result


def draw_pair(first, second, result, output):
    left, right = first.copy(), second.copy()
    if "source" in result:
        for old, new in zip(result["source"][:60], result["destination"][:60]):
            old_xy = tuple(np.rint(old[0]).astype(int))
            new_xy = tuple(np.rint(new[0]).astype(int))
            cv2.circle(left, old_xy, 3, (65, 225, 95), -1)
            cv2.arrowedLine(right, old_xy, new_xy, (150, 45, 10), 1, cv2.LINE_AA, tipLength=.25)
            cv2.circle(right, new_xy, 3, (65, 225, 95), -1)
    if result["accepted"]:
        dx, dy = result["scene_shift_px"]
        caption = f"Frame B / scene shift ({dx:+.2f}, {dy:+.2f}) px"
    else:
        caption = f"Frame B / pair rejected ({result['ratio']:.1%} agreement)"
    pair = np.hstack((left, right))
    header = np.full((38, pair.shape[1], 3), (44, 37, 31), dtype=np.uint8)
    cv2.putText(header, "Frame A / starting points", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .60, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(header, caption, (left.shape[1] + 10, 25), cv2.FONT_HERSHEY_SIMPLEX, .60, (245, 245, 245), 1, cv2.LINE_AA)
    output.parent.mkdir(exist_ok=True, parents=True)
    if not cv2.imwrite(str(output), np.vstack((header, pair))):
        raise OSError(f"Could not save {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--second", type=Path)
    source.add_argument("--shift", type=float, nargs=2, metavar=("DX", "DY"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    cv2.setRNGSeed(781)

    first = read_frame(args.first)
    if args.shift is None:
        second = read_frame(args.second)
    else:
        dx, dy = args.shift
        translation = np.float32([[1, 0, dx], [0, 1, dy]])
        second = cv2.warpAffine(first, translation, (first.shape[1], first.shape[0]))
        print(f"Known scene shift ({dx:+.1f}, {dy:+.1f}) pixels.")

    result = estimate_shift(first, second)
    print(f"Corners {result['corners']}, forward-backward checks passed {result['consistent']}, "
          f"RANSAC inliers {result['inliers']}, ratio {result['ratio']:.1%}, coverage {result['coverage']:.1%}.")
    if result["accepted"]:
        dx, dy = result["scene_shift_px"]
        print(f"Estimated scene shift at the center ({dx:+.2f}, {dy:+.2f}) pixels.")
    else:
        print("The pair was rejected by the tracking checks.")
    draw_pair(first, second, result, args.output)
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
