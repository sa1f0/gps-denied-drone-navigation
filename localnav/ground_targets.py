"""Printed ground targets: their layout, the A4 sheets, and camera positions from them.

Path coordinates are metres forward along the tape, right of it, and down. These
positions score an estimate. They must never be given to one.
"""
import json
from pathlib import Path

import cv2
import numpy as np

SHEET_M = (.210, .297)
DPI = 300
FAMILY = cv2.aruco.DICT_APRILTAG_36h11


def path_layout(length_m, spacing_m=.5, side_m=.25, tag_m=.15):
    count = round(length_m / spacing_m)
    if count < 1 or abs(count * spacing_m - length_m) > 1e-6:
        raise ValueError("The path length must be a multiple of the spacing.")
    return {"tag_m": tag_m, "targets": {i: (round(i * spacing_m, 4), side_m if i % 2 else -side_m)
                                         for i in range(count + 1)}}


def save_layout(layout, path):
    targets = [dict(id=i, forward_m=x, right_m=y) for i, (x, y) in layout["targets"].items()]
    Path(path).write_text(json.dumps(dict(family="tag36h11", tag_m=layout["tag_m"], targets=targets), indent=2),
                          encoding="utf-8")


def load_layout(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if data.get("family") != "tag36h11" or not data.get("tag_m", 0) > 0:
        raise ValueError("The layout needs the tag36h11 family and a positive tag size.")
    targets = {int(t["id"]): (float(t["forward_m"]), float(t["right_m"])) for t in data["targets"]}
    if len(targets) != len(data["targets"]) or not np.isfinite(list(targets.values())).all():
        raise ValueError("Each target needs its own ID and a measured position.")
    return {"tag_m": float(data["tag_m"]), "targets": targets}


def draw_sheet(identity, tag_m=.15, note=""):
    """One A4 page with a tag at its exact centre and crosshair lines to align with a tape."""
    def px(metres):
        return round(metres / .0254 * DPI)
    width, height = px(SHEET_M[0]), px(SHEET_M[1])
    page = np.full((height, width), 255, np.uint8)
    size = px(tag_m)
    tag = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(FAMILY), identity, size)
    top, left = (height - size) // 2, (width - size) // 2
    page[top:top + size, left:left + size] = tag
    clear = size // 2 + size // 8          # Keep the tag's white border empty.
    cx, cy = width // 2, height // 2
    for sign in (-1, 1):
        cv2.line(page, (cx, cy + sign * clear), (cx, cy + sign * cy), 0, 3)
        cv2.line(page, (cx + sign * clear, cy), (cx + sign * cx, cy), 0, 3)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(page, f"{identity}", (px(.012), px(.028)), font, 5, 0, 12, cv2.LINE_AA)
    cv2.putText(page, "FORWARD ^", (px(.125), px(.022)), font, 2, 0, 5, cv2.LINE_AA)
    if note:
        cv2.putText(page, note, (px(.012), height - px(.026)), font, 1.4, 0, 3, cv2.LINE_AA)
    y = height - px(.013)
    cv2.line(page, (px(.012), y), (px(.012) + px(.05), y), 0, 6)
    cv2.putText(page, "50 mm", (px(.065), y + 12), font, 1.2, 0, 3, cv2.LINE_AA)
    return page


def save_pdf(layout, path):
    from PIL import Image
    pages = []
    for identity, (x, y) in layout["targets"].items():
        side = "right" if y > 0 else "left"
        pages.append(Image.fromarray(draw_sheet(identity, layout["tag_m"],
                                                f"{x:.2f} m along, {abs(y):.2f} m {side}")))
    pages[0].save(path, "PDF", resolution=DPI, save_all=True, append_images=pages[1:])


def _tag_corners(centre, size):
    x, y, half = *centre, size / 2
    return [(x + half, y - half, 0.), (x + half, y + half, 0.), (x - half, y + half, 0.), (x - half, y - half, 0.)]


def camera_pose(gray, layout, intrinsics, rotation, max_error_m=.02):
    """Camera position, heading and height over the path from an undistorted image, or None.

    `rotation` is camera to NED. Only its tilt matters. Tilt cannot be measured well from
    small sheets on flat ground, where 3 mm of tape error could move the answer by 10 cm.
    A 1 degree tilt error moves this answer by about 2.6 cm at 1.5 m.
    """
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(FAMILY), parameters)
    corners, identities, _ = detector.detectMarkers(gray)
    ground, image, used = [], [], []
    for corner, identity in zip(corners, identities.ravel() if identities is not None else ()):
        if int(identity) in layout["targets"]:
            ground += _tag_corners(layout["targets"][int(identity)], layout["tag_m"])
            image += list(corner.reshape(4, 2))
            used.append(int(identity))
    if not used or len(set(used)) != len(used):
        return None
    ground = np.array(ground)[:, :2]
    rays = np.column_stack((np.array(image, float), np.ones(len(image)))) @ np.linalg.inv(intrinsics).T
    rays = rays @ np.asarray(rotation).T
    if (rays[:, 2] < .25).any():
        return None
    rays = rays[:, :2] / rays[:, 2:]
    # ground = position + height * turn(heading) * ray, which is linear in four unknowns.
    count = len(rays)
    design = np.zeros((2 * count, 4))
    design[:count, 0], design[:count, 1], design[:count, 2] = rays[:, 0], -rays[:, 1], 1.
    design[count:, 0], design[count:, 1], design[count:, 3] = rays[:, 1], rays[:, 0], 1.
    target = np.concatenate((ground[:, 0], ground[:, 1]))
    solution = np.linalg.lstsq(design, target, rcond=None)[0]
    error = float(np.sqrt(np.mean((design @ solution - target) ** 2) * 2))
    height = float(np.hypot(solution[0], solution[1]))
    if error > max_error_m or height < .1:
        return None
    c, s = solution[0] / height, solution[1] / height
    turn = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    return dict(position=solution[2:], height=height, rotation=turn @ rotation, error_m=error,
                targets=len(used), ids=used)


def target_mask(size, pose, layout, intrinsics, margin_m=.03):
    """White where the estimator may look, black over every sheet."""
    mask = np.full((size[1], size[0]), 255, np.uint8)
    camera = np.array([*pose["position"], -pose["height"]])
    half_x, half_y = SHEET_M[1] / 2 + margin_m, SHEET_M[0] / 2 + margin_m
    for x, y in layout["targets"].values():
        corners = np.array([[x + a * half_x, y + b * half_y, 0.] for a, b in ((1, -1), (1, 1), (-1, 1), (-1, -1))])
        rays = (corners - camera) @ pose["rotation"]
        if (rays[:, 2] < .1).any():
            continue
        pixels = rays @ np.asarray(intrinsics).T
        cv2.fillConvexPoly(mask, np.rint(np.clip(pixels[:, :2] / pixels[:, 2:], -1e4, 1e4)).astype(np.int32), 0)
    return mask
