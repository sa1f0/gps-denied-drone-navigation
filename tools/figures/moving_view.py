"""Two drawn photos with leaves blowing over the ground, and what the program makes of them."""
import cv2
import numpy as np

from localnav.flow_odometry import ground_points
from localnav.moving_things import on_mask, still_mask
from slam_bench import Debris, make_floor, view


def scenes():
    floor, rng = make_floor(1), np.random.default_rng(3)
    blown = Debris(.05, rng)
    clean = [view(floor, .1 * k, .04 * k, 1.2, 0.) for k in (0, 1)]
    a, b = (np.uint8(np.clip(blown.draw(np.ascontiguousarray(g, np.float32), .1) + rng.normal(0, 2, g.shape), 0, 255)) for g in clean)
    points = ground_points(a, 170)
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(31, 31), maxLevel=3)
    back, _, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, None, winSize=(31, 31), maxLevel=3)
    good = (ok.ravel() == 1) & (np.linalg.norm(back - points, axis=2).ravel() < 1)
    # The true movement of the floor tells ground and leaves apart, only for the colours of the arrows.
    p = ground_points(clean[0], 200)
    q, fine, _ = cv2.calcOpticalFlowPyrLK(clean[0], clean[1], p, None, winSize=(31, 31), maxLevel=3)
    H, _ = cv2.findHomography(p[fine.ravel() == 1], q[fine.ravel() == 1], cv2.RANSAC, 1.)
    should = cv2.perspectiveTransform(points, H)
    floor_moves = np.linalg.norm(should - moved, axis=2).ravel() < 2
    still = still_mask(cv2.warpPerspective(a, H, a.shape[::-1], borderMode=cv2.BORDER_REPLICATE), b)
    print("leaves: ground", int((good & floor_moves).sum()), "leaves", int((good & ~floor_moves).sum()), "left after mask", int((good & ~floor_moves & on_mask(still, moved)).sum()))
    return a, b, still, [(x, y, f) for x, y, f, g in zip(points[:, 0], moved[:, 0], floor_moves, good) if g]
