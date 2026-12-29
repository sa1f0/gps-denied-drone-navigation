"""Planar image odometry between absolute map registrations."""
import cv2
import numpy as np


class PlanarTracker:
    def __init__(self):
        self.previous = None
        self.points = None
        self.cumulative = np.eye(3)
        self.generation = 0

    def update(self, image):
        return self.update_gray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))

    def update_gray(self, gray):
        """Track a grayscale image or the luminance plane from a camera stream."""
        valid = False
        if self.previous is not None and self.points is not None and len(self.points) >= 20:
            points, status, _ = cv2.calcOpticalFlowPyrLK(self.previous, gray, self.points, None,
                winSize=(21,21), maxLevel=3)
            back, back_status, _ = cv2.calcOpticalFlowPyrLK(gray, self.previous, points, None,
                winSize=(21,21), maxLevel=3)
            accepted = (status.ravel() != 0) & (back_status.ravel() != 0) & (
                np.linalg.norm(back-self.points, axis=2).ravel() < 1.)
            if accepted.sum() >= 20:
                H, mask = cv2.findHomography(self.points[accepted], points[accepted], cv2.RANSAC, 2.)
                if H is not None and mask is not None and mask.sum() >= 20 and mask.mean() > .65:
                    area = cv2.contourArea(cv2.convexHull(self.points[accepted][mask.ravel().astype(bool)]))
                    if area/(gray.shape[0]*gray.shape[1]) > .12 and np.isfinite(H).all() and abs(np.linalg.det(H)) > .1:
                        self.cumulative = H @ self.cumulative
                        valid = True
        if not valid:
            self.cumulative = np.eye(3)
            self.generation += 1
        self.previous = gray
        self.points = cv2.goodFeaturesToTrack(gray, 250, .01, 8)
        return valid
