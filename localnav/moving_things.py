"""Ignore leaves, grit and shadows that move over the ground.

The propellers blow loose things about. They are often darker or brighter than the ground, so they take most of
the tracked points. Two steps deal with that:

    even_out    makes every edge about equally strong, so ordinary ground gets its share of the points
    still_mask  lays two pictures over each other and marks where they still differ, because that part moved
"""
import cv2
import numpy as np


def even_out(gray, strength=3.):
    """Remove slow brightness changes and cap strong edges."""
    small = cv2.resize(gray, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    slow = cv2.resize(cv2.GaussianBlur(small, (0, 0), 4), gray.shape[::-1], interpolation=cv2.INTER_LINEAR)
    detail = gray.astype(np.float32) - slow
    limit = max(4., strength * float(np.median(abs(detail[::4, ::4]))))
    return np.uint8(np.clip(detail * (127 / limit) + 128, 0, 255))


def still_mask(old, new):
    """255 where two aligned pictures agree. `old` must already be laid over `new`."""
    scale = 320 / old.shape[1]
    size = (320, round(old.shape[0] * scale))
    a, b = (cv2.resize(i, size, interpolation=cv2.INTER_AREA) for i in (old, new))
    differ = cv2.GaussianBlur(cv2.absdiff(a, b), (0, 0), 1.7)
    still = np.uint8(differ < max(3., 2.5 * float(np.median(differ)))) * 255
    return cv2.resize(cv2.erode(still, np.ones((5, 5), np.uint8)), old.shape[::-1], interpolation=cv2.INTER_NEAREST)


def on_mask(mask, points):
    """Which points lie on the white part of a mask."""
    pixel = np.clip(np.rint(np.asarray(points).reshape(-1, 2)).astype(int), 0, np.array(mask.shape[::-1]) - 1)
    return mask[pixel[:, 1], pixel[:, 0]] > 0
