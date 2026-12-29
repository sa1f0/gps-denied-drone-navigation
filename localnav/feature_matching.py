"""Reciprocal feature matching and reusable FLANN indices for offline replay."""

import cv2


def flann():
    return cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=64))


def trained_flann(descriptors):
    matcher = flann()
    matcher.add([descriptors])
    matcher.train()
    return matcher


def reciprocal_ratio(forward, backward, ratio):
    reverse = {best.queryIdx: best.trainIdx for pair in backward if len(pair) == 2
               for best, alternative in [pair] if best.distance < ratio * alternative.distance}
    return [best for pair in forward if len(pair) == 2 for best, alternative in [pair]
            if best.distance < ratio * alternative.distance and reverse.get(best.trainIdx) == best.queryIdx]


def indexed_ratio_matches(query_index, reference_index, query, reference, ratio=.8):
    return reciprocal_ratio(reference_index.knnMatch(query, k=2), query_index.knnMatch(reference, k=2), ratio)
