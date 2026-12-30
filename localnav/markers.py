"""Printed-marker calls that work in both old and new OpenCV. Ubuntu's OpenCV on the Pi is version 4.6."""
import cv2


def marker_image(dictionary, identity, size):
    draw = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    return draw(dictionary, identity, size)


def marker_settings():
    # Version 4.6 also has DetectorParameters(), but using it there crashes Python.
    old = getattr(cv2.aruco, "DetectorParameters_create", None)
    settings = old() if old else cv2.aruco.DetectorParameters()
    settings.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return settings


def marker_finder(dictionary, settings):
    """A function that takes a gray image and returns corners, identities and rejected shapes."""
    if hasattr(cv2.aruco, "ArucoDetector"):
        return cv2.aruco.ArucoDetector(dictionary, settings).detectMarkers
    return lambda gray: cv2.aruco.detectMarkers(gray, dictionary, parameters=settings)
