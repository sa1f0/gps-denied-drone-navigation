"""Camera Module 3 for the station: live settings, one-shot focus and picture quality checks.

Images have the same fields as dataset_camera.PiCapture, so the flight code and the
recorder treat both the same way.
"""
import math
import queue
import threading
import time

import cv2
import numpy as np

from .dataset import clean
from .dataset_camera import WHOLE_SENSOR
from .flow_odometry import ground_points

FOCUS_RANGE = (0., 15.)   # Dioptres: 1 divided by the distance in metres.


def picture_quality(gray):
    """Numbers that say whether flow can use this picture."""
    small = cv2.resize(gray, (640, round(640 * gray.shape[0] / gray.shape[1])), interpolation=cv2.INTER_AREA)
    h, w = gray.shape
    centre = gray[h // 4:3 * h // 4, w // 4:3 * w // 4]
    points = ground_points(small, 350)   # The same choice the tracker makes.
    histogram = np.bincount(small.ravel() >> 3, minlength=32) / small.size
    return dict(sharpness=float(cv2.Laplacian(centre, cv2.CV_64F).var()), points=0 if points is None else len(points),
                brightness=float(small.mean()), dark_pct=100 * float(histogram[0]), bright_pct=100 * float(histogram[-1]),
                histogram=[round(float(v), 4) for v in histogram])


def control_values(settings):
    """Checked camera controls from station settings. Exposure None means automatic."""
    fps = float(settings.get("fps", 20))
    lens, exposure, gain = settings.get("lens_position"), settings.get("exposure_us"), float(settings.get("gain", 1.))
    if not 5 <= fps <= 30:
        raise ValueError("Use 5–30 images per second.")
    values = {"FrameRate": fps}
    if lens is not None:
        if not math.isfinite(lens) or not FOCUS_RANGE[0] <= lens <= FOCUS_RANGE[1]:
            raise ValueError("Focus must be 0–15.")
        values["LensPosition"] = float(lens)
    if exposure is None:
        return values | {"AeEnable": True}
    if not 50 <= exposure < 1e6 / fps or not 1 <= gain <= 16:
        raise ValueError("Exposure must be shorter than the time between images, with gain 1–16.")
    return values | {"AeEnable": False, "ExposureTime": int(exposure), "AnalogueGain": gain}


class LiveCamera:
    """`deliver(item)` is called from the camera thread for every image."""

    def __init__(self, settings, deliver):
        self.settings, self.deliver = dict(settings), deliver
        self.size = int(settings.get("width", 1280)), int(settings.get("height", 720))
        control_values(self.settings)
        self.requests, self.stop_event, self.started = queue.Queue(), threading.Event(), threading.Event()
        self.error, self.count, self.focus_result = None, 0, None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def apply(self, settings):
        control_values(self.settings | settings)
        self.requests.put(("settings", settings))

    def autofocus(self, done):
        """Focus once on what is in view, lock there, and report the lens position."""
        self.requests.put(("focus", done))

    def _handle(self, camera, controls):
        while not self.requests.empty():
            kind, value = self.requests.get()
            if kind == "settings":
                self.settings.update(value)
                camera.set_controls(control_values(self.settings) | {"AfMode": controls.AfModeEnum.Manual})
            else:
                camera.set_controls({"AfMode": controls.AfModeEnum.Auto, "AfRange": controls.AfRangeEnum.Full})
                camera.set_controls({"AfTrigger": controls.AfTriggerEnum.Start})
                self.focusing = value, time.monotonic() + 6, False

    def _check_focus(self, camera, controls, metadata):
        done, deadline, scanned = self.focusing
        state = metadata.get("AfState")
        state = getattr(state, "value", state)
        # 1 scanning, 2 focused, 3 failed. An old result can still show before the new scan begins.
        scanned = scanned or state == 1
        self.focusing = done, deadline, scanned
        if time.monotonic() < deadline and not (scanned and state in (2, 3)):
            return
        lens, ok = metadata.get("LensPosition"), scanned and state == 2
        if ok:
            self.settings["lens_position"] = round(float(lens), 3)
        camera.set_controls(control_values(self.settings) | {"AfMode": controls.AfModeEnum.Manual})
        self.focusing = None
        done(ok, self.settings.get("lens_position"))

    def _run(self):
        camera, self.focusing = None, None
        try:
            from libcamera import controls
            from picamera2 import Picamera2
            camera = Picamera2()
            camera.configure(camera.create_video_configuration(main={"size": self.size, "format": "RGB888"},
                controls=control_values(self.settings) | {"AfMode": controls.AfModeEnum.Manual}, queue=False, sensor=WHOLE_SENSOR))
            camera.start()
            self.started.set()
            while not self.stop_event.is_set():
                self._handle(camera, controls)
                request = camera.capture_request()
                received = time.monotonic_ns()
                try:
                    metadata = clean(request.get_metadata())
                    ok, jpeg = cv2.imencode(".jpg", request.make_array("main"), [cv2.IMWRITE_JPEG_QUALITY, 95])
                finally:
                    request.release()
                if not ok:
                    raise RuntimeError("JPEG encoding failed")
                if self.focusing:
                    self._check_focus(camera, controls, metadata)
                self.deliver(dict(sequence=self.count, host_received_monotonic_ns=received,
                                  sensor_timestamp_ns=metadata.get("SensorTimestamp"), metadata=metadata, jpeg=jpeg.tobytes()))
                self.count += 1
        except Exception as error:
            self.error = str(error) or repr(error)
        finally:
            self.started.set()
            if camera:
                try:
                    camera.stop()
                finally:
                    camera.close()

    def close(self):
        self.stop_event.set()
        if self.thread.ident:
            self.thread.join(timeout=4)
        return not self.thread.is_alive()
