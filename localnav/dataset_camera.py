"""Bounded camera-to-recorder queue. Camera I/O never blocks MAVLink reception."""
import asyncio
import threading
import time

from .dataset import clean, finite


def manual_exposure_controls(exposure_us, analogue_gain, fps):
    """Optional controls for comparing automatic and short-exposure recordings."""
    if exposure_us is None:
        return {}
    if (type(exposure_us) is not int or not finite(fps) or fps <= 0
            or not 0 < exposure_us < 1e6 / fps or not finite(analogue_gain) or analogue_gain < 1):
        raise ValueError("Use an exposure shorter than the frame interval and a gain of at least 1.")
    return {"AeEnable": False, "ExposureTime": exposure_us, "AnalogueGain": analogue_gain}


# Without this, picamera2 picks a faster mode for small pictures that only reads the middle two thirds of a
# Camera Module 3's sensor: 47° wide instead of 66°. Recordings up to 1 January 2027 were made that way.
WHOLE_SENSOR = dict(output_size=(2304, 1296), bit_depth=10)


class PiCapture:
    def __init__(self, args, loop, queue):
        self.args, self.loop, self.queue = args, loop, queue
        self.stop_event = threading.Event()
        self.error = None
        self.dropped = 0
        self.configuration = None
        self.started = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _enqueue(self, item):
        try:
            self.queue.put_nowait(item)
        except asyncio.QueueFull:
            self.dropped += 1

    def _run(self):
        camera = None
        try:
            import cv2
            from picamera2 import Picamera2
            from libcamera import controls
            camera = Picamera2()
            exposure = manual_exposure_controls(getattr(self.args, "exposure_us", None),
                                                getattr(self.args, "analogue_gain", 1.), self.args.fps)
            camera.configure(camera.create_video_configuration(
                main={'size': (self.args.width, self.args.height), 'format': 'RGB888'},
                controls={'FrameRate': self.args.fps, 'AfMode': controls.AfModeEnum.Manual,
                          'LensPosition': self.args.lens_position} | exposure, queue=False, sensor=WHOLE_SENSOR))
            self.configuration = clean(dict(settings=camera.camera_configuration(), properties=camera.camera_properties))
            camera.start()
            self.started.set()
            sequence = 0
            while not self.stop_event.is_set():
                begin_ns = time.monotonic_ns()
                request = camera.capture_request()
                received_ns, wall_ns = time.monotonic_ns(), time.time_ns()
                try:
                    metadata = clean(request.get_metadata())
                    image = request.make_array('main')
                    ok, jpeg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if not ok:
                        raise RuntimeError('JPEG encoding failed')
                    item = dict(sequence=sequence, host_request_begin_ns=begin_ns,
                        host_received_monotonic_ns=received_ns, host_received_unix_ns=wall_ns,
                        sensor_timestamp_ns=metadata.get('SensorTimestamp'), metadata=metadata,
                        jpeg=jpeg.tobytes())
                    self.loop.call_soon_threadsafe(self._enqueue, item)
                    sequence += 1
                finally:
                    request.release()
        except Exception as exc:
            self.error = repr(exc)
            self.started.set()
        finally:
            if camera:
                try:
                    camera.stop()
                finally:
                    camera.close()

    def start(self):
        self.thread.start()

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=3)
        return not self.thread.is_alive()
