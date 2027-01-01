"""Timestamped latest-frame sources. Never queue old frames behind inference."""
from dataclasses import dataclass
import importlib
import threading
import time
import json
import math
from pathlib import Path
import cv2
import numpy as np


@dataclass
class Frame:
    image: np.ndarray
    received: float
    sequence: int


class Camera:
    def __init__(self, config):
        self.config = config
        self.lock = threading.Lock()
        self.latest = None
        self.sequence = 0
        self.stopped = False
        self.node = None
        self.capture = None
        self.device = None
        self.picamera = None
        self.rectification = None
        if config.get("calibration"):
            calibration = json.loads(Path(config["calibration"]).read_text())
            if calibration.get("model") != "pinhole":
                raise ValueError("Camera adapter requires a pinhole distortion calibration")
            size = (config["width"],config["height"])
            if tuple(calibration["image_size"]) != size:
                raise ValueError("Calibration must match the exact camera output size/crop")
            K = np.asarray(calibration["camera_matrix"],float)
            D = np.asarray(calibration["distortion"],float)
            if K.shape != (3,3) or not np.isfinite(K).all() or not np.isfinite(D).all() or K[0,0]<=0 or K[1,1]<=0:
                raise ValueError("Invalid camera intrinsics")
            new_K,_ = cv2.getOptimalNewCameraMatrix(K,D,size,0,size,centerPrincipalPoint=True)
            self.rectification = cv2.initUndistortRectifyMap(K,D,None,new_K,size,cv2.CV_32FC1)
            config["hfov_deg"] = math.degrees(2*math.atan(size[0]/(2*new_K[0,0])))
        source = config["source"]
        if source == "gazebo":
            for transport, msgs in ((13,10),(12,9)):
                try:
                    self.node = importlib.import_module(f"gz.transport{transport}").Node()
                    image_type = importlib.import_module(f"gz.msgs{msgs}.image_pb2").Image
                    break
                except ImportError:
                    continue
            if self.node is None:
                raise ImportError("Install the matching Gazebo Python transport/messages bindings")
            if not self.node.subscribe(image_type, config["topic"], self._gazebo):
                raise RuntimeError("Gazebo camera subscription failed")
        elif source in ("v4l2", "gstreamer"):
            self.capture = cv2.VideoCapture(config["device"], cv2.CAP_GSTREAMER if source == "gstreamer" else cv2.CAP_ANY)
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH,config["width"])
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT,config["height"])
            self.capture.set(cv2.CAP_PROP_FPS,config["fps"])
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not self.capture.isOpened():
                raise RuntimeError("Camera did not open")
            threading.Thread(target=self._read, daemon=True).start()
        elif source == "picamera2":
            from picamera2 import Picamera2
            from libcamera import controls
            from .dataset_camera import WHOLE_SENSOR
            if "lens_position" not in config:
                raise ValueError("Set a measured fixed lens_position for the Pi Camera 3")
            self.picamera = Picamera2()
            settings = self.picamera.create_video_configuration(
                main={"size":(config["width"],config["height"]),"format":"RGB888"},
                controls={"FrameRate":config["fps"],"AfMode":controls.AfModeEnum.Manual,
                          "LensPosition":config["lens_position"]},queue=False,sensor=WHOLE_SENSOR)
            self.picamera.configure(settings)
            self.picamera.start()
            threading.Thread(target=self._read_pi,daemon=True).start()
        elif source == "oak":
            import depthai as dai
            pipeline = dai.Pipeline()
            rgb = pipeline.create(dai.node.ColorCamera)
            rgb.setPreviewSize(config["width"], config["height"])
            rgb.setPreviewKeepAspectRatio(False)
            rgb.setInterleaved(False)
            rgb.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
            rgb.setFps(config["fps"])
            output = pipeline.create(dai.node.XLinkOut)
            output.setStreamName("rgb")
            rgb.preview.link(output.input)
            self.device = dai.Device(pipeline)
            self.queue = self.device.getOutputQueue("rgb", maxSize=1, blocking=False)
            if config.get("depth_enabled"):
                raise ValueError("Depth fusion requires validated range calibration; RGB-only is implemented")
            threading.Thread(target=self._read_oak, daemon=True).start()
        else:
            raise ValueError(f"Unknown camera source {source}")

    def _put(self, image, timestamp):
        if image.shape[:2] != (self.config["height"],self.config["width"]):
            return  # Never apply intrinsics to a silently different capture mode.
        if self.rectification:
            image = cv2.remap(image,*self.rectification,cv2.INTER_LINEAR)
        with self.lock:
            self.sequence += 1
            self.latest = Frame(image, timestamp, self.sequence)

    def _gazebo(self, message):
        timestamp = time.monotonic()
        # Gazebo format R8G8B8 == 3. Respect row padding.
        if message.pixel_format_type != 3:
            return
        data = np.frombuffer(message.data, np.uint8).reshape(message.height, message.step)
        rgb = data[:, :message.width*3].reshape(message.height, message.width, 3)
        self._put(np.ascontiguousarray(rgb[:, :, ::-1]), timestamp)

    def _read(self):
        while not self.stopped:
            ok, image = self.capture.read()
            if ok:
                self._put(image, time.monotonic())
            else:
                time.sleep(.02)

    def _read_oak(self):
        while not self.stopped:
            packet = self.queue.tryGet()
            if packet:
                self._put(packet.getCvFrame(), time.monotonic())
            else:
                time.sleep(.005)

    def _read_pi(self):
        while not self.stopped:
            # Picamera2 RGB888 arrays are B,G,R in memory, as OpenCV expects.
            image = self.picamera.capture_array("main")
            self._put(image,time.monotonic())

    def read_latest(self):
        with self.lock:
            return self.latest

    def close(self):
        self.stopped = True
        if self.capture:
            self.capture.release()
        if self.node:
            self.node.unsubscribe(self.config["topic"])
        if self.device:
            self.device.close()
        if self.picamera:
            self.picamera.stop()
            self.picamera.close()
