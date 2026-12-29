"""Confirm actual Gazebo images before attempting any flight."""
import json
import os
from pathlib import Path
import sys
import time
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION","python")
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import cv2
from localnav.camera import Camera


def main():
    config = json.loads(Path("config/cameras.json").read_text())["pi_cam3"]
    camera = Camera(config)
    end = time.monotonic()+15
    count = 0
    sequence = -1
    start = time.monotonic()
    try:
        while time.monotonic()<end:
            frame = camera.read_latest()
            if frame and frame.sequence!=sequence:
                sequence = frame.sequence
                count += 1
                cv2.imwrite("output/gazebo_camera.png",frame.image)
            time.sleep(.02)
        report = {"frames":count,"fps":count/(time.monotonic()-start),"shape":frame.image.shape if frame else None}
        Path("output/camera_probe.json").write_text(json.dumps(report,indent=2))
        print(report)
        if count<10:
            raise SystemExit(1)
    finally:
        camera.close()


if __name__ == "__main__":
    main()
