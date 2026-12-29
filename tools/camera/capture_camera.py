"""Record camera calibration/query images without connecting to a flight controller."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import cv2
from localnav.camera import Camera


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",default="config/companion.json")
    p.add_argument("--output",type=Path,default=Path("calibration/images"))
    p.add_argument("--seconds",type=float,default=60)
    p.add_argument("--every",type=float,default=2)
    args = p.parse_args()
    if args.seconds<=0 or args.every<=0:
        p.error("Durations must be positive")
    profile = json.loads(Path(args.profile).read_text())
    config = json.loads(Path("config/cameras.json").read_text())[profile["camera_profile"]].copy()
    config.update(profile["camera_overrides"])
    config["calibration"] = None
    if config["source"]=="gazebo":
        p.error("Select the actual hardware camera")
    args.output.mkdir(parents=True,exist_ok=True)
    source = Camera(config)
    start,last_saved,last_sequence,count = time.monotonic(),-args.every,-1,0
    try:
        with (args.output/"capture.jsonl").open("w") as log:
            while time.monotonic()-start<args.seconds:
                now = time.monotonic()
                frame = source.read_latest()
                if frame and frame.sequence!=last_sequence and now-frame.received<.5 and now-start-last_saved>=args.every:
                    filename = f"{count:04d}.png"
                    cv2.imwrite(str(args.output/filename),frame.image)
                    log.write(json.dumps({"image":filename,"received_monotonic_s":frame.received,"config":config})+"\n")
                    log.flush()
                    last_saved,last_sequence = now-start,frame.sequence
                    count += 1
                    print("Saved",filename,flush=True)
                time.sleep(.02)
    finally:
        source.close()
    if not count:
        raise RuntimeError("No fresh camera frames at the configured size")


if __name__ == "__main__":
    main()
