"""Watch a map being drawn while you move the camera.

    python tools/mapping/live_map.py --pi pi@raspberrypi.local --key ~/.ssh/x500_pi --height-m 1.2
    python tools/mapping/live_map.py --video flight.mp4 --height-m 1.5
    python tools/mapping/live_map.py --webcam 0

Point the camera straight down at a floor with some texture: wood, a patterned rug, stone, asphalt. Move slowly and
come back over your own path. The yellow frame is what the camera sees now. If the text says "lost", go back
to a part already on the map. If you don't, a new piece of map is started and joined when you come back.

--height-m is the height of the camera at the start. It only sets the size in metres. No Pixhawk is needed,
and nothing is sent to one. Moving fast blurs the pictures, so in a dim room add light or a short exposure, such as
--exposure-us 4000 --gain 12.

Optical flow now carries the position between SIFT matches, see localnav/slam_map.py. --version 1 is the older map
without flow. The first form runs the work on the Pi and only shows the result here.
"""
import argparse
import json
import math
from pathlib import Path
import queue
import shlex
import struct
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np

from localnav.live_map import LiveMap, ground_width
from localnav.slam_tracker import SlamTracker


class NewMap:
    """SLAM with flow, behind the same few names the older LiveMap has."""

    def __init__(self, width, height, hfov_deg, height_m):
        focal = width / 2 / math.tan(math.radians(hfov_deg) / 2)
        self.tracker = SlamTracker([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]], height_m=height_m or 1.2, steady=True)
        self.metres_per_pixel = 1. if height_m else 0.      # Its places are in metres already.

    keyframes = property(lambda self: self.tracker.map.keyframes)
    piece = property(lambda self: self.tracker.map.piece)
    last = property(lambda self: self.tracker.place())
    loops = property(lambda self: self.tracker.map.counts["loops"])
    joins = property(lambda self: self.tracker.map.counts["joins"])
    dropped = property(lambda self: self.tracker.map.counts["refused_loops"])

    def add(self, image, seconds):
        return self.tracker.update(seconds, image)

    def picture(self, size):
        image, metres, _ = self.tracker.picture(size)
        return image, metres if self.metres_per_pixel else None

    def advice(self):
        return "Point it straight down" if self.tracker.map.tilted() else ""


def pi_frames(args):
    from picamera2 import Picamera2
    from libcamera import controls
    from localnav.dataset_camera import WHOLE_SENSOR
    camera = Picamera2()
    options = {"FrameRate": 20}
    options |= dict(AfMode=controls.AfModeEnum.Manual, LensPosition=args.lens_position) if args.lens_position is not None \
        else dict(AfMode=controls.AfModeEnum.Continuous)
    if args.exposure_us:
        options |= dict(AeEnable=False, ExposureTime=args.exposure_us, AnalogueGain=args.gain)
    camera.configure(camera.create_video_configuration(main=dict(size=(960, 540), format="RGB888"), controls=options, queue=False, sensor=WHOLE_SENSOR))
    camera.start()
    try:
        while True:
            yield camera.capture_array("main"), time.monotonic()
    finally:
        camera.stop()
        camera.close()


def video_frames(source, every):
    video = cv2.VideoCapture(source)
    fps, number = video.get(cv2.CAP_PROP_FPS) or 30, 0
    while True:
        ok, image = video.read()
        if not ok:
            return
        if number % every == 0:
            yield image, number / fps
        number += 1


def compose(live, image, rate, size=(1100, 720)):
    """Map on the left, the camera's view and a few numbers on the right."""
    side = 320
    out = np.full((size[1], size[0], 3), 24, np.uint8)
    picture, metres = live.picture((size[0] - side, size[1]))
    out[:, :size[0] - side] = picture
    small = cv2.resize(image, (side - 20, round((side - 20) * image.shape[0] / image.shape[1])), interpolation=cv2.INTER_AREA)
    out[10:10 + small.shape[0], size[0] - side + 10:size[0] - 10] = small
    place, y = live.last, small.shape[0] + 50
    colour = (90, 90, 255) if place.state == "lost" else (120, 220, 120)
    lines = [(place.state.upper(), colour), (f"{rate:.1f} pictures a second", None), (f"{place.work_ms:.0f} ms per picture", None),
             (f"{len(live.keyframes)} photos in the map", None), (f"{live.loops} loops closed", None), (f"{len(np.unique(live.piece))} pieces of map", None), (f"{place.inliers} points agree", None)]
    if metres:
        lines.append((f"{abs(place.b) * live.metres_per_pixel:.2f} m from the start", None))
        length = next(v for v in (5, 2, 1, .5, .2, .1) if v / metres < 220 or v == .1)
        cv2.line(out, (24, size[1] - 24), (24 + round(length / metres), size[1] - 24), (255, 255, 255), 3)
        cv2.putText(out, f"{length:g} m", (24, size[1] - 34), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
    if getattr(live, "advice", str)():
        lines.append((live.advice(), (90, 190, 255)))
    for text, colour in lines:
        cv2.putText(out, text, (size[0] - side + 14, y), cv2.FONT_HERSHEY_SIMPLEX, .6, colour or (225, 225, 225), 1, cv2.LINE_AA)
        y += 32
    return out


def work(args, show):
    """Read pictures, place them, and hand finished screens to `show`. Returns the numbers of the run."""
    frames = pi_frames(args) if args.camera == "pi" else video_frames(args.video or args.webcam, args.every)
    live, times, states, began, drawn, seen = None, [], [], time.monotonic(), 0., []
    try:
        for image, seconds in frames:
            if live is None:
                live = NewMap(image.shape[1], image.shape[0], args.hfov_deg, args.height_m) if args.version == 2 else \
                    LiveMap(metres_per_pixel=ground_width(args.height_m, args.hfov_deg) / 480 if args.height_m else 0.)
            place = live.add(image, seconds)
            times.append(place.work_ms)
            states.append(place.state)
            now = time.monotonic()
            seen = [t for t in seen if now - t < 2] + [now]
            if now - drawn > .25:
                drawn = now
                if show(compose(live, image, len(seen) / 2)) is False:
                    break
            if args.seconds and now - began > args.seconds:
                break
    except (KeyboardInterrupt, BrokenPipeError):
        pass
    finally:
        frames.close()
    if live is None:
        raise SystemExit("No pictures arrived.")
    result = dict(pictures=len(times), seconds=time.monotonic() - began, pictures_per_s=len(times) / (time.monotonic() - began),
                  work_ms_median=float(np.median(times)), work_ms_p95=float(np.percentile(times, 95)), keyframes=len(live.keyframes),
                  loops=live.loops, loops_dropped=live.dropped, pieces=len(np.unique(live.piece)), joins=live.joins, lost_share=states.count("lost") / len(states))
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        picture, metres = live.picture((2400, 2400))
        cv2.imwrite(str(args.output / "map.png"), picture)
        (args.output / "result.json").write_text(json.dumps(result | dict(metres_per_pixel=metres), indent=1))
    return result


def remote(args, show):
    """Start this program on the Pi and show the screens it sends back."""
    folder = args.pi_folder.rstrip("/")
    command = [f"{args.pi_python}", "-u", "tools/mapping/live_map.py", "--camera", "pi", "--stream", "--hfov-deg", str(args.hfov_deg),
               "--version", str(args.version)]
    for name in ("height_m", "lens_position", "exposure_us", "gain", "seconds", "output"):
        value = getattr(args, name)
        if value:
            command += [f"--{name.replace('_', '-')}", Path(value).as_posix() if name == "output" else str(value)]
    # ~ must stay unquoted, so that the Pi fills it in.
    quote = lambda s: "~/" + shlex.quote(s[2:]) if s.startswith("~/") else shlex.quote(s)
    key = ["-i", str(args.key.expanduser()), "-o", "IdentitiesOnly=yes"] if args.key else []
    ssh = subprocess.Popen(["ssh", "-o", "BatchMode=yes", *key, args.pi, f"cd {quote(folder)} && " + " ".join(map(quote, command))],
                           stdout=subprocess.PIPE)
    try:
        while True:
            head = ssh.stdout.read(4)
            if len(head) < 4:
                break
            data = ssh.stdout.read(struct.unpack(">I", head)[0])
            screen = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if screen is None or show(screen) is False:
                break
    finally:
        ssh.terminate()
        ssh.wait(timeout=10)
    return {}


def window(job, save):
    """A small window that shows the newest screen. S saves it, Esc or Q closes."""
    import tkinter
    root, newest, closing = tkinter.Tk(), queue.Queue(maxsize=1), threading.Event()
    root.title("Live map")
    label = tkinter.Label(root, bg="#181818", fg="white", text="Starting the camera…", width=90, height=30)
    label.pack()
    latest = {}

    def show(screen):
        if newest.full():
            try:
                newest.get_nowait()
            except queue.Empty:
                pass
        newest.put(screen)
        return not closing.is_set()

    def run():
        try:
            latest["result"] = job(show)
        except BaseException as error:
            latest["error"] = str(error) or repr(error)

    def tick():
        try:
            latest["screen"] = newest.get_nowait()
            image = tkinter.PhotoImage(data=cv2.imencode(".ppm", latest["screen"])[1].tobytes())
            label.configure(image=image, width=0, height=0)
            label.image = image
        except queue.Empty:
            pass
        if not worker.is_alive() and newest.empty() and not latest.get("told"):
            latest["told"] = True
            root.title("Live map (stopped)")
            if "screen" not in latest:
                label.configure(text=latest.get("error", "No pictures arrived. Is the camera in use?"))
        root.after(30, tick)

    def keep(_=None):
        if "screen" in latest:
            save.mkdir(parents=True, exist_ok=True)
            path = save / f"live_map_{time.strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(str(path), latest["screen"])
            root.title(f"Live map, saved {path}")

    def close(_=None):
        closing.set()
        worker.join(timeout=5)
        root.destroy()

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    root.bind("s", keep), root.bind("q", close), root.bind("<Escape>", close)
    root.protocol("WM_DELETE_WINDOW", close)
    tick()
    root.mainloop()
    if "error" in latest:
        raise SystemExit(latest["error"])
    return latest.get("result")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--pi", metavar="USER@HOST", help="run on this Pi and show the map here")
    source.add_argument("--video")
    source.add_argument("--webcam", type=int)
    source.add_argument("--camera", choices=["pi"], help="this computer is the Pi")
    p.add_argument("--height-m", type=float)
    p.add_argument("--hfov-deg", type=float, default=66.)
    p.add_argument("--lens-position", type=float, help="fixed focus: 1 / distance in metres. Default is autofocus")
    p.add_argument("--exposure-us", type=int)
    p.add_argument("--gain", type=float, default=4.)
    p.add_argument("--every", type=int, default=3, help="for a video: use every n-th picture")
    p.add_argument("--seconds", type=float)
    p.add_argument("--output", type=Path, help="folder for the finished map and the numbers")
    p.add_argument("--version", type=int, choices=[1, 2], default=2, help="2: with optical flow. 1: the older map")
    p.add_argument("--no-window", action="store_true")
    p.add_argument("--stream", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--key", type=Path, help="SSH key for --pi")
    p.add_argument("--pi-folder", default="~/geolocalization-dev")
    p.add_argument("--pi-python", default="~/geolocalization-dev/.venv/bin/python")
    args = p.parse_args()
    cv2.setNumThreads(3)
    if args.stream:
        def show(screen):
            data = cv2.imencode(".jpg", screen, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            sys.stdout.buffer.write(struct.pack(">I", len(data)) + data)
            sys.stdout.buffer.flush()
        result = work(args, show)
        print(json.dumps(result), file=sys.stderr)
        return
    job = (lambda show: remote(args, show)) if args.pi else (lambda show: work(args, show))
    result = job(lambda screen: True) if args.no_window else window(job, args.output or Path("output/live_map"))
    if result:
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
