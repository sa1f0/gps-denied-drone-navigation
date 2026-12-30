"""Turn a saved search mission into a video: the camera on the left, the growing map on the right.

    python tools/figures/render_search_mission.py output/crosshair_search_.../map_all

Everything drawn is what the program knew at that moment. Only the last line uses the simulator's true place.
The MP4 needs Windows. `--gif` saves a short animation instead.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools/figures")]
from anim import BLUE, DIM, GREEN, GREY, HEIGHT, RED, WHITE, WIDTH, YELLOW, Canvas, save
from localnav.flow_pipeline import FlowPipeline, PipelineConfig

SIDE, SPAN, SCALE = 8., 10., 60      # Searched square, metres shown, map pixels per metre.
LEFT, TOP, BIG = 430, 52, 350        # The map on the canvas.
CROSS = .3


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class Mission:
    def __init__(self, folder, hfov, camera_frd, range_frd):
        self.folder, self.session = folder, folder / "session"
        self.result = json.loads((folder / "result.json").read_text())
        self.begin, self.end = self.result["vision_started_s"], self.result["hold_end_s"]
        self.origin = np.array(self.result["origin_ne_m"])
        self.flow = [r for r in rows(self.session / "flow.jsonl") if r["quality"] >= 0]
        self.times = np.array([r["seconds"] for r in self.flow])
        self.frames = [(r["sensor_timestamp_ns"] / 1e9, r["image"]) for r in rows(self.session / "frames.jsonl")]
        self.frame_times = np.array([t for t, _ in self.frames])
        events = rows(self.session / "events.jsonl")
        self.seen = [e for e in events if e["event"] == "crosshair"]
        self.states = [e for e in events if e["event"] == "search"]
        self.aims = np.array([(e["t"], e["north_m"], e["east_m"]) for e in events if e["event"] == "aim"])
        self.yaw = [math.nan]
        self.pipeline = FlowPipeline(PipelineConfig(hfov_deg=hfov, camera_frd=camera_frd, range_frd=range_frd))
        self.telemetry = iter(rows(self.session / "telemetry.jsonl"))
        self.waiting = next(self.telemetry, None)
        n = round(SPAN * SCALE)
        self.map = np.zeros((n, n, 3), np.uint8)
        self.path, self.drawn, self.last = [], -1., None
        self.small = False           # A softer photo makes a much smaller GIF.

    def pose(self, t):
        while self.waiting and self.waiting["received_monotonic_ns"] / 1e9 <= t + .15:
            self.pipeline.receive(self.waiting["message"], self.waiting["fields"], self.waiting["received_monotonic_ns"] / 1e9)
            self.waiting = next(self.telemetry, None)
        return self.pipeline.orientation(t)

    def place(self, t):
        r = self.flow[int(np.clip(np.searchsorted(self.times, t), 0, len(self.flow) - 1))]
        return np.array([r["north_m"], r["east_m"]]) - self.origin

    def advance(self, t):
        """Reads the photo at `t`, adds it to the map and returns everything there is to draw."""
        stamp, name = self.frames[max(0, int(np.searchsorted(self.frame_times, t, "right")) - 1)]
        if self.last and self.last["stamp"] == stamp:
            return self.last
        photo = cv2.imread(str(self.session / name))
        pose, at = self.pose(stamp), self.place(stamp)
        self.pipeline.rectify(photo[..., 0])
        look = None
        if pose.rotation is not None and pose.height:
            h, w = photo.shape[:2]
            look = self.pipeline.lens.full @ pose.rotation.T @ np.array([[1., 0, 0], [0, 1., 0], [0, 0, pose.height]])
            to_map = np.array([[0, SCALE, (SPAN / 2 + at[1]) * SCALE], [-SCALE, 0, (SPAN / 2 - at[0]) * SCALE], [0, 0, 1.]]) @ np.linalg.inv(look)
            if stamp >= self.begin and stamp - self.drawn > .3:
                size = self.map.shape[1::-1]
                soft = cv2.GaussianBlur(photo, (0, 0), .4 * photo.shape[1] / (SCALE * 1.95))
                mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), to_map, size) > 250
                self.map[mask] = cv2.warpPerspective(soft, to_map, size)[mask]
                self.drawn = stamp
            self.outline = cv2.perspectiveTransform(np.array([[[0, 0], [w, 0], [w, h], [0, h]]], float), to_map)[0] / SCALE
        if stamp >= self.begin:
            self.path.append(at)
        self.last = dict(stamp=stamp, photo=photo, at=at, look=look)
        return self.last

    def draw(self, canvas, t):
        now = self.advance(t)
        state = next((s for s in reversed(self.states) if s["t"] <= t and s["state"] != "FOUND"), None)
        place = next((np.array(s["agreed_place"]) for s in reversed(self.places()) if s["t"] <= t), None)
        name = state["state"] if state else "SEARCHING"
        canvas.text(20, 24, "Simulated search on vision, no GPS", 20, WHITE, anchor="lm")
        canvas.text(WIDTH - 20, 24, f"{max(0., t - self.begin):.0f} s", 20, GREY, anchor="rm")
        w = 364
        canvas.picture(cv2.GaussianBlur(now["photo"], (0, 0), 2.5) if self.small else now["photo"], 20, TOP, w)
        zoom = w / now["photo"].shape[1]
        if now["look"] is not None:
            near = [e for e in self.seen if abs(e["t"] - now["stamp"]) < .3]
            if near:
                e = min(near, key=lambda e: abs(e["t"] - now["stamp"]))
                p = now["look"] @ np.array([*(np.array(e["place"]) - now["at"]), 1.])
                p = p[:2] / p[2] * zoom
                canvas.ring(20 + p[0], TOP + p[1], 42, YELLOW, 3)
        canvas.text(20, TOP + 289, "What the camera sees", 15, GREY, anchor="lm")
        found = f"at {place[0]:+.2f} m north, {place[1]:+.2f} m east" if place is not None else ""
        words = dict(SEARCHING="Searching, SLAM draws the map" if place is None else "Seen. Finishing the map first",
                     GOING="Found. Flying to it", OVER="Hovering over it", DONE="Hovering over it", MISSING="Nothing here")[name]
        canvas.text(20, TOP + 319, words, 23, GREEN if name in ("OVER", "DONE") else RED if name == "MISSING" else YELLOW, anchor="lm")
        canvas.text(20, TOP + 346, found, 17, WHITE, anchor="lm")
        if t >= self.end - .5:
            canvas.text(20, TOP + 372, self.verdict(), 17, WHITE, anchor="lm")
        k = BIG / SPAN
        spot = lambda p: (LEFT + (SPAN / 2 + p[1]) * k, TOP + (SPAN / 2 - p[0]) * k)
        canvas.picture(np.uint8(self.map * .8), LEFT, TOP, BIG, BIG)
        canvas.box(LEFT, TOP, BIG, BIG, DIM, 1)
        corner = spot((SIDE / 2, -SIDE / 2))
        canvas.box(*corner, SIDE * k, SIDE * k, GREY, 1.5)
        canvas.line([spot(p) for p in self.path[::2]], BLUE, 2.5)
        if t >= self.begin - 2 and now["look"] is not None:
            canvas.polygon([(LEFT + x * k, TOP + y * k) for x, y in self.outline], outline=WHITE, width=1.5)
        canvas.dot(*spot(now["at"]), 3.5, WHITE)
        if place is not None:
            canvas.ring(*spot(place), 13, YELLOW, 2.5)
        canvas.text(LEFT + BIG / 2, TOP + BIG + 18, "The map it draws of the unknown 8 × 8 m area", 15, GREY)

    def places(self):
        if not hasattr(self, "_places"):
            self._places = [dict(t=e["t"], agreed_place=e["place"]) for e in self.seen if e["agreed"]]
        return self._places

    def verdict(self):
        score = self.result["score"]
        if "hover_from_crosshair_m" in score:
            return f"True distance while hovering: {100 * score['hover_from_crosshair_m']['typical']:.0f} cm, at most {100 * score['hover_from_crosshair_m']['largest']:.0f} cm"
        return f"True position error: at most {100 * score['estimate_error_m']['largest']:.0f} cm"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mission", type=Path)
    parser.add_argument("--speed", type=float, default=3.)
    parser.add_argument("--gif", type=Path)
    parser.add_argument("--gif-speed", type=float, default=6.)
    parser.add_argument("--picture", type=float, help="only save one picture, this many seconds into the search")
    args = parser.parse_args()
    make = lambda: Mission(args.mission, 66., (0., 0., .08), (0., 0., .195))
    mission = make()
    start, seconds = mission.begin - 1, mission.end - mission.begin + 1
    if args.picture is not None:
        for t in np.arange(start, mission.begin + args.picture, .3):
            mission.advance(t)
        canvas = Canvas()
        mission.draw(canvas, mission.begin + args.picture)
        cv2.imwrite(str(args.mission / "picture.png"), canvas.done()[..., ::-1])
        return
    if args.gif:
        mission.small = True
        return save(lambda canvas, t: mission.draw(canvas, start + min(seconds, t * args.gif_speed)), seconds / args.gif_speed + .2, args.gif, 56, 3.)
    fps, path = 15, args.mission / "mission.mp4"
    video = cv2.VideoWriter(str(path), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"avc1"), fps, (WIDTH, HEIGHT))
    if not video.isOpened():
        raise SystemExit("Could not write the video")
    count = int(seconds * fps / args.speed)
    for i in range(count + 3 * fps):
        if i <= count:
            canvas = Canvas()
            mission.draw(canvas, start + min(seconds, i * args.speed / fps))
            picture = canvas.done()[..., ::-1]
        video.write(picture)
    video.release()
    print(path, f"{path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
