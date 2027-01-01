"""Turn simulated flights of the station program into videos: the drone in 3D, its camera, the map from above, the sticks.

    python tools/figures/render_flight_videos.py output/flow_station_sitl_<time> [case ...]

The drone and the blue path are the simulator's true position. The orange path is what the camera worked out by
itself. H.264 is written through Windows, so run it there. Without case names it makes every flight, and with
`--reel` also one short video with the best parts.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools/figures")]
from anim import _fonts

W, H, FPS, GROUND_M, TEXTURE = 1280, 720, 20, 12., 2048
SIDE = 380                                      # The column on the right.
BLUE, ORANGE, YELLOW, RED, GREEN = (88, 166, 255), (255, 150, 60), (255, 214, 60), (252, 98, 85), (120, 210, 120)
WHITE, GREY, PANEL = (238, 240, 243), (150, 158, 168), (18, 22, 28)
MODES = {0: "Stabilize", 2: "Alt Hold", 3: "Auto", 4: "Guided", 5: "Loiter", 6: "Return to launch", 7: "Circle", 9: "Land", 16: "PosHold",
         17: "Brake", 20: "Guided without GPS", 21: "Smart return"}
PHASES = {"takeoff": "Taking off", "comparing vision with GPS": "Comparing vision with GPS", "holding on vision": "Holding on the camera alone", "flying on vision": "Flying on the camera alone",
          "searching on vision": "Searching on the camera alone", "flying to the crosshair": "Flying to the crosshair",
          "hovering over the crosshair": "Hovering over the crosshair", "landing": "Landing", "hover on GPS": "Hovering on GPS",
          "stopped": "The pilot has it", "done": "Landed", "nothing found": "No crosshair here. Going down", "returning to GPS": "Going back to GPS"}
TITLES = {
    "hold": "Vision hold", "line": "Out and back on GPS", "square": "Square on GPS", "land_now": "Vision hold: LAND pressed",
    "laptop_gone": "Vision hold: the laptop disappears", "pilot": "Vision hold: pilot moves roll", "yaw": "Vision hold: pilot moves yaw",
    "throttle": "Vision hold: pilot moves throttle", "small_roll": "Vision hold: a small roll", "landing": "Pilot moves a stick while it lands",
    "low_throttle": "Throttle left down", "modes": "Hover on GPS", "slam_hold": "Vision hold with SLAM", "slam_dies": "Vision hold: SLAM crashes",
    "slam_hangs": "Vision hold: SLAM freezes", "slam_land_now": "SLAM hold: LAND pressed", "slam_laptop_gone": "SLAM hold: the laptop disappears",
    "slam_pilot": "SLAM hold: pilot moves roll", "slam_line": "Out and back, SLAM watching", "search": "Search 8 x 8 m for a crosshair",
    "search_map_all": "Search: whole area first", "search_none": "Search: no crosshair there", "search_slam_dies": "Search: SLAM crashes",
    "search_land_now": "Search: LAND pressed", "search_pilot": "Search: pilot takes over", "check": "After the one-button check",
    "every_mode": "A stick in every mode (Pi)", "lua_every_mode": "A stick in every mode (Pixhawk script)", "lua_roll": "Pixhawk script: pilot moves roll",
    "lua_throttle": "Pixhawk script: pilot moves throttle", "lua_landing": "Pixhawk script: stick while landing",
    "lua_pi_dead": "The Pi dies, the pilot takes over", "lua_pi_dead_hold": "The Pi dies during a vision hold", "lua_no_move": "Pixhawk script: nobody moves a stick"}
ACTS = {"land_now": "LAND pressed in the app", "laptop_gone": "The laptop disconnects", "slam_dies": "SLAM crashes", "slam_hangs": "SLAM freezes",
        "lua_pi_dead": "The Pi stops completely"}


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def pixhawk_log(path, wanted=("MODE", "RCIN")):
    """The few messages we need from an ArduPilot DataFlash log, as rows of (seconds, values)."""
    data, at, formats, found = path.read_bytes(), 0, {128: ("FMT", "<BB4s16s64s", 89)}, {name: [] for name in wanted}
    kinds = dict(b="b", B="B", h="h", H="H", i="i", I="I", f="f", d="d", n="4s", N="16s", Z="64s", c="h", C="H", e="i", E="I", L="i", M="B", q="q", Q="Q", a="64s", g="e")
    while at + 3 <= len(data):
        if data[at] != 0xA3 or data[at + 1] != 0x95 or data[at + 2] not in formats:
            at += 1
            continue
        name, layout, size = formats[data[at + 2]]
        if at + size > len(data):
            break
        if name == "FMT":
            kind, length, label, types, _ = struct.unpack(layout, data[at + 3:at + size])
            formats[kind] = label.rstrip(b"\0").decode(), "<" + "".join(kinds.get(c, "") for c in types.rstrip(b"\0").decode()), length
        elif name in found:
            values = struct.unpack(layout, data[at + 3:at + size])
            found[name].append((values[0] / 1e6, *values[1:]))
        at += size
    return found


def rotation(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def font(size, cache={}):
    if size not in cache:
        folder = Path("C:/Windows/Fonts/segoeui.ttf")
        cache[size] = ImageFont.truetype(str(folder if folder.exists() else _fonts()[0]), size)
    return cache[size]


class Flight:
    def __init__(self, folder):
        self.name, self.data = folder.name, next(p for p in (folder / "datasets").iterdir() if p.is_dir())
        station = json.loads((folder / "station.json").read_text(encoding="utf-8"))
        self.mission, self.acted, self.passed = station.get("mission") or {}, station.get("acted_s"), station["passed"]
        truth = lines(folder / "truth.jsonl")
        self.t = np.array([r["t"] for r in truth])
        self.p = np.array([(r["e"], r["n"], r["up"]) for r in truth])
        self.q = [r["q"] for r in truth]
        self.floor = float(np.median(self.p[:200, 2]))
        self.frames = [(r["sensor_timestamp_ns"] / 1e9, r["image"]) for r in lines(self.data / "frames.jsonl")]
        self.phases = [(e["t"], e["name"]) for e in station["events"] if e["kind"] == "phase"]
        flow = [r for r in lines(self.data / "flow.jsonl") if r["quality"] >= 0]
        self.flow_t = np.array([r["seconds"] for r in flow])
        self.flow = np.array([(r["east_m"], r["north_m"]) for r in flow]).reshape(-1, 2)
        events = lines(self.data / "events.jsonl")
        self.slam = [e for e in events if e["event"] == "slam" and e.get("action") == "used"]
        self.found = next(((e["t"], e["place"]) for e in events if e["event"] == "search" and e["state"] == "FOUND"), None)
        self.origin = np.array(self.mission.get("origin_ne_m") or (0, 0))[::-1]
        ground = folder / "ground.json"
        spot = json.loads(ground.read_text())["crosshair"] if ground.is_file() else None
        self.cross = spot and (spot["east_m"], spot["north_m"])
        log = pixhawk_log(next((folder / "logs").glob("*.BIN")))
        self.modes = [(r[0], r[2]) for r in log["MODE"]]
        rcin = log["RCIN"]
        # Newer logs may put another number before the channels, so find the first that looks like a stick.
        first = next((i for i in range(1, 4) if rcin and 900 <= rcin[0][i] <= 2100), 1)
        self.stick_t, self.sticks = np.array([r[0] for r in rcin]), np.array([r[first:first + 4] for r in rcin])
        self.vision = self.mission.get("vision_started_s")
        self.held = self.vision and (self.mission.get("held_s") and self.vision + self.mission["held_s"])
        takeoff = next((t for t, n in self.phases if n == "takeoff"), self.t[0])
        rising = self.t[self.p[:, 2] > self.floor + .05]
        self.begin = max(takeoff, rising[0] - 2) if len(rising) else takeoff
        self.end = min(self.t[-1], (rising[-1] if len(rising) else takeoff + 8) + 2)
        self.texture = self._texture(folder)

    def _texture(self, folder):
        """The same drawn ground as in the simulator."""
        sys.path.insert(0, str(ROOT / "scripts"))
        import run_crosshair_search_sitl as search
        from run_flow_station_sitl import CASES
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "ground.png"
            case = CASES[self.name]
            search.draw_ground(path, **case["ground"]) if "ground" in case else search.sim.ground_texture(path)
            image = cv2.imread(str(path))
        return cv2.resize(image, (TEXTURE, TEXTURE), interpolation=cv2.INTER_AREA)[:, :, ::-1]

    def place(self, t):
        return np.array([np.interp(t, self.t, self.p[:, k]) for k in range(3)])

    def latest(self, rows, t, missing=None):
        return next((v for at, v in reversed(rows) if at <= t), missing)

    def estimate(self, until):
        """The camera's own path, laid on the true path where vision took over (or where it began)."""
        if not len(self.flow_t):
            return np.zeros((0, 2)), np.zeros(0)
        start = self.vision or self.flow_t[0]
        shown = (self.flow_t >= start) & (self.flow_t <= min(until, self.held or self.acted or math.inf))
        if not shown.any():
            return np.zeros((0, 2)), np.zeros(0)
        first = np.flatnonzero(shown)[0]
        return self.flow[shown] - self.flow[first] + self.place(self.flow_t[first])[:2], self.flow_t[shown]


class View:
    """A camera that looks at the flight area from the side."""

    def __init__(self, flight):
        shown = flight.p[(flight.t >= flight.begin) & (flight.t <= flight.end)]
        low, high = shown.min(0), shown.max(0)
        middle = (low + high) / 2
        reach = max(3.3, float(np.linalg.norm((high - low)[:2])), 1.45 * high[2])
        self.eye = np.array([middle[0] - .55 * reach, middle[1] - 1.05 * reach, .95 * reach + .5])
        look = np.array([middle[0], middle[1], .58 * high[2]]) - self.eye
        forward = look / np.linalg.norm(look)
        right = np.cross(forward, (0, 0, 1.))
        right /= np.linalg.norm(right)
        self.r, self.f = np.stack([right, np.cross(forward, right), forward]), 1.05 * (W - SIDE)
        self.centre = np.array([(W - SIDE) / 2, H * .52])
        k = np.array([[self.f, 0, self.centre[0]], [0, self.f, self.centre[1]], [0, 0, 1]])
        per = TEXTURE / GROUND_M
        pixels = np.array([[1 / per, 0, -GROUND_M / 2], [0, -1 / per, GROUND_M / 2], [0, 0, 1]])
        self.ground = k @ np.column_stack([self.r[:, 0], self.r[:, 1], -self.r @ self.eye]) @ pixels
        rows = np.linspace(0, 1, H)[:, None, None]
        self.sky = np.broadcast_to((np.array([30, 38, 50]) * (1 - rows) + np.array([58, 68, 82]) * rows), (H, W - SIDE, 3)).astype(np.uint8).copy()
        soft = cv2.GaussianBlur(flight.texture, (0, 0), 1.1)
        # Corners behind the viewer would turn the picture inside out, so only ground in front is drawn.
        size = (W - SIDE, H)
        self.back = self.sky.copy()
        warped = cv2.warpPerspective(soft, self.ground, size, flags=cv2.INTER_AREA)
        ys, xs = np.mgrid[0:H, 0:W - SIDE]
        rays = np.stack([(xs - self.centre[0]) / self.f, (ys - self.centre[1]) / self.f, np.ones_like(xs, float)], -1) @ self.r
        away = -self.eye[2] / np.where(rays[..., 2] < -1e-6, rays[..., 2], np.nan)
        hit = self.eye[:2] + rays[..., :2] * away[..., None]
        inside = (np.abs(hit) < GROUND_M / 2 - .02).all(-1)
        # Beyond the drawn 12 m, plain grey ground with a line every 2 m, so distances stay readable.
        beyond = np.isfinite(away) & ~inside & (away < 60)
        line = (np.abs((hit + 1) % 2 - 1) < .012 * np.maximum(1, away[..., None] / 6)).any(-1)
        self.back[beyond] = 62
        self.back[beyond & line] = 78
        self.back[inside] = np.clip(warped[inside] * .82, 0, 255)

    def __call__(self, points):
        seen = (np.atleast_2d(points) - self.eye) @ self.r.T
        return [tuple(p) for p in seen[:, :2] / np.maximum(seen[:, 2:], .05) * self.f + self.centre]


CIRCLE = np.array([(math.cos(a), math.sin(a), 0) for a in np.linspace(0, 2 * math.pi, 25)[:-1]])
ARMS = np.array([(x, y, 0.) for x, y in ((.18, .18), (.18, -.18), (-.18, -.18), (-.18, .18))])


def draw_drone(pen, view, place, turn, t, flying):
    at = lambda points: view(place + np.atleast_2d(points) @ turn.T)
    for a, b in ((0, 2), (1, 3)):
        pen.line(at([ARMS[a], ARMS[b]]), fill=(20, 22, 26), width=9)
        pen.line(at([ARMS[a], ARMS[b]]), fill=(92, 100, 112), width=5)
    for i, arm in enumerate(ARMS):
        hub = arm + (0, 0, .045)
        pen.polygon(at(hub + CIRCLE * .125), fill=(200, 215, 235, 70 if flying else 25), outline=(225, 235, 245, 150))
        angle = t * (31 if i % 2 else -27) if flying else .6 * i
        blade = np.array([(math.cos(angle), math.sin(angle), 0)]) * .12
        pen.line(at(np.vstack([hub - blade, hub + blade])), fill=(245, 248, 252, 210), width=2)
    body = np.array([(.09, .05), (.09, -.05), (-.09, -.05), (-.09, .05)])
    top, low = np.column_stack([body, np.full(4, .05)]), np.column_stack([body, np.full(4, -.04)])
    for k in range(4):
        pen.polygon(at(np.vstack([low[k], low[(k + 1) % 4], top[(k + 1) % 4], top[k]])), fill=(44, 50, 60), outline=(80, 88, 100))
    pen.polygon(at(top), fill=(70, 78, 92), outline=(130, 140, 155))
    nose = at([(.09, 0, .02), (.15, 0, .02)])
    pen.line(nose, fill=RED, width=5)


def draw(flight, view, t, speed):
    image = Image.new("RGB", (W, H), PANEL)
    image.paste(Image.fromarray(view.back), (0, 0))
    pen = ImageDraw.Draw(image, "RGBA")
    place, turn = flight.place(t), rotation(flight.q[min(len(flight.q) - 1, int(np.searchsorted(flight.t, t)))])
    up = place[2] - flight.floor

    # What the camera sees, and the shadow.
    flying = up > .03 or flight.begin <= t <= flight.end - 2
    if up > .15:
        wide = math.tan(math.radians(33))
        corners = np.array([(x * .75 * wide, y * wide, -1.) for x, y in ((1, 1), (1, -1), (-1, -1), (-1, 1))]) @ turn.T
        on = place + corners * (place[2] / np.maximum(-corners[:, 2:], .2))
        shape = view(on)
        pen.polygon(shape, fill=(255, 214, 60, 26), outline=(255, 214, 60, 150))
        for corner in shape:
            pen.line([view(place)[0], corner], fill=(255, 214, 60, 45), width=1)
    pen.polygon(view(np.array([place[0], place[1], .004]) + CIRCLE * (.22 + .05 * up)), fill=(0, 0, 0, 95))
    shown = (flight.t >= flight.begin) & (flight.t <= t)
    path = flight.p[shown][::8]
    if len(path) > 1:
        pen.line(view(path), fill=(*BLUE, 210), width=3, joint="curve")
    pen.line(view(np.array([[place[0], place[1], 0], place])), fill=(255, 255, 255, 60), width=1)
    draw_drone(pen, view, place, turn, t, flying)

    # Words on the left.
    phase = flight.latest(flight.phases, t, "")
    pen.rectangle((0, 0, W - SIDE, 74), fill=(10, 13, 18, 175))
    pen.text((22, 8), TITLES.get(flight.name, flight.name), font=font(28), fill=WHITE)
    pen.text((22, 45), PHASES.get(phase, phase[:1].upper() + phase[1:]), font=font(18), fill=(*BLUE,))
    pen.text((W - SIDE - 20, 12), "SIMULATION", font=font(17), fill=YELLOW, anchor="ra")
    pen.text((W - SIDE - 20, 42), f"{speed:g}x speed    {t - flight.begin:.0f} s", font=font(16), fill=GREY, anchor="ra")
    mode = MODES.get(flight.latest(flight.modes, t, 0), "?")
    pen.rectangle((0, H - 46, W - SIDE, H), fill=(10, 13, 18, 175))
    pen.text((22, H - 36), f"Mode  {mode}", font=font(20), fill=GREEN if mode == "Alt Hold" else WHITE)
    pen.text((330, H - 36), f"Height  {max(0, up):.2f} m", font=font(20), fill=WHITE)
    note = None
    act = next((words for key, words in ACTS.items() if flight.name.endswith(key)), None)
    act_at = flight.acted - 2 if flight.acted and flight.name.startswith("lua_pi_dead") else flight.acted
    if act and act_at and act_at <= t < act_at + max(1.8, 1.8 * speed):
        note = act
    row = flight.sticks[min(len(flight.sticks) - 1, int(np.searchsorted(flight.stick_t, t)))] if len(flight.sticks) else np.array([1500] * 4)
    # A taken-over stick is only held for a moment, so its message stays up a little longer.
    recent = (flight.stick_t > t - .9 * speed) & (flight.stick_t <= t) & (flight.stick_t > flight.begin + 8)
    side = np.abs(flight.sticks[recent][:, [0, 1, 3]] - 1500.) if recent.any() else np.zeros((1, 3))
    thrust = flight.sticks[recent][:, 2] - 1500. if recent.any() else np.zeros(1)
    if side.max() > 75 or thrust.max() > 75:
        note = "The pilot moves a stick"
    if note:
        width = pen.textlength(note, font=font(26))
        x = (W - SIDE) / 2
        pen.rounded_rectangle((x - width / 2 - 22, 96, x + width / 2 + 22, 146), 10, fill=(150, 40, 36, 235))
        pen.text((x, 121), note, font=font(26), fill=WHITE, anchor="mm")

    # Right column: the drone's camera.
    x0, wide = W - SIDE + 14, SIDE - 28
    pen.text((x0, 8), "What its camera sees", font=font(16), fill=GREY)
    high = wide * 3 // 4
    index = int(np.searchsorted([a for a, _ in flight.frames], t, side="right")) - 1
    if index >= 0 and t - flight.frames[index][0] < .5:
        photo = Image.open(flight.data / flight.frames[index][1]).convert("RGB").resize((wide, high), Image.BILINEAR)
        image.paste(photo, (x0, 34))
    else:
        pen.rectangle((x0, 34, x0 + wide, 34 + high), fill=(8, 10, 13))
        pen.text((x0 + wide / 2, 34 + high / 2), "Recording ended with the mission", font=font(16), fill=GREY, anchor="mm")

    # Right column: the map.
    top, size = 34 + high + 34, 300
    left = x0 + (wide - size) // 2
    pen.text((x0, top - 26), "From above", font=font(16), fill=GREY)
    pen.text((x0 + 104, top - 26), "true", font=font(16), fill=BLUE)
    pen.text((x0 + 144, top - 26), "camera", font=font(16), fill=ORANGE)
    middle, span = flight.map_middle, flight.map_span
    pen.rectangle((left, top, left + size, top + size), fill=(8, 10, 13))
    to = lambda en: (left + size / 2 + (en[0] - middle[0]) * size / span, top + size / 2 - (en[1] - middle[1]) * size / span)
    grid = .5 if span < 5 else 1.
    for k in range(-20, 21):
        x, y = to((k * grid, k * grid))
        if left < x < left + size:
            pen.line((x, top, x, top + size), fill=(34, 40, 48))
        if top < y < top + size:
            pen.line((left, y, left + size, y), fill=(34, 40, 48))
    if flight.cross:
        x, y = to(flight.cross)
        pen.line((x - 8, y, x + 8, y), fill=WHITE, width=2)
        pen.line((x, y - 8, x, y + 8), fill=WHITE, width=2)
    if flight.found and t >= flight.found[0]:
        x, y = to(flight.estimate_offset + np.array(flight.found[1])[::-1])
        pen.ellipse((x - 13, y - 13, x + 13, y + 13), outline=YELLOW, width=3)
    if len(path) > 1:
        pen.line([to(p) for p in path], fill=BLUE, width=3)
    guess, when = flight.estimate(t)
    if len(guess) > 1:
        pen.line([to(p) for p in guess[::3]], fill=ORANGE, width=2)
    x, y = to(place)
    pen.ellipse((x - 5, y - 5, x + 5, y + 5), fill=WHITE)
    pen.text((left + 6, top + size - 22), f"Squares {grid:g} m", font=font(13), fill=GREY)

    # Right column: numbers and sticks.
    line = top + size + 8
    if flight.vision and t >= flight.vision and len(guess):
        off = float(np.linalg.norm(guess[-1] - flight.place(when[-1])[:2]))
        live = t <= (flight.held or flight.acted or math.inf)
        pen.text((x0, line), f"Camera is off by {100 * off:.0f} cm" if live else "Vision has ended", font=font(18), fill=ORANGE if live else GREY)
        used = sum(e["done_s"] <= t for e in flight.slam)
        if flight.slam:
            pen.text((x0 + wide, line + 1), f"SLAM photos {used}", font=font(15), fill=GREY, anchor="ra")
    for k, (pair, x) in enumerate((((3, 2), x0 + 288), ((0, 1), x0 + 332))):
        y, half = H - 26, 17
        pen.rectangle((x - half, y - half, x + half, y + half), outline=(70, 78, 90), width=1)
        dx, dy = (row[pair[0]] - 1500) / 500 * half, (row[pair[1]] - 1500) / 500 * half * (-1 if pair[1] == 2 else 1)
        pen.ellipse((x + dx - 5, y + dy - 5, x + dx + 5, y + dy + 5), fill=RED if note and "stick" in note else WHITE)
    pen.text((x0, H - 36), "Transmitter sticks", font=font(16), fill=GREY)
    return np.asarray(image)[:, :, ::-1]


def prepare(folder):
    flight = Flight(folder)
    shown = flight.p[(flight.t >= flight.begin) & (flight.t <= flight.end), :2]
    points = np.vstack([shown, [flight.cross]] if flight.cross else [shown])
    flight.map_middle = (points.min(0) + points.max(0)) / 2
    flight.map_span = max(2.5, 1.25 * float((points.max(0) - points.min(0)).max()))
    flight.estimate_offset = np.zeros(2)
    if flight.vision and len(flight.flow_t):
        first = min(len(flight.flow_t) - 1, int(np.searchsorted(flight.flow_t, flight.vision)))
        flight.estimate_offset = flight.place(flight.flow_t[first])[:2] - flight.flow[first]
    return flight, View(flight)


def writer(path):
    out = cv2.VideoWriter(str(path), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, H))
    if not out.isOpened():
        raise SystemExit("This computer can't write H.264 videos through Windows Media Foundation.")
    return out


REEL = ("hold", "slam_hold", "search", "search_map_all", "search_none", "slam_dies", "laptop_gone", "pilot", "landing", "every_mode", "lua_pi_dead_hold", "square")


def render(folder, path, speed=2., out=None):
    cv2.setNumThreads(1)
    flight, view = prepare(folder)
    joined, out = out is not None, out or writer(path)
    times = np.arange(flight.begin, flight.end, speed / FPS)
    for t in times:
        out.write(draw(flight, view, float(t), speed))
    last = draw(flight, view, float(times[-1]), speed)
    for _ in range(FPS):
        out.write(last)
    if joined:
        return
    out.release()
    return f"{folder.name}: {len(times) / FPS + 1:.0f} s, {path.stat().st_size / 1e6:.1f} MB"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("flights", type=Path)
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--speed", type=float, default=2.)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--reel", action="store_true", help="one video with a few flights after each other")
    parser.add_argument("--picture", type=float, help="only save one picture, this many seconds after the start")
    args = parser.parse_args()
    folders = [args.flights / c for c in args.cases] or sorted(p for p in args.flights.iterdir() if (p / "truth.jsonl").is_file() and any(p.glob("datasets/*/flow.jsonl")))
    output = args.output or ROOT / "output" / f"flight_videos_{args.flights.name[-15:]}"
    output.mkdir(parents=True, exist_ok=True)
    if args.picture is not None:
        for folder in folders:
            flight, view = prepare(folder)
            cv2.imwrite(str(output / f"{folder.name}_{args.picture:g}.png"), draw(flight, view, flight.begin + args.picture, args.speed))
        return
    if args.reel:
        path = output / "reel.mp4"
        out = writer(path)
        for name in args.cases or REEL:
            render(args.flights / name, path, args.speed, out)
        out.release()
        print(path)
        return
    with ProcessPoolExecutor(args.jobs) as pool:
        for job in [pool.submit(render, f, output / f"{f.name}.mp4", args.speed) for f in folders]:
            print(job.result(), flush=True)
    print(output)


if __name__ == "__main__":
    main()
