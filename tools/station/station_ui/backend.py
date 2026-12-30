"""Talks to the Pi over SSH, or plays a made-up flight for the demo."""
import base64
import json
import math
from pathlib import Path, PurePosixPath
from queue import Empty, Queue
import shlex
import threading
import time

import cv2
import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from localnav import flight_modes
from x500_gcs_transport import StationLink


class PiLink(StationLink):
    """The existing Ground Station link, starting the new Pi program."""

    def command(self, arguments):
        command = " ".join(shlex.quote(str(part)) for part in
                           (self.root / ".venv/bin/python", "-u", self.staging / "tools/station/flow_station_agent.py", *arguments))
        return f"cd {shlex.quote(str(self.root))} && {command}"


class Backend(QObject):
    event = Signal(dict)
    opened = Signal()
    closed = Signal(str)
    trust = Signal(dict)
    sessions = Signal(list)
    copied = Signal(str)

    demo = False

    def __init__(self, payload, state_dir):
        super().__init__()
        self.payload, self.state_dir = Path(payload), Path(state_dir)
        self.link, self.commands, self.running = None, Queue(), False

    def open(self, host, user, project, key, password=None):
        if self.running:
            return
        self.running, self.commands = True, Queue()
        threading.Thread(target=self._run, args=(host, user, project, key, password), daemon=True).start()

    def _ask(self, host, algorithm, fingerprint):
        answer = Queue()
        self.trust.emit(dict(host=host, algorithm=algorithm, fingerprint=fingerprint, answer=answer))
        try:
            return answer.get(timeout=90)
        except Empty:
            return False

    def _run(self, host, user, project, key, password):
        reason = ""
        try:
            self.link = PiLink(self.payload, self.state_dir, self._ask)
            self.link.connect(host, user, project, key, password)
            self.opened.emit()
            code = self.link.run([], self.event.emit, self.commands)
            reason = "" if code in (0, -1) else "The Pi program stopped. See Logs."
        except Exception as error:
            reason = str(error) or type(error).__name__
        finally:
            if self.link:
                self.link.close()
            self.running = False
            self.closed.emit(reason)

    def send(self, action, **fields):
        self.commands.put(json.dumps(dict(do=action, **fields), ensure_ascii=True))

    def close(self):
        if self.link:
            self.link.close()

    def _background(self, work, done):
        def run():
            try:
                done.emit(work())
            except Exception as error:
                self.event.emit(dict(kind="error", text=str(error) or type(error).__name__))
        threading.Thread(target=run, daemon=True).start()

    def list_sessions(self):
        self._background(self.link.list_sessions, self.sessions)

    def copy_session(self, kind, name, folder):
        note = lambda file: None
        self._background(lambda: str(self.link.download(kind, name, Path(folder), note)), self.copied)


# Example settings for the demo, not read from any drone.
DEMO_SETTINGS = dict(ATC_ANGLE_MAX=30, PILOT_SPD_UP=2.5, PILOT_SPD_DN=0, PILOT_Y_RATE=202.5, LOIT_SPEED_MS=12.5, LOIT_BRK_ACC_M=2.5,
    LOIT_BRK_DELAY=1, PHLD_BRK_ANGLE=30, WP_SPD=10, WP_SPD_UP=2.5, WP_SPD_DN=1.5, RTL_ALT_M=15, RTL_SPEED_MS=0, RTL_LOIT_TIME=5000,
    SRTL_ACCURACY=2, LAND_SPD_MS=.5, LAND_ALT_LOW_M=10, CIRCLE_RADIUS_M=10, CIRCLE_RATE=20, FLTMODE1=0, FLTMODE2=0, FLTMODE3=0,
    FLTMODE4=2, FLTMODE5=0, FLTMODE6=5, FLTMODE_CH=5, RC7_OPTION=31, RC8_OPTION=4)


class DemoBackend(QObject):
    """No Pi, camera or drone. Every value here is invented so the app can be explored."""
    event = Signal(dict)
    opened = Signal()
    closed = Signal(str)
    trust = Signal(dict)
    sessions = Signal(list)
    copied = Signal(str)

    demo = True

    def __init__(self):
        super().__init__()
        rng = np.random.default_rng(3)
        ground = np.full((1600, 1600), 118, np.float32)
        for cells, strength in ((20, 18), (120, 14), (800, 14)):
            ground += cv2.resize(rng.normal(0, strength, (cells, cells)).astype(np.float32), (1600, 1600), interpolation=cv2.INTER_CUBIC)
        for x, y in rng.integers(0, 1600, (5000, 2)):
            cv2.circle(ground, (int(x), int(y)), int(rng.integers(1, 5)), float(rng.integers(45, 215)), -1, cv2.LINE_AA)
        self.ground = np.clip(ground, 0, 255).astype(np.uint8)
        self.settings, self.camera, self.fc, self.vision, self.mode = dict(lens_position=.67), False, False, False, "ALTHOLD"
        self.plan = self.token = None
        self.values = {n: DEMO_SETTINGS.get(n, 0.) for n in flight_modes.READ}
        self.phase, self.since, self.height, self.north, self.east, self.wander = None, 0., .2, 0., 0., (0., 0.)
        self.recording, self.sequence, self.timer = None, 0, QTimer(self)
        self.timer.timeout.connect(self.tick)

    def open(self, *_):
        self.timer.start(100)
        self.opened.emit()
        self.event.emit(dict(kind="ready", devices=["demo-Pixhawk6X"], calibration=False))

    def close(self):
        self.timer.stop()
        self.closed.emit("")

    def emit_state(self):
        self.event.emit(dict(kind="state", camera=self.camera, vision=self.vision, fc=self.fc, recording=self.recording is not None,
                             mission=self.plan is not None, phase=self.phase, camera_settings=self.settings if self.camera else None))

    def send(self, action, **f):
        if action == "camera":
            self.camera, self.vision = f["on"], False
            self.settings.update(f.get("settings") or {})
        elif action == "tune":
            self.settings.update(f["settings"])
        elif action == "autofocus":
            self.settings["lens_position"] = .67
            self.event.emit(dict(kind="focus", ok=True, lens_position=.67))
        elif action == "fc":
            self.fc = bool(f.get("device"))
        elif action == "mode":
            self.mode = f["name"]
        elif action == "mode_settings":
            self.event.emit(dict(kind="mode_settings", values=dict(self.values)))
        elif action == "save_mode_settings":
            before = {n: self.values[n] for n in f["changes"]}
            self.values.update(f["changes"])
            self.event.emit(dict(kind="mode_settings", values=dict(self.values)))
            self.event.emit(dict(kind="mode_saved", saved=f["changes"], before=before, failure=None, backup="demo.json"))
        elif action == "vision":
            self.vision, self.recording = f["on"], time.monotonic() if f["on"] and f.get("record") else None
        elif action == "prepare":
            self.plan, self.recording = f["plan"], time.monotonic()
            self.vision = self.camera
            self.enter("preflight")
        elif action == "go" and self.phase == "confirm":
            self.mode = "GUIDED"
            self.enter("takeoff")
        elif action in ("cancel", "land") and self.plan:
            self.finish("Launch cancelled.") if self.phase in ("preflight", "confirm") else self.enter("landing")
        self.emit_state()

    def enter(self, phase):
        self.phase, self.since = phase, time.monotonic()
        self.event.emit(dict(kind="phase", name=phase))
        if phase == "confirm":
            self.event.emit(dict(kind="confirm", token="demo", plan=self.plan, seconds=60))

    def finish(self, error=None):
        self.event.emit(dict(kind="finished", landed=error is None, error=error, problem=None, held_s=None, folder="demo"))
        self.plan = self.phase = self.recording = None
        self.vision = False
        self.emit_state()

    def fly(self):
        passed, plan = time.monotonic() - self.since, self.plan
        hold = plan["pattern"] == "flow_hold"
        if self.phase == "preflight" and passed > 2:
            self.enter("confirm")
        elif self.phase == "takeoff":
            self.height = min(plan["height_m"], .2 + .7 * passed)
            if passed > 3.5:
                self.enter("hover on GPS" if plan["pattern"] == "hover" else "leg 1")
        elif self.phase == "leg 1":
            self.north = min(plan["distance_m"], .45 * passed)
            if self.north >= plan["distance_m"] and passed > plan["distance_m"] / .45 + 1:
                self.enter("comparing vision with GPS" if hold else "leg 2")
        elif self.phase == "leg 2":
            self.north = max(0., plan["distance_m"] - .45 * passed)
            if self.north <= 0:
                self.enter("landing")
        elif self.phase == "comparing vision with GPS" and passed > 5:
            self.enter("holding on vision")
        elif self.phase in ("holding on vision", "hover on GPS") and passed > plan["hold_s"]:
            self.enter("landing")
        elif self.phase == "landing":
            self.height = max(.2, self.height - .05)
            if self.height <= .2:
                self.finish()

    def tick(self):
        now = time.monotonic()
        if self.plan:
            self.fly()
        flying = self.height > .25
        self.wander = (.03 * math.sin(now * .9), .04 * math.sin(now * .6 + 1)) if flying else (0., 0.)
        north, east = self.north + self.wander[0], self.east + self.wander[1]
        self.sequence += 1
        values = dict(phase=self.phase, temp_c=52.4, free_mb=83000, camera_error=None,
                      recording_s=round(now - self.recording) if self.recording else None)
        if self.fc:
            values.update(heartbeat_age_s=.3, mode=self.mode, armed=flying or self.phase in ("takeoff", "landing"), gps_fix=3, sats=16,
                hdop=.8, ekf_ok=True, prearm=True, home=True, rc_ok=True, switch=4, altitude=round(self.height - .2, 2), range=round(self.height, 2),
                speed=.45 if self.phase in ("leg 1", "leg 2") else .02, climb=.7 if self.phase == "takeoff" else 0., north=north, east=east,
                roll=1.6 * math.sin(now), pitch=1.2 * math.sin(now * .8) - (3 if self.phase == "leg 1" else 0), yaw=(34 + math.sin(now * .3)) % 360,
                battery_v=16.1, battery_pct=78)
        if self.vision:
            good = self.height > .3 or not self.fc
            values["vision"] = dict(state="tracking" if good else "waiting", reason="keyframe" if good else "too_low", rate_hz=20,
                sending=self.phase in ("comparing vision with GPS", "holding on vision"), delay_ms=52, skipped=0, speed=.02, sigma=.02,
                north=north + .015 * math.sin(now * 2) if good else None, east=east + .012 * math.cos(now * 2) if good else None, quality=100, resets=0)
        self.event.emit(dict(kind="telemetry", **values))
        if self.camera:
            self.event.emit(dict(kind="frame", **self.picture(north, east)))

    def picture(self, north, east):
        size = int(420 + 170 * self.height)
        x, y = int(700 + 100 * east), int(800 - 100 * north)
        crop = self.ground[max(0, y - size * 9 // 32):y + size * 9 // 32, x - size // 2:x + size // 2]
        image = cv2.resize(crop, (640, 360))
        lens, exposure = self.settings.get("lens_position") or 0., self.settings.get("exposure_us")
        blur = abs(lens - .67) * 2.4
        if blur > .15:
            image = cv2.GaussianBlur(image, (0, 0), blur)
        if exposure:
            image = np.clip(image * (exposure * (self.settings.get("gain") or 1) / 2500) ** .6, 0, 255).astype(np.uint8)
        points = cv2.goodFeaturesToTrack(image, 350, .01, 10)
        counts = np.bincount(image.ravel() >> 3, minlength=32) / image.size
        return dict(jpeg=base64.b64encode(cv2.imencode(".jpg", image)[1]).decode(), sequence=self.sequence,
                    sharpness=float(cv2.Laplacian(image, cv2.CV_64F).var()), points=0 if points is None else len(points),
                    brightness=float(image.mean()), dark_pct=100 * float(counts[0]), bright_pct=100 * float(counts[-1]),
                    histogram=counts.tolist(), exposure_us=exposure or 3200, gain=self.settings.get("gain") or 1., lens_position=lens)

    def list_sessions(self):
        self.sessions.emit([("datasets", "20261228_101500_000000"), ("datasets", "20261228_094210_000000")])

    def copy_session(self, *_):
        self.event.emit(dict(kind="error", text="The demo has no recordings to copy."))
