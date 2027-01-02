"""Talks to the Pi over SSH, or plays a made-up flight for the demo."""
import asyncio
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

from localnav import flight_modes, gimbal, quick_check
from localnav.crosshair_search import CrosshairSearch, lanes
from localnav.flow_hold import route_path
from localnav.flow_pipeline import PipelineConfig
from localnav.station_map import StationMap
from x500_gcs_transport import StationLink

from .video import make_video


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

        def copy():
            path = self.link.download(kind, name, Path(folder), note)
            try:
                make_video(path)
            except Exception as error:         # The pictures are there, so this is no reason to fail.
                self.event.emit(dict(kind="log", text=f"No video was made: {error}"))
            return str(path)
        self._background(copy, self.copied)


# Example settings for the demo, not read from any drone.
DEMO_SETTINGS = dict(ATC_ANGLE_MAX=30, PILOT_SPD_UP=2.5, PILOT_SPD_DN=0, PILOT_Y_RATE=202.5, LOIT_SPEED_MS=12.5, LOIT_BRK_ACC_M=2.5,
    LOIT_BRK_DELAY=1, PHLD_BRK_ANGLE=30, WP_SPD=10, WP_SPD_UP=2.5, WP_SPD_DN=1.5, RTL_ALT_M=15, RTL_SPEED_MS=0, RTL_LOIT_TIME=5000,
    SRTL_ACCURACY=2, LAND_SPD_MS=.5, LAND_ALT_LOW_M=10, CIRCLE_RADIUS_M=10, CIRCLE_RATE=20, FLTMODE1=0, FLTMODE2=0, FLTMODE3=0,
    FLTMODE4=2, FLTMODE5=0, FLTMODE6=5, FLTMODE_CH=5, RC7_OPTION=31, RC8_OPTION=4)


def demo_report(name):
    """An invented flight, to show the page."""
    t = np.linspace(0, 80, 300)
    north = np.clip((t - 10) * .3, 0, 2) + .06 * np.sin(t * .7)
    east = .08 * np.sin(t * .4) + .05 * np.cos(t * .9)
    seen = np.column_stack([north + .0025 * t * np.sin(t * .13), east + .002 * t])
    apart = np.hypot(seen[:, 0] - north, seen[:, 1] - east)
    return dict(folder=name, flew=True, simulated=True, seconds=80., max_height_m=1.5, distance_m=5.1,
                gps_path=np.column_stack([north, east]).tolist(), vision_path=seen.tolist(), apart=np.column_stack([t, apart]).tolist(),
                rows=[dict(name="Mission", value="Landed by itself", ok=True), dict(name="Held on vision", value="60 s", ok=None),
                      dict(name="Vision gave a position", value="98% of pictures", ok=True),
                      dict(name="Vision against GPS", value=f"{np.median(apart):.2f} m typical, {np.percentile(apart, 95):.2f} m at 95%", ok=True),
                      dict(name="Moved during the vision hold", value="0.14 m at most, by GPS", ok=True),
                      dict(name="Height sensor worked", value="100% of the time, longest gap 0.1 s", ok=True),
                      dict(name="Battery", value="16.4 V at the start, 15.2 V at the lowest", ok=None), dict(name="GPS satellites", value="14–17", ok=True)],
                warnings=["Example: 31 s: EKF3 IMU0 ground mag anomaly, yaw re-aligned"])


def demo_check(demo):
    rows = [*quick_check.pi_rows(52.4, 83e9, 0), *quick_check.camera_rows(dict(error=None, rate_hz=20., wanted_hz=20., points=312, brightness=120., lens_position=demo.settings.get("lens_position"),
                                                                             calibrated=False) if demo.camera else None)]
    row, good = quick_check.row, lambda group, *pairs: [quick_check.row(group, name, "good", detail) for name, detail in pairs]
    if not demo.fc:
        rows.append(row("Pixhawk", "Connection", "bad", "Not connected", "Plug in its USB cable and connect it on Setup."))
        return dict(rows=rows, counts={k: sum(r["level"] == k for r in rows) for k in ("good", "warn", "bad", "none")}, seconds=1.5, settings_read=0, changed=None, good_saved=None)
    rows += [*good("Pixhawk", ("Connection", "Longest gap 41 ms"), ("Firmware", quick_check.FIRMWARE), ("Flight mode", demo.mode)),
             *good("Sensors", *((name, "Working") for name, _ in quick_check.SENSORS), ("Height sensor", "0.21 m")),
             *good("Pixhawk's own checks", ("Ready to arm", "Passed")), *good("At rest", ("Level", "0.8° from level"), ("Angles steady", "Moved 0.2°"), ("Height steady", "Moved 6 cm"), ("Position steady", "Moved 9 cm")),
             *good("GPS", ("Reception", "16 satellites, spread 0.8"), ("Position estimate", "Ready")),
             *good("Transmitter", ("Signal", "Connected"), ("Calibration", "Every stick"), ("Sticks at rest", "Yes"), ("Mode switch", "Alt Hold, Loiter, Guided")),
             *good("Settings", ("Frame and GPS", "Right"), ("Checks before arming", "All on"), ("Lost transmitter", "Handled"), ("Lost position", "Handled"), ("Sensor calibrations", "Done"),
                   ("Flying on vision", "Set up"), ("Stick takeover on the Pixhawk", "Running")),
             row("Settings", "Same as your saved good state", "warn", "2 differ", "Look at the list. If you meant these changes, save the new state as good after a good flight.")]
    return dict(rows=rows, counts={k: sum(r["level"] == k for r in rows) for k in ("good", "warn", "bad", "none")}, seconds=6.2, settings_read=1412,
                changed=[("ATC_ANGLE_MAX", 30., 20.), ("WP_SPD", 5., 2.)], good_saved="2026-12-28 10:15")


def demo_setup(demo):
    if demo.updated:
        groups = dict(safety=[], script=[], vision=[("VISO_TYPE", 0., 1, "Position from the camera"), ("EK3_SRC2_POSXY", 0., 6, "Position from the camera")])
    else:
        groups = dict(safety=[("FS_EKF_ACTION", 0., 1, "Land if the position is lost")], script=[("SCR_ENABLE", 0., 1, "Lets the Pixhawk run scripts")],
                      vision=[("VISO_TYPE", 0., 1, "Position from the camera"), ("EK3_SRC2_POSXY", 0., 6, "Position from the camera")])
    return dict(token="demo", board="Pixhawk6X", rescue=False, settings_read=1412, groups=groups, script=dict(now=2. if demo.updated else None, to=2),
                firmware=dict(now=quick_check.FIRMWARE if demo.updated else "4.7.2", to=quick_check.FIRMWARE, needed=not demo.updated, problem=None))


class DemoBackend(QObject):
    """No Pi, camera or drone. Every value here is invented so the app can be explored."""
    event = Signal(dict)
    opened = Signal()
    closed = Signal(str)
    trust = Signal(dict)
    sessions = Signal(list)
    copied = Signal(str)

    demo, slam = True, False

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
        self.gimbal = dict.fromkeys(gimbal.READ, 0.) | {f"SERVO{i}_FUNCTION": 32. + i for i in range(1, 5)}
        self.values = {n: DEMO_SETTINGS.get(n, 0.) for n in flight_modes.READ}
        self.phase, self.since, self.height, self.north, self.east, self.wander = None, 0., .2, 0., 0., (0., 0.)
        self.recording, self.sequence, self.timer = None, 0, QTimer(self)
        self.map, self.map_way, self.board = None, 0., None
        self.hands, self.lanes, self.place = None, [], None
        self.updating, self.updated = None, False
        self.debug, self.motor = None, None
        self.timer.timeout.connect(self.tick)

    def open(self, *_):
        self.timer.start(100)
        self.opened.emit()
        self.event.emit(dict(kind="ready", devices=["demo-Pixhawk6X"], calibration=False))

    def close(self):
        self.timer.stop()
        self.stop_map()
        self.closed.emit("")

    def emit_state(self):
        self.event.emit(dict(kind="state", camera=self.camera, vision=self.vision, fc=self.fc, map=self.map is not None, calibrating=self.board is not None, recording=self.recording is not None,
                             mission=self.plan is not None, motor=self.motor is not None, phase=self.phase, camera_settings=self.settings if self.camera else None))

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
        elif action in ("gimbal", "gimbal_setup", "gimbal_turn"):
            if action == "gimbal_setup":
                self.gimbal |= gimbal.first_settings(self.gimbal, f["roll"], f["pitch"])
            elif action == "gimbal_turn":
                self.gimbal |= gimbal.turn(self.gimbal, f["axis"], f["middle"], f["per_degree"], f["reverse"])
            self.event.emit(dict(kind="gimbal", **gimbal.look(self.gimbal)))
        elif action == "vision":
            self.slam = bool((f.get("config") or {}).get("slam"))
            if self.recording and not f["on"]:
                self.event.emit(dict(kind="recorded", folder="20270102_120000", summary=dict(frames=round(30 * (time.monotonic() - self.recording)))))
            self.vision, self.recording = f["on"], time.monotonic() if f["on"] and f.get("record") else None
        elif action == "map":
            self.stop_map()
            if f["on"]:      # The real map code, run on the made-up ground.
                self.map = StationMap(lambda kind, **v: self.event.emit(dict(kind=kind, **v)), PipelineConfig(hfov_deg=66.), metric=False, height_m=f["height_m"])
        elif action == "save_map":
            self.event.emit(dict(kind="error", text="The demo saves no maps."))
        elif action == "calibrate":
            self.board = 0 if f["on"] else None
        elif action == "finish_calibration":
            self.board = None
            self.event.emit(dict(kind="calibrated", passed=True, pictures=16, checks=[
                dict(name="Corners fit the lens", ok=True, detail="0.31 px, needs under 0.7"),
                dict(name="Two halves of the pictures agree", ok=True, detail="0.2% apart, needs under 1%"),
                dict(name="View angle fits this lens", ok=True, detail="65.7°, expected about 66°")]))
        elif action == "save_calibration":
            self.event.emit(dict(kind="calibration_saved", kept=None))
        elif action == "check":
            QTimer.singleShot(1500, self, lambda: self.event.emit(dict(kind="check", **demo_check(self))))
        elif action == "setup_look":
            QTimer.singleShot(1200, self, lambda: self.event.emit(dict(kind="setup_plan", **demo_setup(self))))
        elif action == "setup_go":
            self.updating = dict(f, at=time.monotonic())
        elif action == "devices":
            self.event.emit(dict(kind="ready", devices=["demo-Pixhawk6X"], calibration=False))
        elif action == "bench_settings":
            self.hands = None
            self.event.emit(dict(kind="bench_settings", values=dict(self.values)))
        elif action == "debug":
            self.debug = time.monotonic() if f["on"] else None
        elif action == "motor":
            self.motor = dict(motor=f["motor"], arm=f["arm"], at=time.monotonic(), stage="checking" if f["arm"] else "turning")
            self.event.emit(dict(kind="motor", stage=self.motor["stage"]))
        elif action == "motor_go" and self.motor:
            self.motor.update(stage="turning", at=time.monotonic())
            self.event.emit(dict(kind="motor", stage="turning"))
        elif action == "motor_stop" and self.motor:
            self.end_motor("Stopped.")
        elif action == "save_good":
            self.event.emit(dict(kind="good_saved", settings=1412))
        elif action == "hands_on":
            self.hands = 0 if f["on"] else None
        elif action == "report":
            self.event.emit(dict(kind="report", **demo_report(f["name"])))
        elif action == "prepare":
            self.stop_map()
            self.slam = f["plan"]["pattern"] == "search" or bool((f.get("config") or {}).get("slam"))
            self.plan, self.recording = f["plan"] | dict(slam=self.slam), time.monotonic()
            self.vision, self.lanes, self.place = self.camera, [], None
            self.north = self.east = 0.
            self.enter("preflight")
        elif action == "go" and self.phase == "confirm":
            self.mode = "GUIDED"
            self.enter("takeoff")
        elif action in ("cancel", "land") and self.plan:
            self.finish("Launch cancelled.") if self.phase in ("preflight", "confirm") else self.enter("landing")
        self.emit_state()

    def stop_map(self):
        if self.map:
            self.map.close()
        self.map, self.map_way = None, 0.

    def end_motor(self, error=None):
        motor, self.motor = self.motor, None
        self.event.emit(dict(kind="motor", stage="done", motor=motor["motor"], arm=motor["arm"], still_armed=False, motors_idled=4, error=error))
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
        if error is None:
            self.event.emit(dict(kind="report", **demo_report("demo")))
        self.emit_state()

    def fly(self):
        passed, plan = time.monotonic() - self.since, self.plan
        hold = plan["pattern"] == "flow_hold"
        if self.phase == "preflight" and passed > 2:
            self.enter("confirm")
        elif self.phase == "takeoff":
            self.height = min(plan["height_m"], .2 + .7 * passed)
            if passed > 3.5:
                self.enter({"hover": "hover on GPS", "search": "comparing vision with GPS", "flow_line": "comparing vision with GPS",
                            "flow_square": "comparing vision with GPS"}.get(plan["pattern"], "leg 1"))
        elif self.phase == "leg 1":
            self.north = min(plan["distance_m"], .45 * passed)
            if self.north >= plan["distance_m"] and passed > plan["distance_m"] / .45 + 1:
                self.enter("comparing vision with GPS" if hold else "leg 2")
        elif self.phase == "leg 2":
            self.north = max(0., plan["distance_m"] - .45 * passed)
            if self.north <= 0:
                self.enter("landing")
        elif self.phase == "comparing vision with GPS" and plan["pattern"] == "search" and passed > 3:
            self.lanes = lanes(plan["side_m"], plan["height_m"], 66.)
            self.search = CrosshairSearch(self.lanes, over_s=plan["hold_s"], map_all=plan["map_all"], on_state=self.found)
            self.search_at = time.monotonic()
            self.enter("searching on vision")
            self.found("SEARCHING", None)
        elif self.phase in ("searching on vision", "flying to the crosshair", "hovering over the crosshair"):
            hidden = np.array([.2, .27]) * plan["side_m"]
            self.north, self.east = self.search.path(time.monotonic() - self.search_at)
            if math.dist((self.north, self.east), hidden) < .7:
                self.search.seen(hidden)
            if self.search.finished:
                self.enter("landing")
        elif self.phase == "comparing vision with GPS" and passed > 5 and plan["pattern"] in ("flow_line", "flow_square"):
            d = plan["distance_m"]
            self.route = route_path([(0, 0), (d, 0)] + ([(d, d), (0, d), (0, 0)] if plan["pattern"] == "flow_square" else []), .5, 3.)
            self.enter("flying on vision")
        elif self.phase == "flying on vision":
            self.north, self.east = self.route[0](passed)
            if passed > self.route[1] + plan["hold_s"]:
                self.enter("landing")
        elif self.phase == "comparing vision with GPS" and passed > 5:
            self.enter("holding on vision")
        elif self.phase in ("holding on vision", "hover on GPS") and passed > plan["hold_s"]:
            self.enter("landing")
        elif self.phase == "landing":
            self.height = max(.2, self.height - .05)
            if self.height <= .2:
                self.finish()

    def found(self, state, place):
        if place is not None:
            self.place = [float(v) for v in place]
        self.event.emit(dict(kind="search", state=state, place=self.place, route=self.lanes))
        words = dict(GOING="flying to the crosshair", OVER="hovering over the crosshair")
        if state in words:
            self.enter(words[state])

    def tick(self):
        now = time.monotonic()
        if self.plan:
            self.fly()
        flying = self.height > .25
        self.wander = (.03 * math.sin(now * .9), .04 * math.sin(now * .6 + 1)) if flying else (0., 0.)
        north, east = self.north + self.wander[0], self.east + self.wander[1]
        if self.map:                 # Walk a loop, so there is something to map.
            self.map_way += .05
            north, east = 1.6 * math.sin(self.map_way), 1.6 - 1.6 * math.cos(self.map_way)
        if self.board is not None:
            self.board = min(self.board + 1, 160)
            done = self.board // 10
            cells = [[int(y * 6 + x < done * 1.6) for x in range(6)] for y in range(4)]
            x, y = .1 + .5 * (done % 4) / 3, .1 + .4 * (done // 4 % 3) / 2
            self.event.emit(dict(kind="calibration", words="That's enough. Press Finish." if done >= 16 else "Taken. Now bring the board into the bottom right of the picture.",
                seen=True, photos=done, enough=16, cells=cells, tilted=6, ready=done >= 16, outline=[[x, y], [x + .3, y], [x + .3, y + .4], [x, y + .4]]))
        if self.debug:
            seconds = round(now - self.debug)
            locked, row = seconds > 6, quick_check.row
            tell = lambda name, ok, yes, no, fix: row("Before arming", name, "good" if ok else "bad", yes if ok else no, fix)
            self.event.emit(dict(kind="debug", ready=locked and self.mode == "GUIDED", gps=dict(locked=locked, has_fix=locked, fix="3D" if locked else "No satellites fixed", satellites=min(16, 2 * seconds), spread=.8 if locked else 9.9, limit=1.4,
                accuracy_m=1.2 if locked else None, locked_after_s=7 if locked else None, losses=0), rows=[
                tell("Guided mode", self.mode == "GUIDED", "GUIDED", self.mode, "Flip the transmitter's switch to Guided, or use Set mode on the Fly page."),
                tell("GPS lock", locked, "3D", "No satellites fixed", "Go outside, with open sky, and wait a few minutes."), tell("Position estimate", locked, "Ready", "Not ready", "Missing: position. It needs GPS lock."),
                tell("Pixhawk's own checks", locked, "Passed", "Not passed", "GPS 1: Bad fix"), tell("Throttle down", True, "Yes", "", ""),
                row("Before arming", "Battery", "warn", "Not measured", "The Pixhawk has no battery monitor set up. Measure it yourself before every flight."),
                row("Before arming", "Losing the transmitter is noticed", "warn", "Not tried", "With the propellers off, switch the transmitter off for a few seconds.")]))
        if self.motor and now - self.motor["at"] > 2:
            if self.motor["stage"] == "checking":
                self.motor["stage"] = "ready"
                self.event.emit(dict(kind="motor", stage="ready", token="demo", seconds=60))
            elif self.motor["stage"] == "turning":
                self.end_motor()
        if self.updating:
            passed = now - self.updating["at"]
            steps = [("Reading every setting", 1, None)] + [("Erasing", 2, None), ("Writing", 6, "share"), ("Starting the new firmware", 2, None)] * bool(self.updating["firmware"]) + [("Restarting the Pixhawk", 2, None)]
            for words, seconds, share in steps:
                if passed < seconds:
                    self.event.emit(dict(kind="setup", words=words, share=share and passed / seconds))
                    break
                passed -= seconds
            else:
                self.updating, self.updated = None, True
                self.event.emit(dict(kind="setup_done", ok=True, text=None, done=["Demo: nothing was really updated."]))
        if self.hands is not None:
            self.hands += 1
            names = ("Right stick, left and right", "Right stick, up and down", "Left stick, up and down", "Left stick, left and right", "Mode switch, all three positions",
                     "Tilt it to the right", "Tilt its nose down", "Turn it to the right, kept level", "Lift it by half a metre")
            done = self.hands // 12
            self.event.emit(dict(kind="hands_on", finished=done >= len(names), rows=[dict(name=n, ok=i < done, detail="+42%, move it to both ends" if i < 4 else "Waiting") for i, n in enumerate(names)]))
            self.hands = None if done >= len(names) else self.hands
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
                sending=self.phase in ("comparing vision with GPS", "holding on vision", "flying on vision", "searching on vision", "flying to the crosshair", "hovering over the crosshair"), delay_ms=52, skipped=0, speed=.02, sigma=.02,
                north=north + .015 * math.sin(now * 2) if good else None, east=east + .012 * math.cos(now * 2) if good else None, quality=100, resets=0)
            if self.slam:
                values["vision"]["slam"] = dict(state="working" if good else "waiting", photos=9 if good else 0, used=40, correction_m=.03)
        self.event.emit(dict(kind="telemetry", **values))
        if self.camera:
            picture = self.picture(north, east)
            self.event.emit(dict(kind="frame", **picture))
            if self.map:
                asyncio.run(self.map.add(dict(jpeg=base64.b64decode(picture["jpeg"]), host_received_monotonic_ns=time.monotonic_ns(), sensor_timestamp_ns=None)))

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
