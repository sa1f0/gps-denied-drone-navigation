"""Native Windows ground station for the X500."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import re
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
import webbrowser

from PIL import Image, ImageTk
from x500_gcs_transport import StationLink


DATA = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2] / "output/x500_gcs_build/assets"))
STATE_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "X500 Ground Station"
SIM_CASES = {"Takeoff and land": "campus_takeoff", "2 × 2 m square": "campus_square", "Out and back": "campus_line",
             "Props-off motor check": "guided_bench"}
LIVE_TESTS = ("square", "line", "flow-square", "bench")
PROPERTY = (
    ("Flight mode", "mode", ""), ("Arming", "armed", ""), ("Relative altitude", "altitude", " m"),
    ("Ground speed", "speed", " m/s"), ("GPS fix / satellites", "gps", ""), ("EKF / pre-arm", "health", ""),
    ("FC heartbeat", "heartbeat", ""), ("Battery", "battery_v", " V"), ("Downward range", "range", " m"),
    ("Barometer", "pressure", " hPa"), ("Pi temperature", "temp_c", " °C"), ("Pi free space", "free_mb", " MB"),
)


class GroundStation:
    def __init__(self, root):
        self.root = root
        self.events = Queue()
        self.commands = Queue()
        self.ssh = StationLink(DATA / "PI_TOOLS.zip", STATE_DIR, self.request_trust)
        self.active = None
        self.next_job = None
        self.last_telemetry = None
        self.mission_confirmed = False
        self.link_timeout = 3.2
        self.sim_active = None
        self.sim_folder = None
        self.last_frame_mtime = None
        self.image = None
        self.sessions = []
        self.last_copied_session = None
        self.connected = False
        self.monitor_enabled = False
        self.load_settings()
        self.build()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(100, self.poll)

    def load_settings(self):
        try:
            values = json.loads((STATE_DIR / "settings.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            values = {}
        key = Path.home() / ".ssh" / "x500_pi"
        self.host = tk.StringVar(value=values.get("host", "raspberrypi.local"))
        self.user = tk.StringVar(value=values.get("user", "pi"))
        self.project = tk.StringVar(value=values.get("project", "geolocalization-dev"))
        self.key = tk.StringVar(value=values.get("key", str(key) if key.is_file() else ""))
        self.shared = tk.StringVar(value=values.get("shared", ""))
        hint = DATA / "SHARED_PROJECT.txt"
        if not self.shared.get() and hint.is_file():
            self.shared.set(hint.read_text(encoding="utf-8").strip())

    def save_settings(self):
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        values = {key: getattr(self, key).get() for key in ("host", "user", "project", "key", "shared")}
        (STATE_DIR / "settings.json").write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")

    def build(self):
        r = self.root
        r.title("X500 Ground Station")
        r.geometry("1060x780")
        r.minsize(900, 690)
        style = ttk.Style(r)
        style.theme_use("clam")
        style.configure("TButton", padding=(10, 6))
        style.configure("TNotebook.Tab", padding=(15, 7), font=("Segoe UI", 10))
        style.configure("TLabel", font=("Segoe UI", 10))
        style.configure("TCheckbutton", font=("Segoe UI", 10))
        style.configure("TLabelframe.Label", font=("Segoe UI Semibold", 11))
        style.configure("Accent.TButton", background="#226889", foreground="white")
        style.map("Accent.TButton", background=[("active", "#307d9c"), ("disabled", "#80929a")])
        header = tk.Frame(r, bg="#193546", height=67)
        header.pack(fill="x")
        tk.Label(header, text="X500 Ground Station", bg="#193546", fg="#f0f8fc",
                 font=("Segoe UI Semibold", 21)).pack(side="left", padx=19, pady=10)
        self.pi_status = tk.StringVar(value="Pi disconnected")
        self.fc_status = tk.StringVar(value="FC waiting")
        for variable in (self.fc_status, self.pi_status):
            tk.Label(header, textvariable=variable, bg="#24475b", fg="#e7f3f9",
                     font=("Segoe UI", 10), padx=10, pady=6).pack(side="right", padx=(6, 14), pady=11)

        connection = ttk.Frame(r, padding=(14, 11))
        connection.pack(fill="x")
        for idx, (label, var, width) in enumerate((
                ("Pi hostname or IP", self.host, 22), ("Username", self.user, 12), ("Pi project folder", self.project, 23))):
            ttk.Label(connection, text=label).grid(row=0, column=idx, padx=4, sticky="w")
            ttk.Entry(connection, textvariable=var, width=width).grid(row=1, column=idx, padx=4, sticky="ew")
        self.connect_button = ttk.Button(connection, text="Connect Pi", command=self.connect, style="Accent.TButton")
        self.connect_button.grid(row=1, column=3, padx=4)
        ttk.Button(connection, text="SSH key…", command=self.pick_key).grid(row=1, column=4, padx=4)
        self.device = ttk.Combobox(connection, state="readonly", width=25)
        ttk.Label(connection, text="Pixhawk USB").grid(row=0, column=5, padx=4, sticky="w")
        self.device.grid(row=1, column=5, padx=4, sticky="ew")
        self.device.bind("<<ComboboxSelected>>", self.device_selected)
        self.baud = self.entry(connection, "Baud", 6, "115200", width=9)
        connection.columnconfigure(5, weight=1)

        tabs = ttk.Notebook(r)
        tabs.pack(fill="both", expand=True, padx=16)
        flight, bench, sim, files = (ttk.Frame(tabs, padding=12) for _ in range(4))
        for page, title in zip((flight, bench, sim, files), ("Flight deck", "Bench and capture", "GUIDED SITL", "Files and logs")):
            tabs.add(page, text=title)
        self.build_flight(flight)
        self.build_bench(bench)
        self.build_sim(sim)
        self.build_files(files)
        footer = ttk.Frame(r, padding=(18, 6))
        footer.pack(fill="x")
        self.banner = tk.StringVar(value="Connect to the Pi to begin.")
        ttk.Label(footer, textvariable=self.banner, wraplength=800).pack(side="left", fill="x", expand=True)
        self.cancel_button = ttk.Button(footer, text="Cancel preflight", command=self.stop_job, state="disabled")
        self.cancel_button.pack(side="right", padx=4)
        ttk.Button(footer, text="Field guide", command=lambda: self.open_path(DATA / "START_HERE.html")).pack(side="right")

    def entry(self, parent, title, column, value, width=12):
        variable = tk.StringVar(value=value)
        ttk.Label(parent, text=title).grid(row=0, column=column, padx=4, sticky="w")
        ttk.Entry(parent, textvariable=variable, width=width).grid(row=1, column=column, padx=4, sticky="w")
        return variable

    def build_flight(self, tab):
        data = ttk.LabelFrame(tab, text="Live Pixhawk and Pi telemetry", padding=12)
        data.pack(fill="x")
        self.values = {}
        metrics = ttk.Frame(data)
        metrics.pack(side="left", fill="both", expand=True)
        for index, (title, field, _) in enumerate(PROPERTY):
            cell = ttk.Frame(metrics, padding=7)
            cell.grid(row=index // 4, column=index % 4, sticky="nsew")
            metrics.columnconfigure(index % 4, weight=1)
            self.values[field] = tk.StringVar(value="—")
            ttk.Label(cell, text=title, foreground="#426173").pack(anchor="w")
            tk.Label(cell, textvariable=self.values[field], font=("Segoe UI Semibold", 13)).pack(anchor="w")
        self.horizon = tk.Canvas(data, width=202, height=135, background="#102430", highlightthickness=0)
        self.horizon.pack(side="right", anchor="n", padx=(10, 0))
        self.draw_horizon(None, None)
        row = ttk.Frame(tab, padding=(0, 10))
        row.pack(fill="x")
        ttk.Button(row, text="Monitor FC", command=lambda: self.start_action("monitor")).pack(side="left")
        ttk.Button(row, text="Stop monitor", command=self.stop_monitor).pack(side="left", padx=7)
        guide = ttk.LabelFrame(tab, text="GUIDED field routes", padding=11)
        guide.pack(fill="x")
        options = ttk.Frame(guide)
        options.pack(fill="x")
        self.height = self.entry(options, "Height above launch (m)", 0, "2.0")
        self.distance = self.entry(options, "One-way line distance (m)", 1, "2.0")
        self.focus = self.entry(options, "Fixed lens position (optional)", 2, "")
        self.record_video = tk.BooleanVar()
        ttk.Checkbutton(options, text="Record onboard MP4 and replay HUD", variable=self.record_video).grid(row=1, column=3, padx=12)
        row = ttk.Frame(guide, padding=(0, 10, 0, 0))
        row.pack(fill="x")
        ttk.Button(row, text="Prepare square (2 × 2 m)", command=lambda: self.start_action("square"),
                   style="Accent.TButton").pack(side="left")
        ttk.Button(row, text="Prepare out and back", command=lambda: self.start_action("line")).pack(side="left", padx=7)
        ttk.Button(row, text="Prepare yaw / IMU square", command=lambda: self.start_action("flow-square")).pack(side="left")
        ttk.Label(guide, text="The yaw square saves timestamped images, Pixhawk IMU, Here3 fixes and valid downward range. "
                             "Enter fixed lens position. Use Camera + FC to record pilot-flown higher passes.",
                  wraplength=840).pack(anchor="w", pady=(8, 0))
        ttk.Label(guide, text="After a stable pilot checkout, select GUIDED while disarmed. This app asks before arming.",
                  wraplength=840).pack(anchor="w", pady=(8, 0))

    def build_bench(self, tab):
        checks = ttk.LabelFrame(tab, text="Pixhawk checks", padding=12)
        checks.pack(fill="x")
        for label, action in (("Stationary / link timing", "preflight"), ("Pre-arm with GPS", "gps-locked"),
                              ("Pre-arm without GPS", "gps-unlocked")):
            ttk.Button(checks, text=label, command=lambda value=action: self.start_action(value)).pack(side="left", padx=5)
        bench = ttk.LabelFrame(tab, text="GUIDED props-off motor check", padding=12)
        bench.pack(fill="x", pady=12)
        ttk.Label(bench, text="Normal GUIDED arm, then one 0.8-second pulse at 8% in ArduPilot motor-test order.",
                  wraplength=850).pack(anchor="w")
        controls = ttk.Frame(bench, padding=(0, 8))
        controls.pack(fill="x")
        self.props_off = tk.BooleanVar()
        ttk.Checkbutton(controls, text="All propellers removed and the X500 secured", variable=self.props_off).pack(side="left")
        self.motor = ttk.Combobox(controls, values=("1", "2", "3", "4"), state="readonly", width=4)
        self.motor.set("1")
        ttk.Label(controls, text="Motor test order").pack(side="left", padx=(16, 4))
        self.motor.pack(side="left")
        ttk.Button(controls, text="Prepare bench test", command=lambda: self.start_action("bench")).pack(side="left", padx=10)
        ttk.Label(bench, text="Select GUIDED and get a healthy position estimate before testing. The report confirms the arm and disarm states.",
                  wraplength=850).pack(anchor="w")
        capture = ttk.LabelFrame(tab, text="Recording", padding=12)
        capture.pack(fill="x")
        recording = ttk.Frame(capture)
        recording.pack(fill="x")
        self.seconds = self.entry(recording, "Recording duration (s)", 0, "45")
        for col, (label, action) in enumerate((("Camera + FC", "combined-record"), ("FC only", "fc-record"),
                                               ("Camera only", "camera-record"), ("Photo", "photo"),
                                               ("Focus check", "focus-test"), ("Barometer", "barometer")), 1):
            ttk.Button(recording, text=label, command=lambda value=action: self.start_action(value)).grid(row=1, column=col, padx=4)
        exposure = ttk.Frame(capture)
        exposure.pack(fill="x", pady=(7, 0))
        self.exposure_us = self.entry(exposure, "Exposure µs (blank uses auto)", 0, "")
        self.analogue_gain = self.entry(exposure, "Gain multiplier", 1, "1.0")
        ttk.Label(exposure, text="Applies to Camera + FC and Camera only.").grid(row=1, column=2, padx=8, sticky="w")
        self.include_disarmed = tk.BooleanVar()
        ttk.Checkbutton(capture, text="Include disarmed images in Camera + FC", variable=self.include_disarmed).pack(anchor="w", pady=(8, 0))
        ttk.Label(capture, text="Enable this for the props-off yaw check. Live view and FC telemetry are available before arming.",
                  wraplength=850).pack(anchor="w")
        ttk.Label(capture, text="Enter a measured fixed lens position on the Flight deck for camera recording.").pack(anchor="w")

    def build_sim(self, tab):
        path = ttk.Frame(tab)
        path.pack(fill="x")
        ttk.Label(path, text="Windows folder shared with the Ubuntu VM").pack(side="left")
        ttk.Entry(path, textvariable=self.shared).pack(side="left", fill="x", expand=True, padx=8)
        ttk.Button(path, text="Browse…", command=self.pick_shared).pack(side="left")
        buttons = ttk.Frame(tab, padding=(0, 7))
        buttons.pack(fill="x")
        self.sim_choice = ttk.Combobox(buttons, values=tuple(SIM_CASES), state="readonly", width=23)
        self.sim_choice.set("2 × 2 m square")
        self.sim_choice.pack(side="left")
        ttk.Button(buttons, text="Run GUIDED SITL", command=self.run_sim, style="Accent.TButton").pack(side="left", padx=6)
        ttk.Button(buttons, text="Open replay", command=self.open_sim_replay).pack(side="left")
        ttk.Button(buttons, text="Bundled flight replay", command=self.open_bundle_replay).pack(side="left", padx=6)
        self.sim_status = tk.StringVar(value="The visual runs show rendered Gazebo ground and onboard cameras.")
        ttk.Label(tab, textvariable=self.sim_status, wraplength=840).pack(anchor="w", pady=4)
        self.preview = tk.Label(tab, bg="#132933", fg="#e0ecf1", text="Waiting for a Gazebo frame", font=("Segoe UI", 12))
        self.preview.pack(fill="both", expand=True)

    def build_files(self, tab):
        buttons = ttk.Frame(tab)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="List Pi sessions", command=self.list_sessions).pack(side="left")
        ttk.Button(buttons, text="Copy selected", command=self.copy_session).pack(side="left", padx=7)
        ttk.Button(buttons, text="Open local recording reviewer",
                   command=lambda: self.open_path(DATA / "REVIEW_RECORDING.html")).pack(side="left")
        ttk.Button(buttons, text="Analyze field recording", command=self.open_field_replay).pack(side="left", padx=7)
        self.session_list = tk.Listbox(tab, height=7, activestyle="dotbox", font=("Segoe UI", 10))
        self.session_list.pack(fill="x", pady=8)
        self.log = tk.Text(tab, height=13, font=("Consolas", 10), state="disabled", bg="#132933", fg="#e0edf3")
        self.log.pack(fill="both", expand=True)

    def draw_horizon(self, roll, pitch):
        c = self.horizon
        c.delete("all")
        c.create_rectangle(1, 1, 201, 134, fill="#243543", outline="")
        if roll is None or pitch is None:
            c.create_text(101, 68, text="No fresh attitude", fill="#c5d5df", font=("Segoe UI", 10))
            return
        angle = math.radians(roll)
        def point(x, y):
            return (101 + x * math.cos(angle) + y * math.sin(angle),
                    67 - x * math.sin(angle) + y * math.cos(angle) + min(55, max(-55, pitch * 2)))
        end1, end2 = point(-240, 0), point(240, 0)
        c.create_polygon(*end1, *end2, *point(240, 260), *point(-240, 260), fill="#805437")
        c.create_polygon(*end1, *end2, *point(240, -260), *point(-240, -260), fill="#2978a1")
        c.create_line(*end1, *end2, fill="#fff", width=2)
        c.create_line(74, 68, 94, 68, 101, 75, 108, 68, 129, 68, fill="#ffdf78", width=3)
        c.create_rectangle(0, 106, 202, 136, fill="#132733", outline="")
        c.create_text(101, 121, text=f"Roll {roll:.0f}° / pitch {pitch:.0f}°", fill="#eff8fc", font=("Segoe UI", 10))

    def task(self, label, worker):
        if self.active:
            self.banner.set(f"{self.active} is still running.")
            return False
        self.active, self.commands = label, Queue()
        self.mission_confirmed = False
        self.banner.set(f"{label}…")
        self.cancel_button.configure(state="normal" if label == "monitor" or label in LIVE_TESTS else "disabled")

        def start():
            try:
                result = worker()
                self.events.put({"kind": "complete", "job": label, "result": result})
            except Exception as error:
                self.events.put({"kind": "complete", "job": label, "error": str(error) or type(error).__name__})

        threading.Thread(target=start, daemon=True).start()
        return True

    def request_trust(self, host, algorithm, fingerprint):
        response = Queue()
        self.events.put({"kind": "trust", "host": host, "algorithm": algorithm, "fingerprint": fingerprint,
                         "response": response})
        try:
            return response.get(timeout=90)
        except Empty:
            return False

    def pick_key(self):
        key = filedialog.askopenfilename(title="Select the Pi SSH private key", parent=self.root)
        if key:
            self.key.set(key)
            self.save_settings()

    def connect(self, password=None):
        if self.connected:
            self.disconnect()
            return
        config = (self.host.get().strip(), self.user.get().strip(), self.project.get().strip(), self.key.get().strip())
        if config[3] and not Path(config[3]).is_file():
            self.key.set("")
            self.banner.set("Saved SSH key is missing. Trying local keys or password.")
            config = (*config[:3], None)
        self.pi_status.set("Opening SSH")

        def worker():
            self.ssh.connect(*config, password=password)
            result = self.ssh.run(["inventory"], self.events.put, self.commands)
            if result:
                self.ssh.close()
                raise RuntimeError("Pi worker failed to start. See Files and logs.")
            return result

        self.task("Connect Pi", worker)

    def disconnect(self):
        if self.active == "monitor":
            self.monitor_enabled = False
            self.next_job = self.disconnect
            self.commands.put("CANCEL")
            return
        if self.active:
            self.banner.set("Finish the current Pi job before disconnecting.")
            return
        self.ssh.close()
        self.connected = False
        self.pi_status.set("Pi disconnected")
        self.device.configure(values=())
        self.device.set("")
        self.connect_button.configure(text="Connect Pi")
        self.update_telemetry({})

    def device_selected(self, _event):
        if self.active == "monitor":
            self.next_job = lambda: self.start_action("monitor")
            self.commands.put("CANCEL")
        elif self.connected and not self.active:
            self.start_action("monitor")

    def start_action(self, action):
        if not self.connected:
            self.banner.set("Connect to the Pi first.")
            return
        if action == "monitor" and self.active == "monitor":
            return
        if self.active == "monitor":
            self.next_job = lambda: self.start_action(action)
            self.commands.put("CANCEL")
            return
        if self.active:
            self.banner.set(f"Wait for {self.active} to finish.")
            return
        if action not in ("photo", "clip", "camera-record", "focus-test") and not self.device.get():
            self.banner.set("Connect the Pixhawk by USB, then reconnect the Pi to refresh its USB list.")
            return
        if action == "bench" and not self.props_off.get():
            messagebox.showwarning("Props-off check", "Remove all propellers and secure the aircraft before preparing this test.",
                                   parent=self.root)
            return
        try:
            height, distance = self.flight_numbers()
            seconds, baud = int(self.seconds.get()), int(self.baud.get())
            if not 5 <= seconds <= 900 or not 1200 <= baud <= 2000000:
                raise ValueError("Enter valid values for duration and baud rate.")
            focus_text = self.focus.get().strip()
            focus = float(focus_text) if focus_text else None
            if focus is not None and (not math.isfinite(focus) or focus < 0):
                raise ValueError("Enter a finite, nonnegative fixed lens position.")
            if action in ("flow-square", "combined-record", "camera-record", "clip") and focus is None:
                raise ValueError("Enter a measured fixed lens position on the Flight deck before recording.")
            exposure_us = None
            if action in ("combined-record", "camera-record") and self.exposure_us.get().strip():
                from localnav.dataset_camera import manual_exposure_controls
                exposure_us = int(self.exposure_us.get())
                analogue_gain = float(self.analogue_gain.get())
                manual_exposure_controls(exposure_us, analogue_gain, 20)
        except ValueError as error:
            self.banner.set(str(error))
            return
        if action == "monitor":
            self.monitor_enabled = True
        arguments = [action, "--device", self.device.get(), "--baud", baud, "--height", height, "--distance", distance,
                     "--motor", self.motor.get(), "--seconds", seconds]
        if focus is not None:
            arguments.extend(("--focus", focus))
        if action in ("square", "line") and self.record_video.get():
            arguments.append("--video")
        if action == "combined-record" and self.include_disarmed.get():
            arguments.append("--include-disarmed")
        if exposure_us is not None:
            arguments.extend(("--exposure-us", exposure_us, "--analogue-gain", analogue_gain))
        self.task(action, lambda: self.ssh.run(arguments, self.events.put, self.commands))

    def flight_numbers(self):
        height, distance = float(self.height.get()), float(self.distance.get())
        if not 1.5 <= height <= 5 or not 1 <= distance <= 8:
            raise ValueError("Use a height of 1.5–5 m and a one-way line distance of 1–8 m.")
        return height, distance

    def stop_monitor(self):
        self.monitor_enabled = False
        if self.active == "monitor":
            self.commands.put("CANCEL")

    def stop_job(self):
        if self.active == "monitor":
            self.stop_monitor()
        elif self.active in LIVE_TESTS and not self.mission_confirmed:
            self.commands.put("CANCEL")
            self.cancel_button.configure(state="disabled")
            self.banner.set("Cancellation sent. The Pi will finish its current preflight check.")

    def process_event(self, event):
        kind = event["kind"]
        if kind == "trust":
            accept = messagebox.askyesno("Verify Pi identity",
                f"{event['host']} presented a new {event['algorithm']} host key.\n\n{event['fingerprint']}\n\n"
                "Trust this key only if it matches your Pi. Continue?", parent=self.root)
            event["response"].put(accept)
        elif kind == "inventory":
            ports = event["devices"]
            self.device.configure(values=ports)
            self.device.set(ports[0] if ports else "")
            self.append_log(f"USB devices: {len(ports)} | MAVSDK: {event['mavsdk']} | rpicam-vid: {event['rpicam']}")
        elif kind == "telemetry":
            self.last_telemetry = time.monotonic()
            self.update_telemetry(event)
        elif kind == "confirm":
            self.confirm_action(event)
        elif kind == "log":
            self.append_log(event["text"])
            if self.active not in ("monitor", None):
                self.banner.set(event["text"][:180])
        elif kind == "complete":
            self.complete(event)

    def confirm_action(self, event):
        if event["action"] != self.active or not re.fullmatch(r"[a-f0-9]{16}", event["token"]):
            return
        if str(self.cancel_button.cget("state")) == "disabled":
            return
        if event["action"] == "bench":
            proceed = self.props_off.get() and messagebox.askyesno("Props-off motor pulse",
                f"The Pixhawk passed stationary checks. Motor test position {event['motor']} will briefly turn.\n\n"
                "Confirm all props are removed, the X500 is secured, and everyone is clear.", parent=self.root)
            self.props_off.set(False)
        else:
            route = "2 × 2 m square" if event["action"] != "line" else f"{event['distance']:.1f} m out and back"
            if event["action"] == "flow-square":
                recording = "\nThe Pi passed the yaw and IMU recording check. The square holds its launch heading."
            else:
                recording = "\nThe Pi will check recording load before arming." if event["video"] else ""
            proceed = messagebox.askyesno("Confirm live takeoff",
                f"Pixhawk checks passed. Launch in GUIDED for the {route} at {event['height']:.1f} m.{recording}\n\n"
                "Confirm the route is clear and the pilot is holding the transmitter.", parent=self.root)
        self.mission_confirmed = bool(proceed)
        self.commands.put(f"GO {event['token']}" if proceed else "CANCEL")
        self.cancel_button.configure(state="disabled")
        if proceed:
            self.banner.set("Running. Use the pilot's transmitter for takeover.")

    def complete(self, event):
        label = event["job"]
        error = event.get("error")
        result = event.get("result")
        self.active = None
        self.mission_confirmed = False
        self.cancel_button.configure(state="disabled")
        self.banner.set(error or f"{label} {'finished' if result in (0, None) or label in ('List sessions','Copy session') else 'needs review. See Files and logs.'}")
        if error:
            self.append_log(error)
        if label == "Connect Pi":
            if error:
                self.pi_status.set("Pi disconnected")
                if "authenticat" in error.lower() or "private key file is encrypted" in error.lower():
                    password = simpledialog.askstring("Pi login", "Enter the Pi password for this connection:",
                                                       show="*", parent=self.root)
                    if password:
                        self.connect(password)
            else:
                self.connected = True
                self.connect_button.configure(text="Disconnect")
                self.pi_status.set("Pi SSH connected")
                self.save_settings()
                if self.device.get():
                    self.start_action("monitor")
            return
        if label == "List sessions" and not error:
            self.sessions = result
            self.session_list.delete(0, "end")
            for kind, name in result:
                self.session_list.insert("end", f"{kind}   {name}")
        if label == "Copy session" and not error:
            self.last_copied_session = result
            self.open_path(result)
        if label == "Analyze field recording" and not error:
            self.open_path(result)
        if self.next_job:
            action, self.next_job = self.next_job, None
            action()
        elif label != "monitor" and self.monitor_enabled and self.connected and self.device.get():
            self.start_action("monitor")

    def update_telemetry(self, event):
        if event.get("heartbeat_age_s") is None:
            self.fc_status.set("FC waiting")
        elif event["heartbeat_age_s"] > self.link_timeout:
            self.fc_status.set("FC heartbeat stale")
        else:
            self.fc_status.set("FC heartbeat live")
        for _, field, suffix in PROPERTY:
            value = event.get(field)
            if field == "armed" and value is not None:
                value = "ARMED" if value else "Disarmed"
            elif field == "gps" and event.get("gps_fix") is not None:
                value = f"{event['gps_fix']} fix / {event.get('sats', '—') or '—'} sat"
            elif field == "health" and event.get("ekf_ok") is not None:
                value = ("EKF OK" if event["ekf_ok"] else "EKF wait") + (" / ready" if event.get("prearm") else " / check")
            elif field == "heartbeat" and event.get("heartbeat_age_s") is not None:
                value = f"{event['heartbeat_age_s']:.2f} s old"
                if event.get("heartbeat_hz") is not None:
                    value += f" / {event['heartbeat_hz']:.1f} Hz"
            elif suffix and isinstance(value, (int, float)):
                value = f"{value:.2f}{suffix}" if field != "free_mb" else f"{value} MB"
            self.values[field].set("—" if value is None else value)
        self.draw_horizon(event.get("roll"), event.get("pitch"))

    def with_idle_pi(self, action):
        if not self.connected:
            self.banner.set("Connect to the Pi first.")
        elif self.active == "monitor":
            self.next_job = action
            self.commands.put("CANCEL")
        elif self.active:
            self.banner.set("Finish the current job before transferring files.")
        else:
            action()

    def list_sessions(self):
        self.with_idle_pi(lambda: self.task("List sessions", self.ssh.list_sessions))

    def copy_session(self):
        selected = self.session_list.curselection()
        if not selected:
            self.banner.set("Select a Pi session first.")
            return
        kind, name = self.sessions[selected[0]]
        folder = filedialog.askdirectory(title="Choose the laptop folder for this session", parent=self.root)
        if folder:
            self.with_idle_pi(lambda: self.task("Copy session",
                lambda: self.ssh.download(kind, name, Path(folder),
                                          lambda file: self.events.put({"kind": "log", "text": f"Copying {file}"}))))

    def replay_dialog(self, title):
        window = tk.Toplevel(self.root)
        window.title(title)
        window.transient(self.root)
        frame = ttk.Frame(window, padding=16)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)
        return window, frame

    def replay_file_input(self, frame, window, row, label, value="", *, folder=False, types=None):
        selection = tk.StringVar(value=value)
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=3)
        ttk.Entry(frame, textvariable=selection, width=55).grid(row=row, column=1, sticky="ew")

        def browse():
            location = (filedialog.askdirectory(parent=window, title=label) if folder else
                        filedialog.askopenfilename(parent=window, title=label, filetypes=types))
            if location:
                selection.set(location)

        ttk.Button(frame, text="Browse…", command=browse).grid(row=row, column=2, padx=(7, 0))
        return selection

    def open_field_replay(self):
        window, frame = self.replay_dialog("Analyze field recording")
        session = self.replay_file_input(frame, window, 0, "Copied session folder", str(self.last_copied_session or ""),
                                         folder=True)
        json_files = [("JSON", "*.json")]
        csv_files = [("CSV", "*.csv")]
        field = self.replay_file_input(frame, window, 1, "Measured map.json (optional)", types=json_files)
        calibration = self.replay_file_input(frame, window, 2, "Camera calibration JSON (optional)", types=json_files)
        truth = self.replay_file_input(frame, window, 3, "Independent positions CSV (optional)", types=csv_files)
        inputs = ttk.Frame(frame)
        inputs.grid(row=4, column=0, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Label(inputs, text="Height source").grid(row=0, column=0, sticky="w")
        height_source = tk.StringVar(value="range")
        ttk.Combobox(inputs, textvariable=height_source, values=("range", "pressure", "constant"),
                     state="readonly", width=12).grid(row=1, column=0, sticky="w", padx=(0, 8))
        agl = self.entry(inputs, "Constant AGL (m)", 1, "")
        ground_height = self.entry(inputs, "Camera on ground (m)", 2, "0.20")
        start = self.entry(inputs, "Start (s)", 3, "0")
        finish = self.entry(inputs, "End (s)", 4, "")
        calibration_fields = ttk.Frame(frame)
        calibration_fields.grid(row=5, column=0, columnspan=3, sticky="w", pady=(8, 0))
        camera_yaw = self.entry(calibration_fields, "Camera yaw offset (°)", 0, "0")
        time_offset = self.entry(calibration_fields, "Attitude offset (ms)", 1, "0")
        range_id = self.entry(calibration_fields, "Range sensor ID", 2, "")
        north = self.entry(calibration_fields, "Start north (m)", 3, "")
        east = self.entry(calibration_fields, "Start east (m)", 4, "")
        matching = ttk.Frame(frame)
        matching.grid(row=6, column=0, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Label(matching, text="Map search").grid(row=0, column=0, sticky="w")
        map_search = tk.StringVar(value="whole")
        ttk.Combobox(matching, textvariable=map_search, values=("whole", "tiles", "cnn"),
                     state="readonly", width=12).grid(row=1, column=0, sticky="w")
        ttk.Label(matching, text="Geometric fit").grid(row=0, column=1, sticky="w", padx=4)
        robust_fit = tk.StringVar(value="magsac")
        ttk.Combobox(matching, textvariable=robust_fit, values=("magsac", "ransac"),
                     state="readonly", width=12).grid(row=1, column=1, sticky="w", padx=4)
        tile_widths = self.entry(matching, "Map window widths (m)", 2, "8, 16, 24")
        top_k = self.entry(matching, "CNN shortlist size", 3, "5")
        default_encoders = Path(self.shared.get()) / "weights/onnx"
        encoders = self.replay_file_input(frame, window, 7, "ONNX folder for CNN",
                                          str(default_encoders) if default_encoders.is_dir() else "", folder=True)
        disarmed = tk.BooleanVar()
        ttk.Checkbutton(frame, text="Include disarmed frames", variable=disarmed).grid(
            row=8, column=0, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Label(frame, text="GPS is saved for comparison. Use independent measured positions for absolute accuracy.",
                  wraplength=660).grid(row=9, column=0, columnspan=3, sticky="w", pady=(4, 8))
        result = tk.StringVar()
        ttk.Label(frame, textvariable=result, wraplength=660).grid(row=10, column=0, columnspan=3, sticky="w")
        buttons = ttk.Frame(frame)
        buttons.grid(row=11, column=0, columnspan=3, sticky="ew", pady=(10, 0))

        def run():
            # Validate file selections in the app. Numeric settings use the same checks as the replay CLI.
            try:
                from tools.field.review_x500_navigation import ReplayOptions, review

                path = Path(session.get().strip())
                if not session.get().strip() or not (path / "frames.jsonl").is_file():
                    raise ValueError("Select the folder that contains frames.jsonl.")
                inputs = {name: value.get().strip() or None for name, value in
                          (("map_path", field), ("calibration", calibration), ("truth", truth), ("encoders", encoders))}
                if map_search.get() != "whole" and inputs["map_path"] is None:
                    raise ValueError("Select a measured map for tiled or CNN search.")
                if map_search.get() == "cnn" and inputs["encoders"] is None:
                    raise ValueError("Select the project’s ONNX folder for CNN search.")
                start_ne = (float(north.get()), float(east.get())) if north.get() or east.get() else None
                options = ReplayOptions(start_s=float(start.get()), end_s=float(finish.get()) if finish.get() else None,
                    include_disarmed=disarmed.get(), height_source=height_source.get(),
                    agl_m=float(agl.get()) if agl.get() else None, ground_camera_height_m=float(ground_height.get()),
                    camera_yaw_deg=float(camera_yaw.get()), attitude_offset_ms=float(time_offset.get()),
                    range_id=int(range_id.get()) if range_id.get() else None, start_ne_m=start_ne,
                    map_search=map_search.get(), robust_fit=robust_fit.get(),
                    tile_widths_m=tuple(map(float, tile_widths.get().replace(",", " ").split())), top_k=int(top_k.get()))
            except (ImportError, OSError, ValueError) as error:
                result.set(str(error))
                return
            output = path.parent / "field_replay" / (path.name + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))

            def launch():
                self.task("Analyze field recording", lambda: review(path, output, options=options, **inputs)[0])

            if self.active == "monitor":
                self.next_job = launch
                self.commands.put("CANCEL")
            elif self.active:
                result.set("Finish the active Ground Station job before running the replay.")
                return
            else:
                launch()
            window.destroy()

        ttk.Button(buttons, text="Run replay", command=run, style="Accent.TButton").pack(side="right")
        ttk.Button(buttons, text="Prepare map", command=lambda: self.prepare_replay_map(field)).pack(side="left")
        ttk.Button(buttons, text="Open field plan",
                   command=lambda: self.open_path(DATA / "X500_OPEN_FIELD_PLAN.md")).pack(side="left", padx=8)

    def prepare_replay_map(self, map_variable):
        window, frame = self.replay_dialog("Prepare a measured field map")
        pictures = [("Images", "*.png *.jpg *.jpeg *.jfif *.tif *.tiff")]
        image = self.replay_file_input(frame, window, 0, "Reference image", types=pictures)
        controls = self.replay_file_input(frame, window, 1, "Measured controls CSV (optional)", types=[("CSV", "*.csv")])
        dimensions = ttk.Frame(frame)
        dimensions.grid(row=2, column=0, columnspan=3, sticky="w", pady=8)
        width = self.entry(dimensions, "East–west width (m)", 0, "")
        height = self.entry(dimensions, "North–south height (m)", 1, "")
        latitude = self.entry(dimensions, "Centre latitude (°)", 2, "")
        longitude = self.entry(dimensions, "Centre longitude (°)", 3, "")
        altitude = self.entry(dimensions, "Centre altitude MSL (m)", 4, "")
        north_up = tk.BooleanVar()
        ttk.Checkbutton(frame, text="Image is already an orthophoto with north up and east right",
                        variable=north_up).grid(row=3, column=0, columnspan=3, sticky="w", pady=4)
        ttk.Label(frame, text="With surveyed controls, measure north and east from the map centre. Leave geographic "
                  "coordinates blank for a local map.", wraplength=635).grid(row=4, column=0, columnspan=3, sticky="w")
        status = tk.StringVar()
        ttk.Label(frame, textvariable=status, wraplength=635).grid(row=5, column=0, columnspan=3, sticky="w", pady=6)

        def save_map():
            try:
                from tools.field.prepare_field_map import prepare_map

                if not image.get() or (not north_up.get() and not controls.get()):
                    raise ValueError("Choose an orthophoto or supply surveyed controls for a flat-ground photo.")
                original = Path(image.get()).resolve()
                output = original.parent / ("field_map_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
                geo = (latitude.get(), longitude.get(), altitude.get())
                origin = tuple(map(float, geo)) if any(value.strip() for value in geo) else None
                specification = prepare_map(original, output, width_m=float(width.get()), height_m=float(height.get()),
                                            controls=controls.get() or None, origin=origin)
            except (ImportError, OSError, ValueError) as error:
                status.set(str(error))
                return
            map_variable.set(str(specification))
            window.destroy()

        ttk.Button(frame, text="Save map", command=save_map, style="Accent.TButton").grid(row=6, column=2, sticky="e")

    def append_log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", f"{datetime.now().strftime('%H:%M:%S')}  {text}\n")
        if int(self.log.index("end-1c").split(".")[0]) > 350:
            self.log.delete("1.0", "26.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def pick_shared(self):
        directory = filedialog.askdirectory(title="Choose the Windows folder mounted in the Ubuntu VM", parent=self.root)
        if directory:
            self.shared.set(directory)
            self.save_settings()

    def run_sim(self):
        if self.sim_active:
            self.sim_status.set("A simulator run is already active.")
            return
        if self.active in LIVE_TESTS:
            self.sim_status.set("Finish the live test before running the simulator.")
            return
        try:
            height, distance = self.flight_numbers()
            repo = Path(self.shared.get())
            runner = repo / "scripts/run_x500_sitl.py"
            if not runner.is_file():
                raise RuntimeError("Choose the project folder shared with the Ubuntu VM.")
            queue = repo / "output/vm_bridge"
            if not (queue / "ready.json").is_file() or time.time() - (queue / "ready.json").stat().st_mtime > 20:
                raise RuntimeError("Start the shared-folder VM bridge. The field guide has the VM command.")
            case = SIM_CASES[self.sim_choice.get()]
            run_id = datetime.now(timezone.utc).strftime("gcs_%Y%m%dT%H%M%S_%fZ")
            request = queue / (run_id + ".request.json")
            partial = request.with_suffix(".tmp")
            engine = "native" if case == "guided_bench" else "gazebo"
            partial.write_text(json.dumps({"argv": ["python3", "scripts/run_x500_sitl.py", "--case", case, "--altitude",
                str(height), "--distance", str(distance), "--engine", engine, "--run-id", run_id], "timeout": 420}))
            partial.replace(request)
            self.sim_folder = repo / "output/x500_sitl" / run_id / case
            self.sim_active = (queue / (run_id + ".result.json"), queue / (run_id + ".result.log"))
            self.last_frame_mtime = None
            self.image = None
            self.preview.configure(image="", text="Waiting for the motor-test report…" if engine == "native"
                                   else "Waiting for the simulator cameras…")
            self.sim_status.set("Run queued in the Ubuntu VM.")
        except (OSError, RuntimeError, ValueError) as error:
            self.sim_status.set(str(error))

    def poll_sim(self):
        if not self.sim_active:
            return
        result, log = self.sim_active
        image = self.sim_folder / "latest.jpg"
        try:
            if image.is_file() and image.stat().st_mtime_ns != self.last_frame_mtime:
                self.last_frame_mtime = image.stat().st_mtime_ns
                with Image.open(image) as source:
                    source.thumbnail((min(960, max(810, self.preview.winfo_width())), 425))
                    self.image = ImageTk.PhotoImage(source)
                self.preview.configure(image=self.image, text="")
            if result.is_file():
                status = json.loads(result.read_text(encoding="utf-8"))
                self.sim_status.set("SITL passed. Open replay or results." if status["returncode"] == 0
                                    else "SITL needs review. Open replay or results.")
                self.sim_active = None
                self.append_log(str(self.sim_folder))
            elif log.is_file():
                tail = log.read_text(encoding="utf-8", errors="replace").splitlines()
                if tail:
                    self.sim_status.set(tail[-1][:170])
        except (OSError, ValueError):
            pass  # The VM may be replacing this frame or its result.

    def open_sim_replay(self):
        if self.sim_folder:
            path = self.sim_folder / "replay.html"
            self.open_path(path if path.is_file() else self.sim_folder.parent / "performance.html")

    def open_bundle_replay(self):
        self.open_path(DATA / "VERIFIED_SITL" / "index.html")

    def open_path(self, path):
        path = Path(path)
        if not path.exists():
            self.banner.set(f"{path.name} is unavailable.")
        elif path.is_dir():
            os.startfile(path)
        else:
            webbrowser.open(path.resolve().as_uri())

    def poll(self):
        for _ in range(150):
            try:
                event = self.events.get_nowait()
            except Empty:
                break
            self.process_event(event)
        if self.last_telemetry is not None and time.monotonic() - self.last_telemetry > 3:
            self.update_telemetry({})
            self.last_telemetry = None
        self.poll_sim()
        self.root.after(150, self.poll)

    def close(self):
        if self.mission_confirmed:
            messagebox.showwarning("Live operation", "Keep the app open until this live operation ends. "
                                   "The pilot can take over using the transmitter.", parent=self.root)
            return
        self.ssh.close()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", type=Path)
    args = parser.parse_args()
    root = tk.Tk()
    if args.self_test:
        root.withdraw()
    app = GroundStation(root)
    if not args.self_test:
        root.mainloop()
    else:
        root.update_idletasks()
        app.update_telemetry({"heartbeat_age_s": 0.4, "heartbeat_hz": 1.0, "mode": "GUIDED",
                              "armed": False, "roll": 10.0, "pitch": 3.0, "altitude": 2.0})
        assert app.fc_status.get() == "FC heartbeat live" and app.values["mode"].get() == "GUIDED"
        assert (DATA / "PI_TOOLS.zip").is_file()
        from tools.field.review_x500_navigation import ReplayOptions, review
        from tools.field.prepare_field_map import prepare_map
        import onnxruntime
        assert ReplayOptions().height_source == "range" and callable(review) and callable(prepare_map)
        assert "CPUExecutionProvider" in onnxruntime.get_available_providers()
        app.open_field_replay()
        root.update_idletasks()
        assert any(isinstance(widget, tk.Toplevel) and widget.title() == "Analyze field recording"
                   for widget in root.winfo_children())
        args.self_test.write_text("Ground Station rendered test telemetry and loaded the field replay dialog and ONNX runtime.\n",
                                  encoding="utf-8")
        root.destroy()


if __name__ == "__main__":
    main()
