"""The main window and its pages."""
import base64
from datetime import datetime
import json
import math
import os
from pathlib import Path
import time

from PySide6.QtCore import QStandardPaths, Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QInputDialog, QLineEdit, QListWidget, QMainWindow, QMessageBox, QPlainTextEdit, QScrollArea, QSlider,
                               QStackedWidget, QVBoxLayout, QWidget)

from localnav import flight_modes

from . import logic
from .check_page import CheckPage
from .debug_page import DebugPage
from .pixhawk_setup_card import PixhawkSetup
from .gimbal_window import GimbalWindow
from .lens_window import LensWindow
from .map_page import MapPage
from .modes import ModesPage
from .report_page import ReportPage
from .theme import BAD, FAINT, GOOD, WARN
from .widgets import (Attitude, CheckRow, Histogram, Indicator, Meter, PathView, RailButton, Reading, SlideToLaunch, Video, button,
                      card, label)

LEVELS = dict(good=GOOD, warn=WARN, bad=BAD, idle=FAINT)
SIZES = {"1280 × 720": (1280, 720), "1536 × 864": (1536, 864), "960 × 540": (960, 540)}
LENSES = {"Standard (66°)": 66., "Wide (102°)": 102.}
SESSION_WORDS = dict(datasets="Camera and flight data", guided="GPS mission", preflight="Preflight check", lab_focus="Focus test",
                     lab_camera="Photo or clip", hardware="Hardware check", maps="Map")
DEFAULTS = dict(host="raspberrypi.local", user="pi", project="geolocalization-dev", key="", device="", baud=115200, lens_position=None,
                exposure_us=None, gain=1., fps=20, size="1280 × 720", lens="Standard (66°)", camera_yaw_deg=0., stabilised=False, max_range_m=2., use_pressure=True,
                camera_frd=[0., 0., 0.], range_frd=[0., 0., 0.], calibration=False, height_m=1.5, distance_m=2., hold_s=60., desk_height_m=1., slam=False, side_m=5., over_s=10., map_all=False)


def number(value, low, high, step, suffix="", digits=2):
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setDecimals(digits)
    box.setSingleStep(step)
    box.setValue(value)
    box.setSuffix(suffix)
    return box


def slider(low, high, value):
    bar = QSlider(Qt.Orientation.Horizontal)
    bar.setRange(low, high)
    bar.setValue(value)
    return bar


def row(*parts, stretch=None):
    layout = QHBoxLayout()
    layout.setSpacing(8)
    for part in parts:
        layout.addWidget(part)
    if stretch is not None:
        layout.setStretch(stretch, 1)
    return layout


class Window(QMainWindow):
    def __init__(self, backend, state_dir):
        super().__init__()
        self.backend, self.state_dir = backend, Path(state_dir)
        self.settings = self.load()
        self.telemetry, self.telemetry_at, self.frame_at, self.state = {}, None, None, {}
        self.connected = self.recorded = False
        self.token, self.confirm_until, self.mission = None, 0., "hover"
        self.tune_timer = QTimer(self, singleShot=True, interval=120)
        self.tune_timer.timeout.connect(self.send_tuning)
        self.setWindowTitle("X500 Station" + (" (demo)" if backend.demo else ""))
        self.setMinimumSize(1120, 700)
        self.build()
        backend.event.connect(self.on_event)
        backend.opened.connect(self.on_open)
        backend.closed.connect(self.on_close)
        backend.trust.connect(self.on_trust)
        backend.sessions.connect(self.show_sessions)
        backend.copied.connect(lambda path: (self.log(f"Copied to {path}"), self.debug.copied(), os.startfile(path) if hasattr(os, "startfile") else None))
        self.clock = QTimer(self, interval=200)
        self.clock.timeout.connect(self.refresh)
        self.clock.start()
        self.refresh()

    # Settings --------------------------------------------------------------------------

    def load(self):
        try:
            saved = json.loads((self.state_dir / "station.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
        values = DEFAULTS | {k: v for k, v in saved.items() if k in DEFAULTS}
        key = Path.home() / ".ssh/x500_pi"
        if not values["key"] and key.is_file():
            values["key"] = str(key)
        return values

    def save(self):
        if self.backend.demo:
            return
        self.state_dir.mkdir(parents=True, exist_ok=True)
        (self.state_dir / "station.json").write_text(json.dumps(self.settings, indent=2), encoding="utf-8")

    def camera_settings(self):
        s = self.settings
        width, height = SIZES[s["size"]]
        return dict(width=width, height=height, fps=s["fps"], lens_position=s["lens_position"], exposure_us=s["exposure_us"], gain=s["gain"])

    def vision_config(self):
        s = self.settings
        return dict(hfov_deg=LENSES[s["lens"]], camera_yaw_deg=s["camera_yaw_deg"], stabilised=s["stabilised"], max_range_m=s["max_range_m"], use_pressure=s["use_pressure"],
                    camera_frd=s["camera_frd"], range_frd=s["range_frd"], calibration="calibration/camera.json" if s["calibration"] else None, slam=s["slam"])

    # Layout ----------------------------------------------------------------------------

    def build(self):
        root = QWidget(objectName="page")
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        rail = QWidget(objectName="rail")
        rail.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        side = QVBoxLayout(rail)
        side.setContentsMargins(6, 12, 6, 12)
        self.pages, self.group = QStackedWidget(), QButtonGroup(self)
        for index, (icon, text, page) in enumerate((("fly", "Fly", self.build_fly()), ("check", "Check", self.build_check()), ("debug", "Debug", self.build_debug()), ("map", "Map", self.build_map()), ("mode", "Modes", self.build_modes()),
                                                    ("camera", "Camera", self.build_camera()), ("report", "Report", self.build_report()),
                                                    ("logs", "Logs", self.build_logs()), ("setup", "Setup", self.build_setup()))):
            tab = RailButton(icon, text)
            tab.setChecked(index == 0)
            self.group.addButton(tab, index)
            side.addWidget(tab)
            self.pages.addWidget(page)
        side.addStretch()
        self.group.idClicked.connect(self.show_page)
        outer.addWidget(rail)
        main = QVBoxLayout()
        main.setSpacing(0)
        main.addWidget(self.build_bar())
        main.addWidget(self.pages, 1)
        outer.addLayout(main, 1)

    def show_page(self, index):
        self.pages.setCurrentIndex(index)
        if self.pages.currentWidget() in (self.logs_page, self.report) and self.connected and not self.state.get("mission"):
            self.backend.list_sessions()

    def build_check(self):
        self.check = CheckPage(self.backend.send, self.vision_config, None if self.backend.demo else
                               self.documents() / "Pixhawk tests")
        return self.check

    def build_debug(self):
        self.debug = DebugPage(self.backend.send, self.record_by_hand, self.copy_recording)
        return self.debug

    def documents(self):
        return Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)) / "X500 Station"

    def record_by_hand(self, on):
        """Pictures and, if it is connected, everything the Pixhawk measures. Nothing is armed or sent to it."""
        if on and not self.state.get("camera"):
            self.backend.send("camera", on=True, settings=self.camera_settings())
        self.backend.send("vision", on=on, config=self.vision_config(), record=True, assume_level_height_m=None if self.state.get("fc") else self.settings["desk_height_m"])

    def copy_recording(self, name):
        self.log("Copying the recording. Large ones take a while.")
        self.backend.copy_session("datasets", name, str(self.documents() / "Recordings"))

    def build_map(self):
        self.map_height = number(self.settings["desk_height_m"], .3, 5, .05, " m")
        self.map_height.valueChanged.connect(lambda v: self.change("desk_height_m", v))
        self.map = MapPage(self.backend.send, self.vision_config, self.map_height)
        return self.map

    def build_report(self):
        self.report = ReportPage(lambda name: self.backend.send("report", name=name), lambda: self.backend.list_sessions())
        return self.report

    def build_modes(self):
        self.modes = ModesPage(lambda action, **fields: self.backend.send(action, **fields),
                               None if self.backend.demo else self.state_dir / "my_mode_defaults.json")
        return self.modes

    def build_bar(self):
        bar = QWidget(objectName="bar")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        bar.setFixedHeight(62)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(16, 0, 16, 0)
        layout.setSpacing(22)
        self.dot = label("●")
        self.status = label("", "big")
        layout.addLayout(row(self.dot, self.status))
        if self.backend.demo:
            layout.addWidget(label("DEMO: made-up data", "demo"), alignment=Qt.AlignmentFlag.AlignVCenter)
        layout.addStretch()
        self.indicators = {name: Indicator(icon, text) for name, icon, text in (
            ("mode", "mode", "Mode"), ("gps", "gps", "GPS"), ("battery", "battery", "Battery"), ("rc", "radio", "Transmitter"),
            ("vision", "eye", "Vision"), ("temp", "temp", "Pi"))}
        for item in self.indicators.values():
            layout.addWidget(item)
        self.connect_button = button("Connect", self.toggle_connection, "primary")
        layout.addWidget(self.connect_button)
        return bar

    def build_fly(self):
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)
        left = QVBoxLayout()
        left.setSpacing(12)
        self.video = Video()
        left.addWidget(self.video, 1)

        panel, inner = card()
        self.launch_stack = QStackedWidget()
        choose = QWidget()
        form = QVBoxLayout(choose)
        form.setContentsMargins(0, 0, 0, 0)
        cards = QHBoxLayout()
        self.mission_group = QButtonGroup(self)
        for index, (key, (name, words, _)) in enumerate(logic.MISSIONS.items()):
            option = button(name, lambda key=key: self.choose_mission(key), tip=words)
            option.setCheckable(True)
            option.setChecked(key == self.mission)
            self.mission_group.addButton(option, index)
            cards.addWidget(option, 1)
        form.addLayout(cards)
        line = QHBoxLayout()
        line.setSpacing(10)
        self.mission_words = label("", "muted")
        line.addWidget(self.mission_words, 1)
        self.plan_boxes = {}
        for key, name, box in (("height_m", "Height", number(self.settings["height_m"], 1.5, 5, .1, " m", 1)),
                               ("distance_m", "Distance", number(self.settings["distance_m"], 1, 8, .5, " m", 1)),
                               ("side_m", "Area", number(self.settings["side_m"], 3, 8, .5, " m", 1)),
                               ("hold_s", "Hold", number(self.settings["hold_s"], 3, 120, 5, " s", 0))):
            text = label(name, "muted")
            box.setFixedWidth(76)
            line.addWidget(text)
            line.addWidget(box)
            self.plan_boxes[key] = text, box
        self.map_all = QCheckBox("Whole area first")
        self.map_all.setToolTip("Fly every lane before going to the crosshair, so the map covers the whole area.")
        self.map_all.setChecked(self.settings["map_all"])
        line.addWidget(self.map_all)
        self.slam_boxes = []
        self.mission_slam = self.slam_box("In a vision hold, a map drawn during the flight corrects the drift. In GPS missions SLAM only watches and is recorded.\n"
                                     "Tested in simulation only. If it stops, optical flow continues alone.")
        line.addWidget(self.mission_slam)
        self.prepare_button = button("Prepare flight", self.prepare, "primary")
        line.addWidget(self.prepare_button)
        form.addLayout(line)
        self.launch_stack.addWidget(choose)

        flying = QWidget()
        now = QHBoxLayout(flying)
        now.setContentsMargins(0, 0, 0, 0)
        words = QVBoxLayout()
        self.phase_title, self.phase_words = label("", "big"), label("", "muted", wrap=True)
        words.addWidget(self.phase_title)
        words.addWidget(self.phase_words)
        now.addLayout(words, 1)
        self.slide = SlideToLaunch()
        self.slide.launched.connect(self.launch)
        now.addWidget(self.slide)
        self.cancel_button = button("Cancel", lambda: self.backend.send("cancel"))
        now.addWidget(self.cancel_button)
        self.land_button = button("LAND", lambda: self.backend.send("land"), "land",
                                  "Lands here. During a vision hold it returns to GPS first.")
        now.addWidget(self.land_button)
        self.launch_stack.addWidget(flying)
        inner.addWidget(self.launch_stack)
        left.addWidget(panel)
        layout.addLayout(left, 1)

        side = QVBoxLayout()
        side.setSpacing(12)
        panel, inner = card()
        self.attitude = Attitude()
        inner.addWidget(self.attitude, alignment=Qt.AlignmentFlag.AlignHCenter)
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        self.readings = dict(range=Reading("Height above ground", "m", tip="From the downward rangefinder alone. With vision running: air pressure and rangefinder together, if that is on in Setup"),
                             altitude=Reading("Height above launch", "m", tip="From the Pixhawk"),
                             speed=Reading("Speed", "m/s"), climb=Reading("Climb", "m/s"))
        for index, item in enumerate(self.readings.values()):
            grid.addWidget(item, index // 2, index % 2)
        inner.addLayout(grid)
        side.addWidget(panel)
        self.side_stack = QStackedWidget()
        panel, inner = card("Before you fly")
        self.check_rows = {}
        for name in ("Pixhawk", "GPS", "Position estimate", "Pixhawk's own checks", "Transmitter", "GUIDED mode", "Camera", "Fixed focus"):
            self.check_rows[name] = CheckRow(name)
            inner.addWidget(self.check_rows[name])
        inner.addStretch()
        self.mode_box = QComboBox()
        for mode in sorted(flight_modes.MODES.values(), key=lambda m: m.name != "GUIDED"):
            self.mode_box.addItem(mode.title, mode.name)
            self.mode_box.setItemData(self.mode_box.count() - 1, mode.text, Qt.ItemDataRole.ToolTipRole)
        self.mode_button = button("Set mode", lambda: self.backend.send("mode", name=self.mode_box.currentData()),
                                  tip="Only while disarmed. In the air, use the transmitter.")
        inner.addLayout(row(self.mode_box, self.mode_button, stretch=0))
        self.side_stack.addWidget(panel)
        panel, inner = card("Position from above")
        self.path = PathView()
        inner.addWidget(self.path, 1)
        self.side_stack.addWidget(panel)
        side.addWidget(self.side_stack, 1)
        holder = QWidget()
        holder.setLayout(side)
        side.setContentsMargins(0, 0, 0, 0)
        holder.setFixedWidth(330)
        layout.addWidget(holder)
        self.choose_mission(self.mission)
        return page

    def build_camera(self):
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)
        left = QVBoxLayout()
        left.setSpacing(12)
        self.tune_video = Video()
        left.addWidget(self.tune_video, 3)
        panel, inner = card("Motion tracking test")
        inner.addWidget(label("Tracks movement without flying. With no Pixhawk connected, it assumes the camera is level at the height you enter.",
                              "small", wrap=True))
        self.desk_height = number(self.settings["desk_height_m"], .3, 5, .05, " m")
        self.record_box = QCheckBox("Record")
        self.track_button = button("Start tracking", self.toggle_tracking, "primary")
        self.track_words = label("", "muted")
        inner.addLayout(row(label("Camera height", "muted"), self.desk_height, self.record_box,
                            self.slam_box("Also draws a map and corrects the tracking with it"), self.track_button, self.track_words, stretch=5))
        self.desk_path = PathView()
        inner.addWidget(self.desk_path, 1)
        left.addWidget(panel, 2)
        layout.addLayout(left, 1)

        tools = QVBoxLayout()
        tools.setSpacing(12)
        s = self.settings
        panel, inner = card()
        self.camera_button = button("Start camera", self.toggle_camera, "primary")
        inner.addWidget(self.camera_button)
        tools.addWidget(panel)

        panel, inner = card("Focus")
        self.focus_words = label("", "muted")
        self.focus_bar = slider(0, 1000, round(100 * (s["lens_position"] or 0)))
        self.focus_box = number(s["lens_position"] or 0, 0, 10, .02)
        self.focus_bar.valueChanged.connect(lambda v: self.focus_box.setValue(v / 100))
        self.focus_box.valueChanged.connect(self.focus_changed)
        self.focus_box.setFixedWidth(70)
        inner.addWidget(self.focus_words)
        inner.addLayout(row(self.focus_bar, self.focus_box, stretch=0))
        self.auto_button = button("Focus once and lock", self.autofocus, tip="Point the camera at the ground from flying height first.")
        inner.addWidget(self.auto_button)
        self.sharpness = Meter("Sharpness")
        self.sharpness.setToolTip("Higher is sharper. Only compare values of the same scene.")
        inner.addWidget(self.sharpness)
        tools.addWidget(panel)

        panel, inner = card("Exposure")
        self.auto_exposure = QCheckBox("Automatic")
        self.auto_exposure.setChecked(s["exposure_us"] is None)
        self.auto_exposure.toggled.connect(self.exposure_changed)
        self.shutter = slider(0, 100, self.shutter_step(s["exposure_us"] or 2000))
        self.gain = slider(10, 160, round(10 * s["gain"]))
        self.shutter_words, self.gain_words = label("", "muted"), label("", "muted")
        for bar in (self.shutter, self.gain):
            bar.valueChanged.connect(self.exposure_changed)
        inner.addWidget(self.auto_exposure)
        for name, bar, words in (("Shutter", self.shutter, self.shutter_words), ("Gain", self.gain, self.gain_words)):
            title = label(name, "muted")
            title.setFixedWidth(50)
            words.setFixedWidth(62)
            inner.addLayout(row(title, bar, words, stretch=1))
        self.histogram = Histogram()
        inner.addWidget(self.histogram)
        self.live_words = label("", "small")
        inner.addWidget(self.live_words)
        tools.addWidget(panel)

        panel, inner = card("Picture")
        self.size_box, self.fps_box = QComboBox(), QComboBox()
        self.size_box.addItems(SIZES)
        self.size_box.setCurrentText(s["size"])
        self.fps_box.addItems(["10", "15", "20", "25", "30"])
        self.fps_box.setCurrentText(str(int(s["fps"])))
        self.size_box.currentTextChanged.connect(lambda v: self.picture_changed(size=v))
        self.fps_box.currentTextChanged.connect(lambda v: self.picture_changed(fps=int(v)))
        inner.addLayout(row(self.size_box, self.fps_box, label("images/s", "muted"), stretch=0))
        self.points_words = label("", "muted", wrap=True)
        inner.addWidget(self.points_words)
        self.lens_button = button("Calibrate the lens…", self.calibrate, tip="Shows a chessboard on this screen. Lock the focus first.")
        inner.addWidget(self.lens_button)
        self.lens_window = LensWindow(self.backend.send, lambda: LENSES[self.settings["lens"]], lambda: self.calibration.setChecked(True))
        tools.addWidget(panel)

        panel, inner = card("Gimbal")
        self.gimbal_button = button("Level the gimbal…", self.level_gimbal, tip="For a gimbal of two servos that the Pixhawk moves.")
        inner.addWidget(self.gimbal_button)
        self.gimbal_window = GimbalWindow(self.backend.send, lambda: LENSES[self.settings["lens"]], lambda: self.stabilised.setChecked(True))
        tools.addWidget(panel)
        tools.addStretch()
        holder = QWidget()
        holder.setLayout(tools)
        tools.setContentsMargins(0, 0, 6, 0)
        scroll = QScrollArea()
        scroll.setWidget(holder)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(344)
        layout.addWidget(scroll)
        self.show_tuning()
        return page

    def build_logs(self):
        page = self.logs_page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)
        panel, inner = card("Messages")
        self.console = QPlainTextEdit(readOnly=True)
        self.console.setMaximumBlockCount(5000)
        inner.addWidget(self.console)
        layout.addWidget(panel, 3)
        panel, inner = card("Recordings on the Pi")
        self.session_list = QListWidget()
        self.session_rows = []
        inner.addWidget(self.session_list, 1)
        self.list_button = button("Refresh", lambda: self.backend.list_sessions())
        self.copy_button = button("Copy to this PC…", self.copy_session, "primary")
        inner.addLayout(row(self.list_button, self.copy_button))
        layout.addWidget(panel, 2)
        return page

    def build_setup(self):
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        s = self.settings

        def text(key, value, secret=False):
            box = QLineEdit(str(value))
            box.editingFinished.connect(lambda: self.change(key, box.text().strip()))
            return box

        panel, inner = card("Connection")
        grid = QGridLayout()
        grid.setVerticalSpacing(9)
        for index, (key, name) in enumerate((("host", "Pi address"), ("user", "Username"), ("project", "Project folder"), ("key", "SSH key file"))):
            grid.addWidget(label(name, "muted"), index, 0)
            grid.addWidget(text(key, s[key]), index, 1)
        self.device_box = QComboBox()
        self.device_box.setPlaceholderText("Connect the Pi first")
        self.device_box.activated.connect(lambda _: self.connect_fc())
        grid.addWidget(label("Pixhawk USB", "muted"), 4, 0)
        grid.addWidget(self.device_box, 4, 1)
        inner.addLayout(grid)
        self.rescan = button("Look for the Pixhawk again", lambda: self.backend.send("devices"))
        inner.addWidget(self.rescan)
        left = QVBoxLayout()
        left.setSpacing(12)
        left.addWidget(panel)
        self.pixhawk_setup = PixhawkSetup(self.backend.send, self.vision_config)
        left.addWidget(self.pixhawk_setup)
        left.addStretch()
        layout.addLayout(left, 1)

        panel, inner = card("Camera and rangefinder mounting")
        inner.addWidget(label("Measure from the centre of the Pixhawk. Vision needs these to be right: a wrong height or angle moves the drone.",
                              "small", wrap=True))
        grid = QGridLayout()
        grid.setVerticalSpacing(9)
        for column, name in enumerate(("Forward", "Right", "Down"), 1):
            grid.addWidget(label(name, "muted"), 0, column)
        for line, (key, name) in enumerate((("camera_frd", "Camera"), ("range_frd", "Rangefinder")), 1):
            grid.addWidget(label(name), line, 0)
            for axis in range(3):
                box = number(s[key][axis], -.5, .5, .005, " m", 3)
                box.valueChanged.connect(lambda v, key=key, axis=axis: self.change(key, [v if i == axis else x for i, x in enumerate(self.settings[key])]))
                grid.addWidget(box, line, axis + 1)
        inner.addLayout(grid)
        yaw = number(s["camera_yaw_deg"], -180, 180, 1, "°", 1)
        yaw.valueChanged.connect(lambda v: self.change("camera_yaw_deg", v))
        reach = number(s["max_range_m"], .5, 12, .1, " m", 1)
        reach.valueChanged.connect(lambda v: self.change("max_range_m", v))
        lens = QComboBox()
        lens.addItems(LENSES)
        lens.setCurrentText(s["lens"])
        lens.currentTextChanged.connect(lambda v: self.change("lens", v))
        self.calibration = QCheckBox("Use the calibration file on the Pi")
        self.calibration.setChecked(s["calibration"])
        self.calibration.toggled.connect(lambda v: self.change("calibration", v))
        for name, box in (("Camera turned clockwise", yaw), ("Rangefinder reaches", reach), ("Camera Module 3 lens", lens)):
            inner.addLayout(row(label(name, "muted"), box, stretch=0))
        pressure = QCheckBox("Height from air pressure and the rangefinder together")
        pressure.setChecked(s["use_pressure"])
        pressure.setToolTip("The rangefinder finds the ground on takeoff. Air pressure carries the height from there, above what the rangefinder can see.")
        pressure.toggled.connect(lambda v: self.change("use_pressure", v))
        inner.addWidget(pressure)
        self.stabilised = QCheckBox("A gimbal keeps the camera pointing straight down")
        self.stabilised.setChecked(s["stabilised"])
        self.stabilised.setToolTip("Vision then no longer corrects for the drone's own lean. Leave this off for a fixed camera.")
        self.stabilised.toggled.connect(lambda v: self.change("stabilised", v))
        inner.addWidget(self.stabilised)
        inner.addWidget(self.calibration)
        inner.addWidget(label("Without a calibration file the app assumes a perfect lens. That is fine for a first look, not for flying.", "small", wrap=True))
        inner.addStretch()
        layout.addWidget(panel, 1)
        return page

    # Actions ---------------------------------------------------------------------------

    def change(self, key, value):
        self.settings[key] = value
        self.save()

    def log(self, text):
        self.console.appendPlainText(f"{datetime.now():%H:%M:%S}  {text}")

    def toggle_connection(self):
        if not self.connected:
            s = self.settings
            self.connect_button.setEnabled(False)
            self.connect_button.setText("Connecting…")
            self.backend.open(s["host"], s["user"], s["project"], s["key"])
        elif not self.telemetry.get("armed") or QMessageBox.question(self, "Disconnect while armed?",
                "The Pi will finish the mission and land by itself, but you won't be able to press Land here. Disconnect?") == QMessageBox.StandardButton.Yes:
            self.backend.close()

    def connect_fc(self):
        name = self.device_box.currentText()
        if name:
            self.change("device", name)
            self.backend.send("fc", device=name, baud=self.settings["baud"])

    def slam_box(self, tip):
        """The same switch is on the Fly and the Camera page."""
        box = QCheckBox("SLAM")
        box.setToolTip(tip)
        box.setChecked(self.settings["slam"])
        box.toggled.connect(self.set_slam)
        self.slam_boxes.append(box)
        return box

    def set_slam(self, on):
        self.change("slam", on)
        for box in self.slam_boxes:
            box.setChecked(on)

    def choose_mission(self, key):
        self.mission = key
        _, words, fields = logic.MISSIONS[key]
        self.mission_words.setText(words)
        for name, (text, box) in self.plan_boxes.items():
            text.setVisible(name in fields)
            box.setVisible(name in fields)
        self.map_all.setVisible("map_all" in fields)
        self.mission_slam.setVisible(key != "search")       # A search always uses it.
        hold = self.plan_boxes["hold_s"][1]
        hold.setToolTip("Time over the crosshair" if key == "search" else "")
        hold.setValue(self.settings["over_s" if key == "search" else "hold_s"])

    def plan(self):
        values = {key: box.value() for key, (_, box) in self.plan_boxes.items()}
        values["map_all"] = self.map_all.isChecked()
        saved = dict(values)
        if self.mission == "search":        # Its hover time is remembered apart from the vision hold's.
            saved["over_s"] = saved.pop("hold_s")
        self.settings.update(saved)
        self.save()
        return dict(pattern=self.mission, **values)

    def prepare(self):
        self.path.reset()
        self.backend.send("prepare", plan=self.plan(), config=self.vision_config())

    def launch(self):
        if self.token:
            self.backend.send("go", token=self.token)
            self.token = None

    def toggle_camera(self):
        self.sharpness.reset()
        self.backend.send("camera", on=not self.state.get("camera"), settings=self.camera_settings())

    def toggle_tracking(self):
        on = not self.state.get("vision")
        self.change("desk_height_m", self.desk_height.value())
        self.desk_path.reset()
        self.backend.send("vision", on=on, config=self.vision_config(), record=self.record_box.isChecked(),
                          assume_level_height_m=None if self.state.get("fc") else self.desk_height.value())

    def calibrate(self):
        self.lens_window.showFullScreen()
        self.lens_window.start()

    def level_gimbal(self):
        self.gimbal_window.showMaximized()
        self.gimbal_window.start()

    def autofocus(self):
        self.auto_button.setEnabled(False)
        self.auto_button.setText("Focusing…")
        self.sharpness.reset()
        self.backend.send("autofocus")

    @staticmethod
    def shutter_us(step):
        return round(100 * (300 ** (step / 100)))   # 0.1 to 30 ms

    @staticmethod
    def shutter_step(exposure_us):
        return round(100 * math.log(max(1, exposure_us / 100), 300))

    def focus_changed(self, value):
        self.focus_bar.blockSignals(True)
        self.focus_bar.setValue(round(100 * value))
        self.focus_bar.blockSignals(False)
        self.settings["lens_position"] = round(value, 3)
        self.show_tuning()
        self.tune_timer.start()

    def exposure_changed(self, *_):
        auto = self.auto_exposure.isChecked()
        self.settings.update(exposure_us=None if auto else self.shutter_us(self.shutter.value()), gain=self.gain.value() / 10)
        self.show_tuning()
        self.tune_timer.start()

    def picture_changed(self, **values):
        self.settings.update(values)
        self.save()
        if self.state.get("camera") and "size" in values:
            self.backend.send("camera", on=True, settings=self.camera_settings())
        else:
            self.tune_timer.start()

    def send_tuning(self):
        self.save()
        if self.state.get("camera"):
            values = self.camera_settings()
            self.backend.send("tune", settings={k: v for k, v in values.items() if k not in ("width", "height")})

    def show_tuning(self):
        s, manual = self.settings, not self.auto_exposure.isChecked()
        self.focus_words.setText(f"Sharpest at {logic.focus_distance(s['lens_position'])}" if s["lens_position"] is not None
                                 else "Not set. Point at the ground, then focus.")
        self.shutter.setEnabled(manual)
        self.gain.setEnabled(manual)
        self.shutter_words.setText(f"{self.shutter_us(self.shutter.value()) / 1000:.1f} ms" if manual else "auto")
        self.gain_words.setText(f"{self.gain.value() / 10:.1f}×" if manual else "auto")

    def copy_session(self):
        index = self.session_list.currentRow()
        if index < 0:
            return self.log("Choose a recording first.")
        folder = QFileDialog.getExistingDirectory(self, "Where should the recording go?")
        if folder:
            self.log("Copying. Large recordings take a while.")
            self.backend.copy_session(*self.session_rows[index], folder)

    def show_sessions(self, found):
        self.session_rows = found
        self.session_list.clear()
        for kind, name in found:
            when = name[:15]
            shown = f"{when[6:8]}/{when[4:6]}/{when[:4]}  {when[9:11]}:{when[11:13]}" if when[8:9] == "_" else name
            self.session_list.addItem(f"{shown}   {SESSION_WORDS.get(kind, kind)}")
        self.report.set_sessions([(name, self.session_list.item(i).text().split("   ")[0]) for i, (kind, name) in enumerate(found) if kind == "datasets"])

    # Backend events --------------------------------------------------------------------

    def on_open(self):
        self.connected = True
        self.connect_button.setEnabled(True)
        self.connect_button.setText("Disconnect")
        self.log("Connected to the Pi.")
        self.save()

    def on_close(self, reason):
        was, self.connected = self.connected, False
        self.telemetry, self.telemetry_at, self.state, self.token = {}, None, {}, None
        self.connect_button.setEnabled(True)
        self.connect_button.setText("Connect")
        self.modes.forget()
        self.map.forget()
        self.check.forget()
        self.debug.forget()
        self.pixhawk_setup.forget()
        self.lens_window.close()
        self.gimbal_window.close()
        self.device_box.clear()
        for video in (self.video, self.tune_video):
            video.clear()
        self.log(reason or "Disconnected.")
        if not was and "uthentic" in reason:
            password, ok = QInputDialog.getText(self, "Pi password", "The SSH key was not accepted. Password for the Pi (not saved):",
                                                QLineEdit.EchoMode.Password)
            if ok and password:
                s = self.settings
                self.backend.open(s["host"], s["user"], s["project"], None, password)
                return
        elif reason:
            self.notify(reason)
        self.refresh()

    def on_trust(self, request):
        answer = QMessageBox.question(self, "Is this your Pi?", f"{request['host']} has not been used from this PC before.\n\n"
                                      f"{request['algorithm']}\n{request['fingerprint']}\n\nTrust it only if this matches your Pi.")
        request["answer"].put(answer == QMessageBox.StandardButton.Yes)

    def notify(self, text):
        self.statusBar().showMessage(text, 12000)

    def on_event(self, event):
        kind = event.get("kind")
        if kind == "telemetry":
            self.telemetry, self.telemetry_at = event, time.monotonic()
            self.add_position()
        elif kind == "frame":
            self.show_frame(event)
        elif kind == "state":
            self.state = event
            if not event.get("fc"):
                self.modes.forget()
            if event.get("camera_settings") is None:
                for video in (self.video, self.tune_video):
                    video.clear()
        elif kind in ("map_place", "map_picture"):
            return self.map.on_event(event)
        elif kind == "search":
            self.path.lanes = [tuple(point) for point in event["route"]]
            self.path.place = tuple(event["place"]) if event["place"] else None
            self.path.update()
        elif kind == "search_map":
            return self.map.show_search(event)
        elif kind in ("check", "hands_on", "good_saved", "bench_settings"):
            self.check.on_event(event)
            if kind == "check":
                self.log(f"Check: {logic.check_summary(event)[0]}")
            elif kind == "good_saved":
                self.notify(f"Saved {event['settings']} settings as good, on the Pi.")
        elif kind == "gimbal":
            self.gimbal_window.on_event(event)
        elif kind in ("debug", "motor"):
            self.debug.on_event(event)
            if kind == "motor" and event["stage"] == "done":
                self.log(f"Motor test: {logic.motor_words(event)[0]}")
        elif kind in ("setup_plan", "setup", "setup_done", "setup_changed"):
            if kind == "setup_changed":
                for name, before, now in event["changed"]:
                    self.log(f"The update changed {name}: {before} → {now}")
                return
            self.pixhawk_setup.on_event(event)
            if kind == "setup_done":
                words = " ".join(event["done"]) if event["ok"] else f"The Pixhawk setup stopped. {event['text']}"
                self.log(words)
                self.notify(words)
                self.backend.send("devices")
        elif kind == "map_saved":
            words = self.map.saved(event)
            self.log(words)
            self.notify(words)
        elif kind == "report":
            self.report.set_report(event)
            self.log(f"Flight report ready: {event['folder']}")
        elif kind in ("calibration", "calibrated", "calibration_saved"):
            self.lens_window.on_event(event)
            if kind == "calibration_saved":
                words = "Lens calibration saved on the Pi." + (f" The older one is kept as {event['kept']}." if event["kept"] else "")
                self.log(words)
                self.notify(words)
                self.backend.send("devices")
        elif kind == "ready":
            self.device_box.clear()
            self.device_box.addItems(event["devices"])
            if self.settings["device"] in event["devices"]:
                self.device_box.setCurrentText(self.settings["device"])
            elif len(event["devices"]) == 1:
                self.device_box.setCurrentIndex(0)
            if event["devices"] and not self.state.get("fc"):
                self.connect_fc()
            self.check.on_devices(event["devices"])
            self.calibration.setText("Use the calibration file on the Pi" + ("" if event.get("calibration") else " (none found)"))
        elif kind == "phase":
            self.log(f"Mission: {event['name']}")
            if event["name"] == "holding on vision":
                self.path.hold = self.path.fc[-1] if self.path.fc else None
        elif kind == "confirm":
            self.token, self.confirm_until = event["token"], time.monotonic() + event["seconds"]
            self.phase_words.setText(logic.plan_words(event["plan"]) + ". Launch only if the area is clear and the pilot is holding the transmitter with the throttle stick all the way down.")
            self.slide.reset()
        elif kind == "focus":
            self.auto_button.setEnabled(True)
            self.auto_button.setText("Focus once and lock")
            if event["ok"]:
                self.focus_box.setValue(event["lens_position"])
            else:
                self.notify("The camera couldn't find focus. Aim at something with detail and try again.")
        elif kind == "finished":
            words = "Landed." if event["landed"] else f"Mission ended: {event.get('error') or 'not landed by the Pi'}"
            if event.get("search"):
                words += f" {logic.SEARCH_WORDS.get(event['search'], '')}."
            if event.get("problem"):
                words += f" {event['problem']}"
            self.log(f"{words} Recording: {event['folder']}")
            self.notify(words)
            self.token = None
        elif kind == "recorded":
            summary = event["summary"]
            self.debug.on_event(event)
            self.log(f"Saved {event['folder']}: {summary.get('frames', 0)} images, {summary.get('records_dropped') or 0} dropped")
        elif kind == "error":
            self.log(f"Problem: {event['text']}")
            self.notify(event["text"])
            if event.get("action") in ("mode_settings", "save_mode_settings"):
                self.modes.failed()
            self.check.failed(event.get("action"), event["text"])
            self.debug.failed(event.get("action"), event["text"])
            self.pixhawk_setup.failed(event.get("action"), event["text"])
            if event.get("action") == "report":
                self.report.failed(event["text"])
            for window in (self.lens_window, self.gimbal_window):
                if window.isVisible():
                    window.on_event(event)
            if event.get("action") == "autofocus":
                self.auto_button.setEnabled(True)
                self.auto_button.setText("Focus once and lock")
        elif kind == "mode_settings":
            self.modes.set_values(event["values"])
        elif kind == "mode_saved":
            for name, value in event["saved"].items():
                self.log(f"Pixhawk setting {name}: {event['before'][name]:g} → {value:g}")
            self.log(f"The old values are on the Pi in output/pixhawk_settings/{event['backup']}")
            if not event.get("failure"):
                self.notify(f"Saved to the Pixhawk: {len(event['saved'])} setting{'s' * (len(event['saved']) != 1)}")
        elif kind == "log":
            self.log(event["text"])
        if kind not in ("frame", "log"):
            self.refresh()

    def add_position(self):
        t, vision = self.telemetry, self.telemetry.get("vision") or {}
        seen = (vision.get("north"), vision.get("east")) if vision.get("state") == "tracking" else None
        place = (t.get("north"), t.get("east")) if t.get("north") is not None else None
        self.path.add(place, seen, vision.get("resets"))
        if self.state.get("vision"):
            self.desk_path.add(place, seen, vision.get("resets"))

    def show_frame(self, event):
        self.frame_at = time.monotonic()
        data = base64.b64decode(event["jpeg"])
        for video in (self.video, self.tune_video, self.lens_window.video, self.gimbal_window.video):
            if video.isVisible():
                video.set_jpeg(data)
        self.sharpness.set(event["sharpness"])
        self.histogram.set(event["histogram"])
        self.live_words.setText(f"Now: {(event.get('exposure_us') or 0) / 1000:.1f} ms, gain {event.get('gain') or 0:.1f}×")
        points = event["points"]
        verdict = "good" if points >= 200 else "usable" if points >= 80 else "too few to track well"
        self.points_words.setText(f"{points} trackable points ({verdict})")

    # Drawing the state -----------------------------------------------------------------

    def refresh(self):
        now, t = time.monotonic(), self.telemetry
        age = now - self.telemetry_at if self.telemetry_at is not None else None
        rows = logic.checks(t, age, self.state, self.mission)
        text, level = logic.headline(t, age, self.connected, rows)
        self.status.setText(text)
        self.dot.setStyleSheet(f"color: {LEVELS[level]}; font-size: 18px;")
        live = logic.fresh(t, age)
        shown = t if live else {}
        vision, flying = t.get("vision"), bool(shown.get("armed"))

        fix, sats = shown.get("gps_fix"), shown.get("sats")
        self.indicators["mode"].set(shown.get("mode"), None)
        self.indicators["gps"].set(f"{sats} sats" if sats is not None else None, None if fix is None else fix >= 3)
        volts, percent = shown.get("battery_v"), shown.get("battery_pct")
        words = None if volts is None else f"{volts:.1f} V" + (f"  {percent}%" if percent is not None else "")
        self.indicators["battery"].set(words, None if percent is None else True if percent > 35 else "warn" if percent > 20 else False)
        self.indicators["rc"].set({True: "Connected", False: "Lost"}.get(shown.get("rc_ok")), shown.get("rc_ok"))
        note = logic.vision_note(vision)
        self.indicators["vision"].set(note and note[0].split(" at ")[0], {"good": True, "warn": "warn", "bad": False}[note[1]] if note else None)
        temp = t.get("temp_c")
        self.indicators["temp"].set(f"{temp:.0f} °C" if temp is not None else None, None if temp is None else True if temp < 75 else "warn" if temp < 82 else False)

        self.attitude.set(shown.get("roll"), shown.get("pitch"), shown.get("yaw"))
        for name, reading in self.readings.items():
            # The rangefinder alone reads too low above about 0.8 m in daylight.
            reading.set(vision["height"] if name == "range" and vision and "height" in vision else shown.get(name))
        self.show_checks(rows)

        notes = []
        if note:
            notes.append((note[0], LEVELS[note[1]]))
            if vision.get("sending"):
                notes.append(("Vision is sent to the Pixhawk", GOOD))
            slam = logic.slam_note(vision)
            if slam:
                notes.append((slam[0], LEVELS[slam[1]]))
        if t.get("recording_s") is not None:
            notes.append((f"Recording {int(t['recording_s']) // 60}:{int(t['recording_s']) % 60:02d}", BAD))
        stale = self.frame_at is not None and now - self.frame_at > 2.5
        for video in (self.video, self.tune_video):
            video.notes, video.stale = notes, stale and bool(self.state.get("camera"))
            video.empty = "Camera is off" if self.connected else "Not connected"
            video.update()

        # Without fresh data, assume a started mission is still in the air and keep LAND on screen.
        flying = flying or t.get("phase") not in (None, "preflight", "confirm")
        phase, waiting = t.get("phase"), self.token is not None and now < self.confirm_until
        self.launch_stack.setCurrentIndex(1 if phase or flying else 0)
        self.side_stack.setCurrentIndex(1 if phase or flying else 0)
        if phase or flying:
            self.slide.setVisible(waiting)
            self.cancel_button.setVisible(phase in ("preflight", "confirm"))
            self.land_button.setVisible(flying)
            self.phase_title.setText("Ready to launch" if waiting else {"preflight": "Checking", "confirm": "Starting"}.get(phase, text))
            if waiting:
                self.phase_title.setText(f"Ready to launch ({self.confirm_until - now:.0f} s)")
            elif phase == "preflight":
                self.phase_words.setText("Keep the drone still. This takes at least 5 seconds.")
            elif flying:
                self.phase_words.setText("Raise the throttle stick to the middle now." if phase in ("takeoff", "waiting for the throttle stick")
                                         else "Move any stick to take over in Alt Hold.")
        elif not self.connected:
            self.path.reset()

        idle = self.connected and not self.state.get("mission")
        self.prepare_button.setEnabled(idle and all(ok for _, ok, _ in rows))
        self.mode_button.setEnabled(idle and live and not flying)
        self.modes.update_state(live and self.connected, flying, bool(self.state.get("mission")), shown.get("switch"),
                                self.pages.currentWidget() is self.modes)
        self.map.refresh(self.connected, self.state)
        self.check.refresh(self.connected, self.state)
        self.debug.refresh(self.connected, self.state, self.pages.currentWidget() is self.debug, shown if live else {}, t, self.settings["lens_position"] is not None)
        self.pixhawk_setup.refresh(self.connected, self.state)
        for control in (self.report.show_button, self.report.reload_button):
            control.setEnabled(idle)
        for control in (self.camera_button, self.rescan, self.device_box):
            control.setEnabled(idle)
        camera = bool(self.state.get("camera"))
        self.camera_button.setText("Stop camera" if camera else "Start camera")
        if self.auto_button.text() != "Focusing…":
            self.auto_button.setEnabled(idle and camera)
        self.lens_button.setEnabled(idle and camera and self.settings["lens_position"] is not None)
        self.gimbal_button.setEnabled(idle and bool(self.state.get("fc")) and not flying)
        self.gimbal_window.refresh(idle and bool(self.state.get("fc")) and not flying, camera)
        self.track_button.setEnabled(idle and camera)
        self.track_button.setText("Stop tracking" if self.state.get("vision") else "Start tracking")
        self.desk_height.setEnabled(not self.state.get("fc"))
        self.track_words.setText("" if not vision or vision.get("delay_ms") is None else
                                 f"{vision['rate_hz']} images/s, {vision['delay_ms']:.0f} ms behind")
        for control in (self.list_button, self.copy_button):
            control.setEnabled(self.connected)

    def show_checks(self, rows):
        shown = {name: (ok, detail) for name, ok, detail in rows}
        for name, widget in self.check_rows.items():
            widget.setVisible(name in shown)
            if name in shown:
                widget.set(*shown[name])

    def closeEvent(self, event):
        if self.connected and self.telemetry.get("armed") and QMessageBox.question(self, "Close while armed?",
                "The Pi will finish the mission and land by itself, but you won't be able to press Land here. Close?") != QMessageBox.StandardButton.Yes:
            return event.ignore()
        self.save()
        self.clock.stop()
        self.lens_window.close()
        self.gimbal_window.close()
        self.backend.close()
        event.accept()
