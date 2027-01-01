"""The Debug page: what still stops the drone from arming, the GPS, one motor at a time, and recording by hand."""
import time

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from . import logic
from .check_page import MARKS, TINTS, clear, scrolling
from .theme import ICONS
from .widgets import button, card, label


class LiveRow(QWidget):
    """One condition. It stays in place while its value changes."""

    def __init__(self, name):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 2, 0, 2)
        outer.setSpacing(1)
        line = QHBoxLayout()
        self.mark, self.detail, self.fix = QLabel(), label("", "small"), label("", "small", wrap=True)
        self.mark.setFixedWidth(20)
        self.detail.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        line.addWidget(self.mark)
        line.addWidget(label(name), 1)
        line.addWidget(self.detail)
        outer.addLayout(line)
        self.fix.setContentsMargins(26, 0, 0, 4)
        outer.addWidget(self.fix)

    def set(self, item):
        self.mark.setText(ICONS[MARKS[item["level"]]])
        self.mark.setStyleSheet(f"font-family: 'Segoe MDL2 Assets'; font-size: 14px; color: {TINTS[item['level']]};")
        self.detail.setText(item["detail"])
        self.fix.setText(item["fix"])
        self.fix.setVisible(bool(item["fix"]))


def paint(widget, level):
    widget.setStyleSheet(f"color: {TINTS[level]};" if level != "none" else "")


class DebugPage(QWidget):
    def __init__(self, send, record, copy):
        super().__init__()
        self.send, self.record, self.copy = send, record, copy
        self.watching, self.seen, self.rows, self.motor = False, None, {}, None
        self.token, self.until = None, 0.
        self.starting, self.free_at_start, self.last, self.copying = None, None, None, False
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)

        panel, inner = card()
        self.title, self.words = label("", "big"), label("", "muted", wrap=True)
        inner.addWidget(self.title)
        inner.addWidget(self.words)
        self.list = QVBoxLayout()
        self.list.setContentsMargins(0, 0, 6, 0)
        self.list.setAlignment(Qt.AlignmentFlag.AlignTop)
        holder = QWidget()
        holder.setLayout(self.list)
        inner.addWidget(scrolling(holder), 1)
        layout.addWidget(panel, 1)

        side = QVBoxLayout()
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(12)
        panel, inner = card("GPS")
        self.gps_title, self.gps_words = label("", "big"), label("", "muted", wrap=True)
        inner.addWidget(self.gps_title)
        inner.addWidget(self.gps_words)
        side.addWidget(panel)

        panel, inner = card("Motors")
        inner.addWidget(label("A single motor turns for 0.8 s at 8% power. Arming turns all four slowly. The flight battery must be plugged in.", "small", wrap=True))
        self.props = QCheckBox("The propellers are off and nobody touches the drone")
        self.props.toggled.connect(lambda _: self.draw_motors())
        inner.addWidget(self.props)
        grid = QGridLayout()
        grid.setSpacing(8)
        self.motor_buttons = {}
        for number, line, column in ((4, 0, 0), (1, 0, 1), (3, 1, 0), (2, 1, 1)):      # As seen from above, nose up.
            self.motor_buttons[number] = button(logic.MOTORS[number][0], lambda number=number: self.turn(number), tip="No GPS or arming needed. Use this to check the order and the direction.")
            grid.addWidget(self.motor_buttons[number], line, column)
        inner.addLayout(grid)
        self.arm_button = button("Arm in Guided for 4 seconds", lambda: self.turn(None, True),
                                 tip="Works once nothing on the left is red. It arms the same way as a mission. All four motors turn slowly, then it disarms. Moving any stick or switch stops it.")
        inner.addWidget(self.arm_button)
        line = QHBoxLayout()
        self.go_button = button("Arm now", self.go, "primary")
        self.stop_button = button("Stop", lambda: self.send("motor_stop"), "land")
        line.addWidget(self.go_button, 1)
        line.addWidget(self.stop_button, 1)
        inner.addLayout(line)
        self.motor_words = label("", "muted", wrap=True)
        inner.addWidget(self.motor_words)
        side.addWidget(panel)

        panel, inner = card("Record by hand")
        inner.addWidget(label("Propellers off. Hold the drone level, camera down, and walk slowly. Nothing is armed.", "small", wrap=True))
        self.record_button = button("Start recording", self.toggle_record, "primary")
        self.copy_button = button("Copy it to this PC", self.copy_last, tip="Into Documents, X500 Station, Recordings. It also makes a video.")
        line = QHBoxLayout()
        line.addWidget(self.record_button, 1)
        line.addWidget(self.copy_button, 1)
        inner.addLayout(line)
        self.record_words = label("", "muted", wrap=True)
        inner.addWidget(self.record_words)
        side.addWidget(panel)
        side.addStretch()
        holder = QWidget()
        holder.setLayout(side)
        area = scrolling(holder)
        area.setFixedWidth(410)
        layout.addWidget(area)
        self.may_turn = self.recording = False
        self.draw_motors()

    # Motors ----------------------------------------------------------------------------

    def turn(self, number, arm=False):
        self.motor = "checking" if arm else "turning"
        self.motor_words.setText("")
        self.draw_motors()
        self.send("motor", motor=number, arm=arm, props_off=self.props.isChecked())

    def go(self):
        token, self.token = self.token, None
        if token is None:
            return
        self.draw_motors()
        self.send("motor_go", token=token)

    def draw_motors(self):
        free = self.may_turn and self.motor is None and self.props.isChecked()
        for control in self.motor_buttons.values():
            control.setEnabled(free)
        self.arm_button.setEnabled(free and bool(self.seen and self.seen["ready"]))
        self.props.setEnabled(self.motor is None)
        self.go_button.setVisible(self.token is not None)
        self.stop_button.setVisible(self.motor is not None)

    # Recording -------------------------------------------------------------------------

    def toggle_record(self):
        if not self.recording:
            self.starting, self.free_at_start, self.last = time.monotonic(), None, None
        self.record(not self.recording)

    def copy_last(self):
        self.copying = True
        self.copy(self.last["folder"])

    def copied(self):
        self.copying = False

    # Events ----------------------------------------------------------------------------

    def on_event(self, event):
        if event["kind"] == "debug":
            self.seen = event
            for item in event["rows"]:
                if item["name"] not in self.rows:
                    self.rows[item["name"]] = LiveRow(item["name"])
                    self.list.addWidget(self.rows[item["name"]])
                self.rows[item["name"]].set(item)
        elif event["kind"] == "motor":
            stage = event["stage"]
            self.motor = None if stage == "done" else stage
            self.token, self.until = (event["token"], time.monotonic() + event["seconds"]) if stage == "ready" else (None, 0.)
            words, level = logic.motor_words(event)
            self.motor_words.setText(words)
            paint(self.motor_words, level)
            self.draw_motors()
        elif event["kind"] == "recorded":
            self.last = event

    def failed(self, action, text):
        if action in ("motor", "motor_go") and self.motor:
            if action == "motor":
                self.motor = None
            self.motor_words.setText(text)
            paint(self.motor_words, "bad")
            self.draw_motors()
        if action in ("camera", "vision"):
            self.starting = None
        if action is None:
            self.copying = False

    def forget(self):
        self.watching, self.seen, self.motor, self.token, self.starting, self.last, self.copying = False, None, None, None, None, None, False
        self.props.setChecked(False)
        self.motor_words.setText("")
        self.rows = {}
        clear(self.list)

    def refresh(self, connected, state, visible, telemetry, everything, focused):
        pixhawk, busy = connected and bool(state.get("fc")), bool(state.get("mission"))
        want = visible and pixhawk and not busy
        if want != self.watching and not (want and state.get("motor")):
            self.watching = want
            if not want:
                self.seen = None
            if pixhawk and not busy:
                self.send("debug", on=want)
        if not visible or not pixhawk:
            self.props.setChecked(False)         # Ask again each time.
        if self.seen and pixhawk:
            bad = sum(r["level"] == "bad" for r in self.seen["rows"])
            look = sum(r["level"] == "warn" for r in self.seen["rows"])
            title, level = ("Ready to arm in Guided", "good") if self.seen["ready"] else (f"{bad} thing{'s' * (bad != 1)} still stop{'s' * (bad == 1)} arming", "bad")
            words = "These are the same limits a mission uses." + (f" Look at the {look} yellow line{'s' * (look != 1)} too." if look else "")
            gps = logic.gps_words(self.seen["gps"])
        else:
            title, level = "Before takeoff", "none"
            words = "Reading from the Pixhawk…" if want else "Wait for the mission to finish." if busy else "Connect the Pi and the Pixhawk first."
            gps = "Not known", "Needs the Pixhawk.", "none"
        self.title.setText(title)
        self.words.setText(words)
        paint(self.title, level)
        self.gps_title.setText(gps[0])
        self.gps_words.setText(gps[1])
        paint(self.gps_title, gps[2])
        self.may_turn = pixhawk and not busy and not telemetry.get("armed")
        if self.token and time.monotonic() > self.until:
            self.token = None
        self.draw_motors()
        self.draw_recording(connected and not busy and not state.get("motor"), state, everything, focused)

    def draw_recording(self, free, state, telemetry, focused):
        self.recording = bool(state.get("recording")) and not state.get("mission")
        if self.recording:
            self.starting = None
        waiting = self.starting is not None and time.monotonic() - self.starting < 20
        self.record_button.setEnabled(free and not waiting)
        self.record_button.setText("Starting…" if waiting else "Stop and save" if self.recording else "Start recording")
        self.copy_button.setEnabled(free and self.last is not None and not self.recording and not self.copying)
        self.copy_button.setText("Copying…" if self.copying else "Copy it to this PC")
        seconds, left, level = telemetry.get("recording_s") or 0, telemetry.get("free_mb"), "none"
        if self.recording:
            self.free_at_start = left if self.free_at_start is None else self.free_at_start
            words = f"Recording, {int(seconds) // 60}:{int(seconds) % 60:02d}. " + logic.room_words(left, None if None in (left, self.free_at_start) else self.free_at_start - left, seconds)
            if telemetry.get("camera_error"):
                words, level = f"The camera stopped: {telemetry['camera_error']}", "bad"
            elif not state.get("fc"):
                words, level = words + " Without the Pixhawk: only pictures, no tilt, heading, height or GPS.", "warn"
        elif self.last:
            summary = self.last["summary"]
            words = f"Saved {summary.get('frames', 0)} pictures." + (" Open Report to compare the camera's path with GPS." if state.get("fc") else "")
            if summary.get("records_dropped"):
                words, level = words + f" {summary['records_dropped']} could not be written in time.", "warn"
        elif not free:
            words = "Connect the Pi first." if not state else "Wait until the drone is free."
        else:
            words = "" if focused else "Tip: fix the focus on the Camera page first, or the picture may go soft."
        self.record_words.setText(words)
        paint(self.record_words, level)
