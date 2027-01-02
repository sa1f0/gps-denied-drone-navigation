"""Level a gimbal of two servos: the camera's picture with rings in degrees, and buttons that move each servo a little."""
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QMessageBox, QScrollArea, QVBoxLayout, QWidget

from .theme import BG, GOOD, WARN
from .widgets import Video, button, card, label

NAMES = dict(roll="Left and right servo", pitch="Forward and back servo")
HOW = ("1. Put a phone on the floor under the camera, screen off. Its level app must say the floor is flat there.\n"
       "2. Find the camera's own lens in the black glass. Turn the lights on if you can't see it.\n"
       "3. Press − and + until the lens is in the middle of the cross. The camera then looks straight down.\n"
       "4. Pick the drone up and lean it about 15° each way. The lens must stay near the cross.")
TIPS = ("If the picture moves away much faster than you lean the drone, tick Turns the wrong way. "
        "If it moves a little the way the drone leans, add to the movement for 1°. If it moves the other way, take some off.")
STEPS = (-20, -3, 3, 20)


class ServoCard(QWidget):
    def __init__(self, axis, changed):
        super().__init__()
        self.axis, self.changed, self.now = axis, changed, None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        panel, inner = card(NAMES[axis])
        line = QHBoxLayout()
        self.buttons = [button({-20: "− −", -3: "−", 3: "+", 20: "+ +"}[step], lambda step=step: self.change(middle=self.now["middle"] + step),
                               tip=f"{abs(step)} µs, about {abs(step) / 10:g}°") for step in STEPS]
        for item in self.buttons:
            line.addWidget(item)
        inner.addLayout(line)
        self.place = label("", "small")
        inner.addWidget(self.place)
        line = QHBoxLayout()
        self.gains = [button("−", lambda: self.change(per_degree=round(self.now["per_degree"] - .25, 2))),
                      button("+", lambda: self.change(per_degree=round(self.now["per_degree"] + .25, 2)))]
        self.gain = label("", "muted")
        line.addWidget(self.gain, 1)
        for item in self.gains:
            item.setFixedWidth(44)
            line.addWidget(item)
        inner.addLayout(line)
        self.reverse = QCheckBox("Turns the wrong way")
        self.reverse.toggled.connect(lambda on: self.change(reverse=on))
        inner.addWidget(self.reverse)
        outer.addWidget(panel)

    def change(self, **values):
        if self.now:
            self.now = self.now | values
            self.show_now()
            self.changed(self.axis)

    def set(self, now):
        self.now = now
        self.show_now()

    def show_now(self):
        self.place.setText(f"Output {self.now['output']}, straight down at {self.now['middle']:.0f} µs")
        self.gain.setText(f"Movement for 1°: {self.now['per_degree']:.2f} µs")
        with QSignalBlocker(self.reverse):
            self.reverse.setChecked(self.now["reverse"])


class GimbalWindow(QWidget):
    def __init__(self, send, hfov_deg, levelled):
        super().__init__()
        self.send, self.hfov_deg, self.levelled = send, hfov_deg, levelled
        self.found, self.waiting, self.changed_axes, self.can = None, False, [], False
        self.setObjectName("page")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setStyleSheet(f"QWidget#page {{ background: {BG}; }}")
        self.setWindowTitle("Level the gimbal")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 14, 0, 14)
        self.video = Video()
        layout.addWidget(self.video, 1)
        side = QVBoxLayout()
        side.setContentsMargins(14, 0, 14, 0)
        side.setSpacing(10)
        side.addWidget(label("Level the gimbal", "big"))
        self.words = label("", wrap=True)
        side.addWidget(self.words)

        self.setup, inner = card("Set up the two servos")
        inner.addWidget(label("Choose the Pixhawk output each servo is plugged into. Outputs 9 to 16 are the ones marked AUX or FMU. "
                              "Power the servos from a separate 5 V supply that shares the Pixhawk's ground: its outputs give no power.", "small", wrap=True))
        self.boxes = {}
        for axis, name in NAMES.items():
            line, box = QHBoxLayout(), QComboBox()
            line.addWidget(label(name, "muted"), 1)
            line.addWidget(box)
            inner.addLayout(line)
            self.boxes[axis] = box
        self.setup_button = button("Save and restart the Pixhawk…", self.set_up, "primary")
        inner.addWidget(self.setup_button)
        side.addWidget(self.setup)

        self.how = label(HOW, "small", wrap=True)
        side.addWidget(self.how)
        self.cards = {axis: ServoCard(axis, self.turned) for axis in NAMES}
        for item in self.cards.values():
            side.addWidget(item)
        self.tips = label(TIPS, "small", wrap=True)
        side.addWidget(self.tips)
        self.done_button = button("It stays level: use it for vision", self.finish, "primary")
        self.again_button = button("Use other outputs", lambda: self.show_part(False))
        side.addWidget(self.done_button)
        side.addWidget(self.again_button)
        side.addWidget(button("Close", self.close))
        side.addStretch()
        holder, scroll = QWidget(), QScrollArea()
        holder.setLayout(side)
        scroll.setWidget(holder)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(372)
        layout.addWidget(scroll)
        self.show_part(None)

    def start(self):
        self.found, self.waiting, self.changed_axes = None, True, []
        self.video.rings = self.hfov_deg()
        self.show_part(None)
        self.tell("Reading the servos' settings…")
        self.send("gimbal")

    def show_part(self, ready):
        """True: level it. False: choose the outputs. None: neither yet."""
        self.setup.setVisible(ready is False)
        for item in (self.how, self.tips, self.done_button, self.again_button, *self.cards.values()):
            item.setVisible(ready is True)
        if ready is False:
            self.tell("The Pixhawk isn't set up for this gimbal yet." if not self.found["ready"] else "Choose the outputs.")

    def tell(self, text, colour=None):
        self.words.setText(text)
        self.words.setStyleSheet(f"color: {colour};" if colour else "")

    def set_up(self):
        roll, pitch = (self.boxes[axis].currentData() for axis in NAMES)
        if roll == pitch:
            return self.tell("Choose a different output for each servo.", WARN)
        if QMessageBox.question(self, "Set up the gimbal?", f"Left and right on output {roll}, forward and back on output {pitch}.\n\n"
                                "The servos will move and the Pixhawk restarts. Keep fingers and wires clear of the gimbal. "
                                "The old settings are kept on the Pi.") != QMessageBox.StandardButton.Yes:
            return
        self.waiting = True
        self.tell("Saving, then restarting the Pixhawk. This takes up to a minute…")
        self.send("gimbal_setup", roll=roll, pitch=pitch)
        self.refresh(self.can)

    def turned(self, axis):
        if axis not in self.changed_axes:
            self.changed_axes.append(axis)
        self.send_next()

    def send_next(self):
        """One change at a time, always with the newest numbers, so quick presses can't pile up."""
        if self.waiting or not self.changed_axes:
            return
        axis = self.changed_axes.pop(0)
        now, self.waiting = self.cards[axis].now, True
        self.send("gimbal_turn", axis=axis, middle=now["middle"], per_degree=now["per_degree"], reverse=now["reverse"])

    def finish(self):
        self.levelled()
        self.close()

    def on_event(self, event):
        self.waiting = False
        if event["kind"] == "error":
            self.changed_axes = []
            self.tell(event["text"], WARN)
            if self.found:                     # Back to what the Pixhawk really holds.
                for axis, item in self.cards.items():
                    if self.found["axes"][axis]:
                        item.set(self.found["axes"][axis])
            return self.refresh(self.can)
        first, self.found = self.found is None or not self.found["ready"], event
        for axis, item in self.cards.items():
            if event["axes"][axis] and axis not in self.changed_axes:
                item.set(event["axes"][axis])
        if first or not event["ready"]:
            for axis, box in self.boxes.items():
                box.clear()
                for output in event["free"]:
                    box.addItem(str(output), output)
                used = (event["axes"][axis] or {}).get("output")
                place = box.findData(used) if used else min(box.findData(9) + list(NAMES).index(axis), box.count() - 1)
                box.setCurrentIndex(max(0, place))
            self.show_part(event["ready"])
        if event["ready"]:
            self.tell("Each press is saved on the Pixhawk at once.", GOOD)
        self.refresh(self.can)
        self.send_next()

    def refresh(self, can, camera=None):
        self.can = can
        for item in self.cards.values():
            item.setEnabled(can)
        self.setup_button.setEnabled(can and not self.waiting and self.boxes["roll"].count() > 1)
        if camera is False:
            self.video.clear("Start the camera on the Camera page")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.close()
