"""The card on Setup that updates the Pixhawk and sets it up. It shows everything before anything changes."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QMessageBox, QProgressBar, QVBoxLayout, QWidget

from . import logic
from .theme import BAD, GOOD
from .widgets import button, card, label

STAY = "Keep the USB cable in and the Pi powered. If the laptop disconnects, the Pi finishes by itself."


class PixhawkSetup(QWidget):
    def __init__(self, send, config):
        super().__init__()
        self.send, self.config = send, config
        self.plan, self.busy = None, None                 # busy is None, "look" or "go".
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        panel, inner = card("Update and set up the Pixhawk")
        self.words = label("", "small", wrap=True)
        inner.addWidget(self.words)
        self.boxes = {}
        for key in ("firmware", *logic.SETUP_GROUPS):
            box = QCheckBox()
            box.toggled.connect(lambda _: self.show_details())
            box.hide()
            self.boxes[key] = box
            inner.addWidget(box)
        self.details = label("", "small", wrap=True)
        self.details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        inner.addWidget(self.details)
        self.safe = QCheckBox("The propellers are off and the flight battery is unplugged")
        self.safe.toggled.connect(lambda _: self.changed())
        inner.addWidget(self.safe)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        inner.addWidget(self.bar)
        self.result = label("", wrap=True)
        inner.addWidget(self.result)
        self.look_button = button("See what it needs", self.look, tip="Reads only. Nothing changes.")
        self.go_button = button("Start…", self.go, "primary")
        inner.addWidget(self.look_button)
        inner.addWidget(self.go_button)
        outer.addWidget(panel)
        self.connected, self.idle = False, False
        self.changed()

    def look(self):
        self.busy, self.plan = "look", None
        self.result.setText("")
        self.changed()
        self.send("setup_look", config=self.config())

    def chosen(self):
        return [k for k, box in self.boxes.items() if self.plan and box.isEnabled() and box.isChecked()]

    def go(self):
        chosen = self.chosen()
        if QMessageBox.question(self, "Change the Pixhawk?", logic.setup_question(self.plan, chosen)) != QMessageBox.StandardButton.Yes:
            return
        plan, self.plan, self.busy = self.plan, None, "go"
        self.bar.setRange(0, 0)
        self.send("setup_go", token=plan["token"], firmware="firmware" in chosen, groups=[k for k in chosen if k != "firmware"])
        self.changed()

    def forget(self):
        """The Pi disconnected."""
        if self.busy == "go":
            self.result.setText("The laptop disconnected, but the Pi carries on. Connect again in two minutes and press See what it needs.")
        self.busy = self.plan = None
        self.safe.setChecked(False)
        self.changed()

    def failed(self, action, text):
        if action in ("setup_look", "setup_go") and self.busy:
            self.busy = None
            self.tell(text, BAD)
            self.changed()

    def tell(self, text, colour):
        self.result.setText(text)
        self.result.setStyleSheet(f"color: {colour};")

    def on_event(self, event):
        kind = event["kind"]
        if kind == "setup_plan":
            self.busy, self.plan = None, event
            for key, (text, able, ticked) in logic.setup_choices(event).items():
                box = self.boxes[key]
                box.setText(text)
                box.setEnabled(able)
                box.setChecked(ticked)
            self.show_details()
        elif kind == "setup":
            self.busy = "go"
            self.bar.setRange(0, 0 if event["share"] is None else 100)
            self.bar.setValue(round(100 * (event["share"] or 0)))
            self.words.setText(f"{event['words']}…  {STAY}")
        elif kind == "setup_done":
            self.busy = None
            words = "\n".join(event["done"])
            if event["ok"]:
                self.tell(f"{words}\nNext: Check everything, then a short GPS hover.", GOOD)
            else:
                self.tell(f"{words}\nIt stopped. {event['text']}\nPress See what it needs to go on.".strip(), BAD)
            self.safe.setChecked(False)
        self.changed()

    def show_details(self):
        self.details.setText(logic.setup_details(self.plan, self.chosen()) if self.plan else "")
        self.changed()

    def refresh(self, connected, state):
        now = connected, connected and not state.get("mission")
        if now != (self.connected, self.idle):
            self.connected, self.idle = now
            self.changed()

    def changed(self):
        planned = self.plan is not None and self.busy is None
        for box in self.boxes.values():
            box.setVisible(planned)
        for part in (self.details, self.safe, self.go_button):
            part.setVisible(planned)
        self.bar.setVisible(self.busy == "go")
        self.look_button.setText("Looking…" if self.busy == "look" else "See what it needs" if not self.plan else "Look again")
        self.look_button.setEnabled(self.idle and self.busy is None)
        chosen = self.chosen()
        self.go_button.setEnabled(self.idle and self.safe.isChecked() and bool(chosen))
        self.result.setVisible(bool(self.result.text()))
        if self.busy == "look":
            self.words.setText("Reading the firmware version and every setting…")
        elif planned:
            self.words.setText(logic.setup_words(self.plan))
        elif self.busy is None:
            self.words.setText("Installs the ArduCopter version our tests used, and the settings this project needs. You see every change first." if self.connected else "Connect to the Pi first.")
