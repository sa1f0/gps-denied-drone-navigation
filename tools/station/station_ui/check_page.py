"""The Check page: one button that looks over the whole drone, and a list that ticks itself while you move it."""
import time

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMessageBox, QScrollArea, QVBoxLayout, QWidget

from . import logic
from .theme import BAD, FAINT, GOOD, ICONS, WARN
from .widgets import CheckRow, button, card, label

TINTS = dict(good=GOOD, warn=WARN, bad=BAD, none=FAINT)
MARKS = dict(good="ok", warn="bad", bad="bad", none="none")


def clear(layout):
    while layout.count():
        item = layout.takeAt(0)
        if item.widget():
            item.widget().deleteLater()


class ResultRow(QWidget):
    """One result. What to do about it stands underneath."""

    def __init__(self, item):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 2, 0, 2)
        outer.setSpacing(1)
        line = QHBoxLayout()
        mark = QLabel(ICONS[MARKS[item["level"]]])
        mark.setFixedWidth(20)
        mark.setStyleSheet(f"font-family: 'Segoe MDL2 Assets'; font-size: 14px; color: {TINTS[item['level']]};")
        line.addWidget(mark)
        line.addWidget(label(item["name"], wrap=len(item["name"]) > 40), 1)
        detail = label(item["detail"], "small")
        detail.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        line.addWidget(detail)
        outer.addLayout(line)
        if item["fix"]:
            words = label(item["fix"], "small", wrap=True)
            words.setContentsMargins(26, 0, 0, 4)
            outer.addWidget(words)


def scrolling(widget):
    area = QScrollArea()
    area.setWidget(widget)
    area.setWidgetResizable(True)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    return area


class CheckPage(QWidget):
    def __init__(self, send, config):
        super().__init__()
        self.send, self.config = send, config
        self.running_since = self.result = None
        self.moving = False
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)
        left = QVBoxLayout()
        left.setSpacing(12)
        panel, inner = card()
        line = QHBoxLayout()
        words = QVBoxLayout()
        self.title, self.words = label("", "big"), label("", "muted", wrap=True)
        words.addWidget(self.title)
        words.addWidget(self.words)
        line.addLayout(words, 1)
        self.start_button = button("Check everything", self.start, "primary", "Reads only. Nothing is armed, moved or changed.")
        line.addWidget(self.start_button)
        inner.addLayout(line)
        left.addWidget(panel)
        self.columns = [QVBoxLayout(), QVBoxLayout()]
        holder = QWidget()
        both = QHBoxLayout(holder)
        both.setContentsMargins(0, 0, 6, 0)
        both.setSpacing(12)
        for column in self.columns:
            column.setSpacing(12)
            column.setAlignment(Qt.AlignmentFlag.AlignTop)
            both.addLayout(column, 1)
        left.addWidget(scrolling(holder), 1)
        layout.addLayout(left, 1)

        side = QVBoxLayout()
        side.setSpacing(12)
        panel, inner = card("Move it by hand")
        inner.addWidget(label("Propellers off. Each line ticks itself once the Pixhawk has seen the movement.", "small", wrap=True))
        self.hands_rows = {}
        self.hands_box = QVBoxLayout()
        inner.addLayout(self.hands_box)
        self.hands_words = label("", "muted", wrap=True)
        inner.addWidget(self.hands_words)
        self.hands_button = button("Start", self.toggle_hands)
        inner.addWidget(self.hands_button)
        side.addWidget(panel)
        panel, inner = card("Pixhawk settings")
        self.settings_words = label("", "small", wrap=True)
        inner.addWidget(self.settings_words)
        self.changed = QVBoxLayout()
        body = QWidget()
        body.setLayout(self.changed)
        self.changed.setContentsMargins(0, 0, 6, 0)
        self.changed.setAlignment(Qt.AlignmentFlag.AlignTop)
        inner.addWidget(scrolling(body), 1)
        self.good_button = button("Save these settings as good…", self.save_good, tip="Keeps a list on the Pi. Nothing is written to the Pixhawk.")
        inner.addWidget(self.good_button)
        side.addWidget(panel, 1)
        holder = QWidget()
        holder.setLayout(side)
        side.setContentsMargins(0, 0, 0, 0)
        holder.setFixedWidth(360)
        layout.addWidget(holder)

    def start(self):
        self.running_since = time.monotonic()
        self.moving = False
        self.send("check", config=self.config())

    def toggle_hands(self):
        self.moving = not self.moving
        self.hands_words.setText("")
        self.send("hands_on", on=self.moving)

    def save_good(self):
        if QMessageBox.question(self, "Save as good?", "Do this only when the drone last flew the way it should. Later checks will list every setting that differs from now.\n\n"
                                "Save these settings as good?") == QMessageBox.StandardButton.Yes:
            self.send("save_good")

    def forget(self):
        self.running_since = self.result = None
        self.moving = False
        for column in (*self.columns, self.changed, self.hands_box):
            clear(column)
        self.hands_rows = {}
        self.hands_words.setText("")

    def failed(self, action):
        if action == "check":
            self.running_since = None
        if action == "hands_on":
            self.moving = False

    def on_event(self, event):
        if event["kind"] == "check":
            self.running_since, self.result = None, event
            self.show_result(event)
        elif event["kind"] == "good_saved":
            clear(self.changed)
            self.result = dict(self.result or {}, good_saved="just now", changed=[])
        elif event["kind"] == "hands_on":
            for item in event["rows"]:
                if item["name"] not in self.hands_rows:
                    self.hands_rows[item["name"]] = CheckRow(item["name"])
                    self.hands_box.addWidget(self.hands_rows[item["name"]])
                self.hands_rows[item["name"]].set(True if item["ok"] else None, "" if item["ok"] else item["detail"])
            if event["finished"]:
                self.moving = False
                self.hands_words.setText("All of it works.")
            elif not event["rows"]:
                self.moving = False
                self.hands_words.setText("Stopped. The drone was armed or the Pixhawk left.")

    def show_result(self, event):
        for column in (*self.columns, self.changed):
            clear(column)
        weights = [0, 0]
        for name, rows in logic.check_groups(event["rows"]):
            panel, inner = card(name)
            for item in rows:
                inner.addWidget(ResultRow(item))
            shorter = weights.index(min(weights))
            weights[shorter] += 2 + sum(2 if r["fix"] else 1 for r in rows)
            self.columns[shorter].addWidget(panel)
        for name, before, now in event.get("changed") or []:
            text = lambda v: "missing" if v is None else f"{v:g}"
            self.changed.addWidget(label(f"{name}   {text(before)} → {text(now)}", "small"))

    def refresh(self, connected, state):
        idle, pixhawk = connected and not state.get("mission"), bool(state.get("fc"))
        running = self.running_since is not None
        self.start_button.setEnabled(idle and not running)
        self.start_button.setText("Checking…" if running else "Check everything")
        read = bool(self.result and self.result.get("settings_read")) and pixhawk
        self.hands_button.setEnabled(idle and read and not running)
        self.hands_button.setText("Stop" if self.moving else "Start")
        self.good_button.setEnabled(idle and read and not running)
        if running:
            title, words, level = "Checking…", "Leave the drone still and the sticks alone for a few seconds.", "none"
        elif self.result and "counts" in self.result:
            title, words, level = logic.check_summary(self.result)
        else:
            title, level = "Not checked yet", "none"
            words = "Put the drone on flat ground, switch the transmitter on and start the camera." if connected else "Connect to the Pi first."
        self.title.setText(title)
        self.title.setStyleSheet(f"color: {TINTS[level]};" if level != "none" else "")
        self.words.setText(words)
        r = self.result or {}
        self.settings_words.setText("" if not r.get("settings_read") else f"Read all {r['settings_read']} settings. " + (
            f"Compared with the state saved {r['good_saved']}." + (" Nothing differs." if not r.get("changed") else "") if r.get("good_saved") else "No good state saved yet."))
