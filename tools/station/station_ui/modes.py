"""The Modes page: what each Pixhawk mode does, its settings, and the transmitter's mode switch."""
from datetime import datetime
import json
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QComboBox, QDoubleSpinBox, QGridLayout, QHBoxLayout, QMessageBox, QPushButton, QScrollArea,
                               QVBoxLayout, QWidget)

from localnav import flight_modes as fm

from .theme import GOOD, MUTED, WARN
from .widgets import button, card, label


class NumberBox(QDoubleSpinBox):
    """Scrolling the page must never change a flight setting, so the wheel is ignored."""

    def wheelEvent(self, event):
        event.ignore()


class ChoiceBox(QComboBox):
    def wheelEvent(self, event):
        event.ignore()


class SettingRow(QWidget):
    edited = Signal(str, object)      # The new stored value, or None when it is back to the Pixhawk's.

    def __init__(self, setting):
        super().__init__()
        self.setting, self.stored, self.last = setting, None, 0.
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 4)
        words = QVBoxLayout()
        words.setSpacing(1)
        self.title, self.note = label(setting.title), label(setting.note, "small", wrap=True)
        self.note.setVisible(bool(setting.note))
        words.addWidget(self.title)
        words.addWidget(self.note)
        layout.addLayout(words, 1)
        self.box = NumberBox()
        self.box.setKeyboardTracking(False)
        self.box.setDecimals(1)
        self.box.setSingleStep(setting.step)
        self.box.setSuffix(f" {setting.unit}" if setting.unit != "°" else "°")
        self.box.setFixedWidth(150)
        if setting.zero:
            self.box.setSpecialValueText(setting.zero.capitalize())
        self.box.setToolTip(f"{setting.name} on the Pixhawk. {setting.low:g} to {setting.high:g} {setting.unit}"
                            + (f", or 0 for {setting.zero}" if setting.zero else ""))
        self.box.valueChanged.connect(self.changed)
        layout.addWidget(self.box)

    def show(self, stored, edit):
        """`stored` is the Pixhawk's value and `edit` the one waiting to be saved, if any."""
        self.stored = stored
        s, value = self.setting, stored if edit is None else edit
        self.box.setEnabled(stored is not None)
        self.box.blockSignals(True)
        shown = [v * s.scale for v in (stored, edit) if v is not None]
        self.box.setRange(min([0. if s.zero else s.low, *shown]), max([s.high, *shown]))
        self.box.setValue(0. if value is None else value * s.scale)
        self.last = self.box.value()
        self.box.blockSignals(False)
        self.mark(edit is not None)

    def mark(self, changed):
        self.title.setText(self.setting.title + (f"  (was {show_value(self.setting.name, self.stored)})" if changed else ""))
        self.title.setStyleSheet(f"color: {WARN};" if changed else "")

    def changed(self, value):
        s = self.setting
        if s.zero and 0 < value < s.low:     # Nothing is allowed between "special" and the lowest value.
            value = s.low if value > self.last or self.last == 0 else 0.
            self.box.blockSignals(True)
            self.box.setValue(value)
            self.box.blockSignals(False)
        self.last = value
        same = self.stored is not None and abs(value - round(self.stored * s.scale, 1)) < .05
        self.mark(not same)
        self.edited.emit(s.name, None if same else round(value / s.scale, 6))


def show_value(name, value):
    if value is None:
        return "unknown"
    if name in fm.SWITCH:
        return fm.mode_title(value)
    s = fm.SETTINGS[name]
    return s.zero if s.zero and value == 0 else f"{value * s.scale:g} {s.unit}".replace(" °", "°")


def show_name(name):
    return f"Switch {slot_name(name).lower()}" if name in fm.SWITCH else fm.SETTINGS[name].title


def slot_name(name):
    return f"Position {fm.THREE[name]}" if name in fm.THREE else f"Slot {name[-1]}"


class ModesPage(QWidget):
    def __init__(self, send, store=None):
        """`store` is the file that keeps the pilot's own defaults on this computer. The demo has none."""
        super().__init__()
        self.send, self.store, self.defaults = send, Path(store) if store else None, {}
        try:
            self.defaults = json.loads(self.store.read_text(encoding="utf-8")) if self.store else {}
        except (OSError, ValueError):
            pass
        self.values, self.edits, self.busy, self.asked, self.live = {}, {}, False, False, False
        self.position, self.seen = None, set(fm.THREE)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)

        panel, inner = card("Flight modes")
        self.group, self.buttons = QButtonGroup(self), {}
        for name, mode in fm.MODES.items():
            item = QPushButton(f"{mode.title}\n{mode.short}")
            item.setObjectName("mode")
            item.setCheckable(True)
            item.clicked.connect(lambda _, name=name: self.choose(name))
            self.group.addButton(item)
            inner.addWidget(item)
            self.buttons[name] = item
        inner.addStretch()
        panel.setFixedWidth(250)
        layout.addWidget(panel)

        panel, inner = card()
        head = QHBoxLayout()
        self.title, self.gps = label("", "big"), label("", "muted")
        head.addWidget(self.title)
        head.addWidget(self.gps, 1)
        self.use = button("Use this mode", lambda: self.send("mode", name=self.mode), tip="Only while disarmed. In the air, use the transmitter.")
        head.addWidget(self.use)
        inner.addLayout(head)
        self.text, self.warning = label("", wrap=True), label("", wrap=True)
        self.warning.setStyleSheet(f"color: {WARN};")
        inner.addWidget(self.text)
        inner.addWidget(self.warning)
        self.settings_title = label("Settings on the Pixhawk", "title")
        inner.addSpacing(8)
        inner.addWidget(self.settings_title)
        self.empty = label("", "muted", wrap=True)
        inner.addWidget(self.empty)
        holder = QWidget()
        rows = QVBoxLayout(holder)
        rows.setContentsMargins(0, 0, 8, 0)
        rows.setSpacing(0)
        self.rows = {}
        for name, setting in fm.SETTINGS.items():
            line = self.rows[name] = SettingRow(setting)
            line.edited.connect(self.edit)
            rows.addWidget(line)
        rows.addStretch()
        scroll = QScrollArea()
        scroll.setWidget(holder)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner.addWidget(scroll, 1)
        self.shared = label("", "small", wrap=True)
        inner.addWidget(self.shared)
        layout.addWidget(panel, 1)

        side = QVBoxLayout()
        side.setSpacing(12)
        panel, inner = card("Mode switch on the transmitter")
        self.switch_words = label("", "small", wrap=True)
        inner.addWidget(self.switch_words)
        grid = QGridLayout()
        grid.setVerticalSpacing(7)
        self.switches, self.marks = {}, {}
        for index, name in enumerate(fm.SWITCH):
            self.marks[name], box = label(slot_name(name), "muted"), ChoiceBox()
            self.marks[name].setToolTip(f"{name} on the Pixhawk")
            for mode in fm.MODES.values():
                box.addItem(mode.title, mode.number)
            box.activated.connect(lambda _, name=name, box=box: self.edit(name, box.currentData()))
            grid.addWidget(self.marks[name], index, 0)
            grid.addWidget(box, index, 1)
            self.switches[name] = box
        grid.setColumnStretch(1, 1)
        inner.addLayout(grid)
        self.other = label("", "small", wrap=True)
        inner.addWidget(self.other)
        side.addWidget(panel)
        panel, inner = card("My defaults")
        self.default_words = label("", "small", wrap=True)
        inner.addWidget(self.default_words)
        self.keep_button = button("Keep current", self.keep, tip="Remember what is on the Pixhawk now as your defaults, on this computer.")
        self.restore_button = button("Go back", self.restore, tip="Fill in your defaults. Nothing changes until you save to the Pixhawk.")
        line = QHBoxLayout()
        line.addWidget(self.keep_button)
        line.addWidget(self.restore_button)
        inner.addLayout(line)
        side.addWidget(panel)
        panel, inner = card("Changes to save")
        self.list = label("", "muted", wrap=True)
        self.list.setAlignment(Qt.AlignmentFlag.AlignTop)
        inner.addWidget(self.list, 1)
        self.save_button = button("Save to the Pixhawk…", self.save, "primary")
        self.undo_button = button("Undo", self.undo)
        self.read_button = button("Read again", self.read)
        inner.addWidget(self.save_button)
        line = QHBoxLayout()
        line.addWidget(self.undo_button)
        line.addWidget(self.read_button)
        inner.addLayout(line)
        side.addWidget(panel, 1)
        holder = QWidget()
        holder.setLayout(side)
        side.setContentsMargins(0, 0, 0, 0)
        holder.setFixedWidth(310)
        layout.addWidget(holder)
        self.choose("LOITER")
        self.redraw()

    # What the pilot does ---------------------------------------------------------------

    def choose(self, name):
        self.mode, mode = name, fm.MODES[name]
        self.buttons[name].setChecked(True)
        self.title.setText(mode.title)
        self.gps.setText("needs GPS" if mode.gps else "works without GPS")
        self.text.setText(mode.text)
        self.warning.setText(mode.warning)
        self.warning.setVisible(bool(mode.warning))
        self.redraw()

    def edit(self, name, value):
        stored = self.values.get(name)
        if value is None or (stored is not None and fm.same(value, stored)):
            self.edits.pop(name, None)
        else:
            self.edits[name] = value
        self.redraw(rows=False)

    def undo(self):
        self.edits.clear()
        self.redraw()

    def differences(self):
        """Settings whose value on the Pixhawk is not the pilot's default: {name: default}."""
        return {n: v for n, v in self.defaults.get("values", {}).items() if self.values.get(n) is not None and not fm.same(v, self.values[n])}

    def keep(self):
        if self.defaults and self.differences():
            lines = "\n".join(f"{show_name(n)}: {show_value(n, v)} → {show_value(n, self.values[n])}" for n, v in self.differences().items())
            if QMessageBox.question(self, "Replace your defaults?", f"{lines}\n\nReplace your saved defaults with what is on the Pixhawk now?"
                                    ) != QMessageBox.StandardButton.Yes:
                return
        values = {n: self.values[n] for n in (*fm.SETTINGS, *fm.SWITCH) if self.values.get(n) is not None}
        self.defaults = dict(saved=f"{datetime.now():%d %b %Y, %H:%M}", values=values)
        if self.store:
            self.store.parent.mkdir(parents=True, exist_ok=True)
            self.store.write_text(json.dumps(self.defaults, indent=2), encoding="utf-8")
        self.redraw()

    def restore(self):
        """Put the defaults in the list of changes. The pilot still has to save them."""
        self.edits = {n: v for n, v in self.differences().items() if fm.problem(n, v) is None}
        self.redraw()

    def read(self):
        self.busy = self.asked = True
        self.redraw()
        self.send("mode_settings")

    def problem(self):
        for name, value in self.edits.items():
            if wrong := fm.problem(name, value):
                return wrong
        if any(name in fm.SWITCH for name in self.edits):
            return fm.switch_problem(self.values | self.edits)
        return None

    def save(self):
        lines = "\n".join(f"{show_name(n)}: {show_value(n, self.values.get(n))} → {show_value(n, v)}" for n, v in self.edits.items())
        words = (f"{lines}\n\nThese stay on the Pixhawk after you close the app. The old values are kept in a file on the Pi. "
                 "Test each change with a short, low flight. Save them?")
        if QMessageBox.question(self, "Change the Pixhawk's settings?", words) != QMessageBox.StandardButton.Yes:
            return
        self.busy = True
        self.redraw()
        self.send("save_mode_settings", changes=dict(self.edits), expected={n: self.values[n] for n in self.edits})

    # What the Pixhawk says -------------------------------------------------------------

    def opened(self):
        """Read the settings the first time the page is seen with a Pixhawk connected."""
        if self.live and not self.busy and not self.asked:
            self.read()

    def set_values(self, values):
        self.values, self.busy = values, False
        self.edits = {n: v for n, v in self.edits.items() if values.get(n) is not None and not fm.same(v, values[n])}
        self.redraw()

    def failed(self):
        self.busy = False
        self.redraw()

    def forget(self):
        self.values, self.edits, self.busy, self.asked = {}, {}, False, False
        self.redraw()

    def update_state(self, live, armed, mission, position, visible):
        """Called several times a second."""
        connected = live and not armed and not mission
        if (connected, position) != (self.live, self.position):
            self.live, self.position = connected, position
            if position:
                self.seen.add(f"FLTMODE{position}")
            self.redraw(rows=False)
        if visible:
            self.opened()

    def redraw(self, rows=True):
        mode, ready = fm.MODES[self.mode], bool(self.values) and not self.busy
        for name, line in self.rows.items():
            line.setVisible(ready and name in mode.settings)
            if rows:
                line.show(self.values.get(name), self.edits.get(name))
        self.use.setEnabled(self.live)
        self.empty.setText("Reading the settings from the Pixhawk…" if self.busy else "Nothing to set in this mode." if ready
                           else "Connect the Pixhawk while it is disarmed to see and change the settings.")
        self.empty.setVisible(not ready or not mode.settings)
        shared = sorted({other.title for other in fm.MODES.values() if other is not mode and set(other.settings) & set(mode.settings)})
        self.shared.setText(f"Some of these are also used by: {', '.join(shared)}.")
        self.shared.setVisible(ready and bool(shared))

        channel, position = self.values.get("FLTMODE_CH"), self.position
        self.switch_words.setText("Shown after the settings are read." if not self.values else "No switch channel is set on the Pixhawk." if not channel
                                  else f"Channel {channel:g}. Flip the switch and watch which position lights up." + ("" if position else " No transmitter signal now."))
        for index, name in enumerate(fm.SWITCH, 1):
            box, now = self.switches[name], self.edits.get(name, self.values.get(name))
            here = position == index
            self.marks[name].setText(f"{'●' if here else '○'} {slot_name(name)}")
            self.marks[name].setStyleSheet(f"color: {GOOD if here else WARN if name in self.edits else MUTED};")
            found = box.findData(int(now)) if now is not None else -1
            box.setPlaceholderText(fm.mode_title(now) if now is not None else "–")
            box.setCurrentIndex(found)
            box.setEnabled(ready and self.live and now is not None)
            for part in (box, self.marks[name]):
                part.setVisible(name in self.seen)
        jobs = [f"channel {n[2:-7]}: {fm.SWITCH_JOBS.get(int(v), f'function {int(v)}')}" for n, v in self.values.items() if n.endswith("_OPTION") and v]
        self.other.setText(f"Other switches: {'; '.join(jobs)}." if jobs else "")

        different = self.differences() if ready else {}
        if not self.defaults:
            words = "None yet. When the drone flies the way you like, keep its settings here."
        else:
            names = ", ".join(show_name(n).lower() for n in list(different)[:3]) + (f" and {len(different) - 3} more" if len(different) > 3 else "")
            words = f"Kept {self.defaults['saved']}." + ("" if not ready else f" Different now: {names}." if different else " The Pixhawk matches them.")
        self.default_words.setText(words)
        self.default_words.setStyleSheet(f"color: {WARN};" if different else "")
        self.keep_button.setEnabled(ready and (not self.defaults or bool(different)))
        self.restore_button.setEnabled(ready and self.live and bool(different))

        wrong = self.problem()
        lines = [f"{show_name(n)}: {show_value(n, self.values.get(n))} → {show_value(n, v)}" for n, v in self.edits.items()]
        self.list.setText("\n".join([*lines, *(["", wrong] if wrong else [])]) or "None.")
        self.save_button.setEnabled(self.live and ready and bool(self.edits) and wrong is None)
        self.undo_button.setEnabled(bool(self.edits) and not self.busy)
        self.read_button.setEnabled(self.live and not self.busy)
