"""The Report page: what happened in one flight, in plain words."""
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPainterPath, QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QListWidget, QScrollArea, QVBoxLayout, QWidget

from .theme import BG, LINE, MUTED, TEXT, VISION, WARN, color, font
from .widgets import CheckRow, PathView, button, card, label, painter, pen


class ApartChart(QWidget):
    """Distance between the camera's position and GPS over the flight."""

    def __init__(self):
        super().__init__()
        self.points = []
        self.setFixedHeight(130)

    def set(self, points):
        self.points = points
        self.update()

    def paintEvent(self, _):
        p = painter(self)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), 8, 8)
        p.fillPath(path, color(BG))
        p.setFont(font(11))
        if len(self.points) < 2:
            p.setPen(color(MUTED))
            return p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No vision in this recording")
        area = QRectF(44, 12, self.width() - 56, self.height() - 38)
        long, high = max(self.points[-1][0], .1), max(.6, 1.1 * max(v for _, v in self.points))
        spot = lambda t, v: QPointF(area.left() + max(0, t) / long * area.width(), area.bottom() - v / high * area.height())
        step = next(s for s in (.25, .5, 1, 2, 5, 10, 50, 1e9) if high / s <= 3.5)
        value = 0.
        while value <= high:
            p.setPen(pen(LINE, 1))
            p.drawLine(spot(0, value), spot(long, value))
            p.setPen(color(MUTED))
            p.drawText(QRectF(0, spot(0, value).y() - 8, 38, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{value:g} m")
            value += step
        p.setPen(pen(WARN, 1, 200, [5, 4]))
        p.drawLine(spot(0, .5), spot(long, .5))
        p.setPen(pen(VISION, 2))
        p.drawPolyline(QPolygonF([spot(*point) for point in self.points]))
        p.setPen(color(MUTED))
        p.drawText(QRectF(area.left(), area.bottom() + 4, area.width(), 18), Qt.AlignmentFlag.AlignLeft, "0 s")
        p.drawText(QRectF(area.left(), area.bottom() + 4, area.width(), 18), Qt.AlignmentFlag.AlignRight, f"{long:.0f} s")


class ReportPage(QWidget):
    def __init__(self, ask, reload):
        super().__init__()
        self.ask, self.names = ask, []
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)
        panel, inner = card("Recordings")
        self.list = QListWidget()
        self.list.itemDoubleClicked.connect(lambda _: self.show_selected())
        inner.addWidget(self.list, 1)
        self.show_button = button("Show report", self.show_selected, "primary")
        self.reload_button = button("Refresh", reload)
        line = QHBoxLayout()
        line.addWidget(self.reload_button)
        line.addWidget(self.show_button, 1)
        inner.addLayout(line)
        panel.setFixedWidth(270)
        layout.addWidget(panel)
        middle = QVBoxLayout()
        middle.setSpacing(12)
        panel, inner = card()
        self.title, self.words = label("No report yet", "big"), label("It appears here by itself after a flight. For an older one, choose a recording.", "muted", wrap=True)
        inner.addWidget(self.title)
        inner.addWidget(self.words)
        self.path = PathView()
        self.path.setToolTip("Blue is GPS. Orange is the camera's position, lined up with GPS at the start.")
        inner.addWidget(self.path, 1)
        middle.addWidget(panel, 1)
        panel, inner = card("Camera against GPS")
        self.chart = ApartChart()
        inner.addWidget(self.chart)
        inner.addWidget(label("Dashed: 0.5 m. GPS itself drifts by a metre or more over minutes, so a large value isn't always the camera's fault.", "small", wrap=True))
        middle.addWidget(panel)
        layout.addLayout(middle, 1)
        side = QVBoxLayout()
        side.setSpacing(12)
        panel, self.numbers = card("Numbers")
        side.addWidget(panel)
        panel, inner = card("Warnings")
        self.warnings = label("", "muted", wrap=True)
        self.warnings.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.warnings.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll = QScrollArea()
        scroll.setWidget(self.warnings)
        scroll.setWidgetResizable(True)
        inner.addWidget(scroll, 1)
        side.addWidget(panel, 1)
        holder = QWidget()
        holder.setLayout(side)
        side.setContentsMargins(0, 0, 0, 0)
        holder.setFixedWidth(400)
        layout.addWidget(holder)

    def set_sessions(self, rows):
        """`rows` holds (folder name, words) of recordings with flight data."""
        self.names = [name for name, _ in rows]
        self.list.clear()
        self.list.addItems([words for _, words in rows])

    def show_selected(self):
        if self.list.currentRow() >= 0:
            self.words.setText("Reading the recording…")
            self.ask(self.names[self.list.currentRow()])

    def failed(self, text):
        self.words.setText(text)

    def set_report(self, r):
        self.title.setText(("Flight" if r["flew"] else "Recording without a flight") + (", simulated" if r.get("simulated") else ""))
        self.words.setText(f"{r['seconds']:.0f} s, {r['distance_m']:.0f} m of path, up to {r['max_height_m']:.1f} m high by the Pixhawk. Folder {r['folder']}")
        self.path.reset()
        self.path.fc.extend(map(tuple, r["gps_path"]))
        self.path.vision.extend(map(tuple, r["vision_path"]))
        self.path.update()
        self.chart.set(r.get("apart") or [])
        while self.numbers.count() > 1:
            item = self.numbers.takeAt(1)
            if item.widget():
                item.widget().deleteLater()
        for row in r["rows"]:
            line = CheckRow(row["name"])
            line.set(row["ok"], "")
            self.numbers.addWidget(line)
            value = label(row["value"], "small", wrap=True)
            value.setContentsMargins(26, 0, 0, 4)
            self.numbers.addWidget(value)
        self.warnings.setText("\n\n".join(r["warnings"]) or "None.")
        self.warnings.setStyleSheet(f"color: {TEXT if r['warnings'] else MUTED};")
