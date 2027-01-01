"""Lens calibration: a chessboard on this screen, and advice beside it while you move the camera."""
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPolygonF
from PySide6.QtWidgets import QHBoxLayout, QProgressBar, QVBoxLayout, QWidget

from .theme import ACCENT, BG, GOOD, LINE, WARN, color
from .widgets import CheckRow, Video, button, label, painter, pen

SQUARES = 10, 7


class Board(QWidget):
    def paintEvent(self, _):
        p = painter(self)
        p.fillRect(self.rect(), color("#ffffff"))
        # Whole pixels, so every square is exactly the same size. One square of white stays around the board.
        ratio = self.devicePixelRatioF()
        side = int(min(self.width() / (SQUARES[0] + 2), self.height() / (SQUARES[1] + 2)) * ratio) / ratio
        left, top = round((self.width() - side * SQUARES[0]) / 2), round((self.height() - side * SQUARES[1]) / 2)
        p.setRenderHint(p.RenderHint.Antialiasing, False)
        for y in range(SQUARES[1]):
            for x in range(SQUARES[0]):
                if (x + y) % 2 == 0:
                    p.fillRect(QRectF(left + x * side, top + y * side, side, side), color("#000000"))


class Coverage(QWidget):
    """Which parts of the picture have held the board, and where it is now."""

    def __init__(self):
        super().__init__()
        self.cells, self.outline = [[0] * 6] * 4, []
        self.setFixedHeight(170)

    def set(self, cells, outline):
        self.cells, self.outline = cells, outline
        self.update()

    def paintEvent(self, _):
        p = painter(self)
        w, h = self.width() / len(self.cells[0]), self.height() / len(self.cells)
        for y, line in enumerate(self.cells):
            for x, done in enumerate(line):
                p.fillRect(QRectF(x * w + 1, y * h + 1, w - 2, h - 2), color(GOOD, 120) if done else color(LINE))
        if self.outline:
            p.setPen(pen(ACCENT, 3))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolygon(QPolygonF([QPointF(x * self.width(), y * self.height()) for x, y in self.outline]))


class LensWindow(QWidget):
    def __init__(self, send, hfov_deg, saved):
        super().__init__()
        self.send, self.hfov_deg, self.saved = send, hfov_deg, saved
        self.setObjectName("page")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setStyleSheet(f"QWidget#page {{ background: {BG}; }}")
        self.setWindowTitle("Calibrate the lens")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(Board(), 1)
        side = QVBoxLayout()
        side.setContentsMargins(16, 16, 16, 16)
        side.setSpacing(10)
        side.addWidget(label("Calibrate the lens", "big"))
        side.addWidget(label("The focus must stay locked, where this screen is sharp. The program corrects for the focus you fly with. Move the camera, not the screen, about 0.4–1 m away. "
                             "Turn the screen brightness up, and avoid reflections.", "small", wrap=True))
        self.video = Video(compact=True)
        self.video.setFixedHeight(180)
        side.addWidget(self.video)
        self.words = label("Point the camera at the whole board.", "big", wrap=True)
        self.words.setMinimumHeight(84)
        side.addWidget(self.words)
        self.bar = QProgressBar()
        self.bar.setFormat("%v of %m pictures")
        self.bar.setStyleSheet(f"QProgressBar {{ background: {LINE}; border: none; border-radius: 5px; text-align: center; }} "
                               f"QProgressBar::chunk {{ background: {ACCENT}; border-radius: 5px; }}")
        side.addWidget(self.bar)
        self.coverage_words = label("Parts of the picture covered (green)", "small")
        side.addWidget(self.coverage_words)
        self.coverage = Coverage()
        side.addWidget(self.coverage)
        self.results = QVBoxLayout()
        side.addLayout(self.results)
        side.addStretch()
        self.finish_button = button("Finish", self.finish, "primary")
        self.save_button = button("Save on the Pi and use it", lambda: self.send("save_calibration"), "primary")
        self.again_button = button("Start again", lambda: self.start(fresh=True))
        for item in (self.finish_button, self.save_button, self.again_button, button("Close", self.close)):
            side.addWidget(item)
        holder = QWidget()
        holder.setLayout(side)
        holder.setFixedWidth(352)       # The picture is 320 wide.
        layout.addWidget(holder)

    def start(self, fresh=False):
        """Carries on with an unfinished calibration, unless `fresh`."""
        while self.results.count():
            self.results.takeAt(0).widget().deleteLater()
        self.save_button.setVisible(False)
        for item in (self.finish_button, self.coverage, self.coverage_words, self.bar):
            item.setVisible(True)
        self.finish_button.setEnabled(False)
        self.bar.setRange(0, 16)
        self.bar.setValue(0)
        self.coverage.set([[0] * 6] * 4, [])
        self.words.setText("Point the camera at the whole board.")
        self.send("calibrate", on=True, hfov_deg=self.hfov_deg(), fresh=fresh)

    def finish(self):
        self.finish_button.setEnabled(False)
        self.words.setText("Working out the lens…")
        self.send("finish_calibration")

    def on_event(self, event):
        kind = event["kind"]
        if kind == "calibration" and self.finish_button.isVisible():
            self.words.setText(event["words"])
            self.words.setStyleSheet(f"font-size: 17px; color: {GOOD if event['seen'] else WARN};")
            self.bar.setRange(0, event["enough"])
            self.bar.setValue(min(event["photos"], event["enough"]))
            self.coverage.set(event["cells"], event["outline"])
            self.finish_button.setEnabled(event["ready"])
        elif kind == "calibrated":
            for item in (self.finish_button, self.coverage, self.coverage_words, self.bar):
                item.setVisible(False)      # Leaves room for the results on a small screen.
            for check in event["checks"]:
                line = CheckRow(check["name"])
                line.set(check["ok"], "")
                line.setToolTip(check["detail"])
                self.results.addWidget(line)
                self.results.addWidget(label(check["detail"], "small"))
            self.words.setText("Passed. Save it to use it." if event["passed"] else "Not good enough to fly with. Start again, and hold still for each picture.")
            self.words.setStyleSheet(f"font-size: 17px; color: {GOOD if event['passed'] else WARN};")
            self.save_button.setVisible(event["passed"])
        elif kind == "calibration_saved":
            self.saved()
            self.close()
        elif kind == "error":
            self.words.setText(event["text"])
            self.words.setStyleSheet(f"font-size: 17px; color: {WARN};")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.close()

    def closeEvent(self, event):
        self.send("calibrate", on=False)
        event.accept()
