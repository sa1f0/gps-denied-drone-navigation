"""Hand-drawn instruments and controls."""
from collections import deque
import math

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QImage, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget)

from .theme import (ACCENT, BAD, BG, FAINT, GOOD, GROUND, ICONS, LINE, MUTED, PANEL, RAISED, SKY, TEXT, VISION, WARN,
                    color, font, icon_font)


def painter(widget):
    p = QPainter(widget)
    p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
    return p


def pen(name, width=1., alpha=255, dash=None):
    value = QPen(color(name, alpha), width)
    value.setCapStyle(Qt.PenCapStyle.RoundCap)
    if dash:
        value.setDashPattern(dash)
    return value


def label(text="", kind=None, wrap=False):
    value = QLabel(text)
    if kind:
        value.setObjectName(kind)
    value.setWordWrap(wrap)
    return value


def card(title=None, layout=QVBoxLayout):
    frame = QFrame()
    frame.setObjectName("card")
    inner = layout(frame)
    inner.setContentsMargins(14, 12, 14, 12)
    inner.setSpacing(9)
    if title:
        inner.addWidget(label(title, "title"))
    return frame, inner


def button(text, slot, kind=None, tip=None):
    value = QPushButton(text)
    if kind:
        value.setObjectName(kind)
    if tip:
        value.setToolTip(tip)
    value.clicked.connect(lambda *_: slot())
    value.setCursor(Qt.CursorShape.PointingHandCursor)
    return value


class RailButton(QPushButton):
    def __init__(self, icon, text):
        super().__init__()
        self.icon, self.caption = ICONS[icon], text
        self.setObjectName("rail")
        self.setCheckable(True)
        self.setFixedSize(66, 62)
        self.setAccessibleName(text)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, event):
        super().paintEvent(event)
        p = painter(self)
        p.setPen(color(TEXT if self.isChecked() else MUTED))
        p.setFont(icon_font(20))
        p.drawText(QRectF(0, 9, self.width(), 26), Qt.AlignmentFlag.AlignCenter, self.icon)
        p.setFont(font(12))
        p.drawText(QRectF(0, 36, self.width(), 18), Qt.AlignmentFlag.AlignCenter, self.caption)
        if self.isChecked():
            p.fillRect(QRectF(0, 16, 3, self.height() - 32), color(ACCENT))


class Indicator(QWidget):
    """One status in the top bar: icon, name and value."""

    def __init__(self, icon, name):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(7)
        self.icon = QLabel(ICONS[icon])
        self.icon.setFont(icon_font(16))
        text = QVBoxLayout()
        text.setSpacing(1)
        text.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        self.value = label("—")
        text.addWidget(label(name, "small"))
        text.addWidget(self.value)
        layout.addWidget(self.icon)
        layout.addLayout(text)
        self.set(None)

    def set(self, value, level=None):
        self.value.setText("–" if value is None else str(value))
        self.value.setStyleSheet(f"color: {FAINT if value is None else TEXT};")
        tint = {None: FAINT if value is None else MUTED, True: GOOD, False: BAD, "warn": WARN}[level]
        self.icon.setStyleSheet(f"color: {tint}; font-family: 'Segoe MDL2 Assets'; font-size: 16px;")


class Attitude(QWidget):
    """Artificial horizon with a heading ring around it."""

    def __init__(self):
        super().__init__()
        self.roll = self.pitch = self.yaw = None
        self.setFixedSize(250, 250)

    def set(self, roll, pitch, yaw):
        self.roll, self.pitch, self.yaw = roll, pitch, yaw
        self.update()

    def paintEvent(self, _):
        p = painter(self)
        size = min(self.width(), self.height())
        p.translate(self.width() / 2, self.height() / 2)
        radius, inner = size / 2 - 2, size / 2 - 32
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color(BG))
        p.drawEllipse(QPointF(0, 0), radius, radius)
        live = self.roll is not None and self.pitch is not None
        clip = QPainterPath()
        clip.addEllipse(QPointF(0, 0), inner, inner)
        p.save()
        p.setClipPath(clip)
        if live:
            step = inner / 30   # pixels per degree
            p.rotate(-self.roll)
            p.translate(0, max(-60, min(60, self.pitch)) * step)
            p.fillRect(QRectF(-400, -800, 800, 800), color(SKY))
            p.fillRect(QRectF(-400, 0, 800, 800), color(GROUND))
            p.setPen(pen(TEXT, 2))
            p.drawLine(QPointF(-400, 0), QPointF(400, 0))
            p.setFont(font(10))
            for angle in range(-60, 61, 10):
                if angle:
                    half = 26 if angle % 20 == 0 else 14
                    y = -angle * step
                    p.setPen(pen(TEXT, 1.2, 190))
                    p.drawLine(QPointF(-half, y), QPointF(half, y))
                    if angle % 20 == 0:
                        p.drawText(QRectF(half + 4, y - 7, 30, 14), Qt.AlignmentFlag.AlignVCenter, str(abs(angle)))
        else:
            p.fillRect(QRectF(-400, -400, 800, 800), color(RAISED))
            p.setPen(color(MUTED))
            p.setFont(font(12))
            p.drawText(QRectF(-90, 20, 180, 24), Qt.AlignmentFlag.AlignCenter, "No attitude")
        p.restore()
        # Aircraft symbol
        p.setPen(pen(WARN, 3))
        p.drawPolyline(QPolygonF([QPointF(-44, 0), QPointF(-16, 0), QPointF(-8, 8)]))
        p.drawPolyline(QPolygonF([QPointF(44, 0), QPointF(16, 0), QPointF(8, 8)]))
        p.drawPoint(QPointF(0, 0))
        # Heading ring
        p.setPen(pen(LINE, 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(0, 0), radius, radius)
        yaw = self.yaw or 0
        for angle in range(0, 360, 15):
            p.save()
            p.rotate(angle - yaw)
            major = angle % 45 == 0
            p.setPen(pen(TEXT if major else FAINT, 1.4 if major else 1))
            p.drawLine(QPointF(0, -radius + 2), QPointF(0, -radius + (8 if major else 5)))
            if angle % 90 == 0:
                p.setPen(color(TEXT if self.yaw is not None else FAINT))
                p.setFont(font(12, True))
                p.drawText(QRectF(-15, -radius + 9, 30, 16), Qt.AlignmentFlag.AlignCenter, "NESW"[angle // 90])
            p.restore()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color(WARN))
        p.drawPolygon(QPolygonF([QPointF(0, -radius + 26), QPointF(-6, -radius + 36), QPointF(6, -radius + 36)]))
        box = QRectF(-26, inner - 26, 52, 20)
        p.setBrush(color(BG, 210))
        p.drawRoundedRect(box, 5, 5)
        p.setPen(color(TEXT))
        p.setFont(font(13, True))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, "–" if self.yaw is None else f"{self.yaw:03.0f}°")


class Reading(QWidget):
    """A number with its name and unit."""

    def __init__(self, name, unit, digits=2, tip=None):
        super().__init__()
        self.unit, self.digits = unit, digits
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(1)
        layout.addWidget(label(name, "small"))
        self.value = label("—", "big")
        layout.addWidget(self.value)
        if tip:
            self.setToolTip(tip)

    def set(self, value):
        shown = f"<span style='color:{FAINT}'>–</span>" if value is None else f"{value:.{self.digits}f}"
        self.value.setText(f"{shown}<span style='font-size:12px;color:{MUTED}'> {self.unit}</span>")


class Video(QWidget):
    """Camera picture with a crosshair and short notes drawn over it."""

    def __init__(self, compact=False):
        super().__init__()
        self.image, self.empty, self.notes, self.stale = None, "Camera is off", [], False
        self.crosshair, self.rings = True, None      # Rings: the lens's horizontal angle of view, to draw 1, 2 and 5 degrees.
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_jpeg(self, data):
        image = QImage.fromData(data, "JPG")
        if not image.isNull():
            self.image, self.stale = image, False
            self.update()

    def clear(self, text="Camera is off"):
        self.image, self.empty, self.notes = None, text, []
        self.update()

    def paintEvent(self, _):
        p = painter(self)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), 10, 10)
        p.setClipPath(path)
        p.fillRect(self.rect(), color("#06080a"))
        if self.image is None:
            p.setPen(color(FAINT))
            p.setFont(icon_font(40))
            p.drawText(QRectF(0, self.height() / 2 - 60, self.width(), 50), Qt.AlignmentFlag.AlignCenter, ICONS["camera"])
            p.setPen(color(MUTED))
            p.setFont(font(14))
            p.drawText(QRectF(0, self.height() / 2, self.width(), 30), Qt.AlignmentFlag.AlignCenter, self.empty)
            return
        size = QSize(self.image.size()).scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        target = QRectF((self.width() - size.width()) / 2, (self.height() - size.height()) / 2, size.width(), size.height())
        p.drawImage(target, self.image)
        if self.crosshair:
            c = target.center()
            for shade, width in (("#000000", 3.5), ("#ffffff", 1.4)):
                p.setPen(pen(shade, width, 170))
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    p.drawLine(QPointF(c.x() + 9 * dx, c.y() + 9 * dy), QPointF(c.x() + 26 * dx, c.y() + 26 * dy))
        if self.rings:
            p.setFont(font(11))
            for degrees in (1, 2, 5):
                size = target.width() / 2 * math.tan(math.radians(degrees)) / math.tan(math.radians(self.rings / 2))
                for shade, width in (("#000000", 3), ("#ffffff", 1.2)):
                    p.setPen(pen(shade, width, 150))
                    p.drawEllipse(target.center(), size, size)
                p.drawText(QPointF(target.center().x() + size * .72 + 3, target.center().y() - size * .72), f"{degrees}°")
        if self.stale:
            p.fillRect(target, color("#000000", 150))
            p.setPen(color(WARN))
            p.setFont(font(16, True))
            p.drawText(target, Qt.AlignmentFlag.AlignCenter, "Picture stopped")
        x, y = target.left() + 12, target.top() + 12
        p.setFont(font(12, True))
        for text, tint in self.notes:
            width = p.fontMetrics().horizontalAdvance(text) + 30
            box = QRectF(x, y, width, 24)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(color("#0a0d10", 205))
            p.drawRoundedRect(box, 6, 6)
            p.setBrush(color(tint))
            p.drawEllipse(QPointF(x + 12, y + 12), 4, 4)
            p.setPen(color(TEXT))
            p.drawText(box.adjusted(22, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter, text)
            x += width + 7


class PathView(QWidget):
    """Seen from above: the Pixhawk's position and the camera's, with a scale."""

    def __init__(self):
        super().__init__()
        self.fc, self.vision = deque(maxlen=3000), deque(maxlen=3000)
        self.offset, self.hold, self.resets = None, None, None
        self.lanes, self.place = [], None         # A search: the planned way and the crosshair.
        self.setMinimumHeight(170)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setToolTip("Blue is the Pixhawk's position. Orange is the camera's, lined up with it at the start.")

    def reset(self):
        self.fc.clear()
        self.vision.clear()
        self.offset = self.hold = self.resets = self.place = None
        self.lanes = []
        self.update()

    def add(self, fc=None, vision=None, resets=None):
        if resets != self.resets:
            self.resets = resets
        if fc is not None and None not in fc:
            self.fc.append(fc)
        if vision is not None and None not in vision:
            if self.offset is None:
                base = self.fc[-1] if self.fc else (0., 0.)
                self.offset = base[0] - vision[0], base[1] - vision[1]
            self.vision.append((vision[0] + self.offset[0], vision[1] + self.offset[1]))
        self.update()

    def paintEvent(self, _):
        p = painter(self)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), 8, 8)
        p.setClipPath(path)
        p.fillRect(self.rect(), color(BG))
        points = [*self.fc, *self.vision, *self.lanes]
        if points:
            norths, easts = [n for n, _ in points], [e for _, e in points]
            north, east = (min(norths) + max(norths)) / 2, (min(easts) + max(easts)) / 2
            span = max(1.5, 1.25 * max(max(norths) - min(norths), (max(easts) - min(easts)) * self.height() / self.width()))
        else:
            north = east = 0.
            span = 4.
        scale = self.height() / span
        spot = lambda n, e: QPointF(self.width() / 2 + (e - east) * scale, self.height() / 2 - (n - north) * scale)
        step = next(s for s in (.25, .5, 1, 2, 5, 10, 20, 50, 100, 1e6) if s * scale >= 34)
        p.setPen(pen(LINE, 1, 150))
        for k in range(-60, 61):
            n, e = (round(north / step) + k) * step, (round(east / step) + k) * step
            y, x = spot(n, 0).y(), spot(0, e).x()
            if 0 <= y <= self.height():
                p.drawLine(QPointF(0, y), QPointF(self.width(), y))
            if 0 <= x <= self.width():
                p.drawLine(QPointF(x, 0), QPointF(x, self.height()))
        if self.hold:
            p.setPen(pen(MUTED, 1.5, 255, [5, 4]))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(spot(*self.hold), .5 * scale, .5 * scale)
        if self.lanes:
            p.setPen(pen(MUTED, 1.5, 255, [4, 4]))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolyline(QPolygonF([spot(*point) for point in self.lanes]))
        for series, tint in ((self.fc, ACCENT), (self.vision, VISION)):
            if series:
                p.setPen(pen(tint, 2))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPolyline(QPolygonF([spot(*point) for point in series]))
                p.setPen(pen(BG, 2))
                p.setBrush(color(tint))
                p.drawEllipse(spot(*series[-1]), 5, 5)
        if self.place:
            middle = spot(*self.place)
            for width, tint in ((6, BG), (3, "#ffd23c")):
                p.setPen(pen(tint, width))
                p.drawLine(middle + QPointF(-9, 0), middle + QPointF(9, 0))
                p.drawLine(middle + QPointF(0, -9), middle + QPointF(0, 9))
        p.setFont(font(11))
        p.setPen(color(MUTED))
        p.drawText(QRectF(8, self.height() - 22, 100, 16), Qt.AlignmentFlag.AlignVCenter, f"Grid {step:g} m")
        p.drawText(QRectF(self.width() - 40, 6, 32, 16), Qt.AlignmentFlag.AlignRight, "N ↑")
        x = 8
        for name, tint, shown in (("Pixhawk", ACCENT, self.fc), ("Camera", VISION, self.vision)):
            if shown:
                p.fillRect(QRectF(x, 13, 14, 3), color(tint))
                p.setPen(color(TEXT))
                p.drawText(QRectF(x + 19, 6, 70, 16), Qt.AlignmentFlag.AlignVCenter, name)
                x += 80


class SlideToLaunch(QWidget):
    """Drag the handle all the way across, like QGroundControl. A click can't trigger it."""
    launched = Signal()

    def __init__(self):
        super().__init__()
        self.position, self.grab, self.text = 0., None, "Slide to arm and take off"
        self.setFixedHeight(54)
        self.setMinimumWidth(340)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def reset(self):
        self.position, self.grab = 0., None
        self.update()

    def travel(self):
        return max(1., self.width() - 54)

    def mousePressEvent(self, event):
        x = event.position().x()
        if self.position * self.travel() <= x <= self.position * self.travel() + 54:
            self.grab = x - self.position * self.travel()

    def mouseMoveEvent(self, event):
        if self.grab is not None:
            self.position = min(1., max(0., (event.position().x() - self.grab) / self.travel()))
            self.update()

    def mouseReleaseEvent(self, _):
        if self.grab is not None:
            done = self.position > .97
            self.reset()
            if done:
                self.launched.emit()

    def paintEvent(self, _):
        p = painter(self)
        p.setPen(pen(WARN, 1.5))
        p.setBrush(color(BG))
        p.drawRoundedRect(QRectF(1, 1, self.width() - 2, 52), 26, 26)
        p.setPen(Qt.PenStyle.NoPen)
        x = self.position * self.travel()
        p.setBrush(color(WARN, 70))
        p.drawRoundedRect(QRectF(2, 2, x + 50, 50), 25, 25)
        p.setPen(color(TEXT, max(0, int(255 * (1 - 1.6 * self.position)))))
        p.setFont(font(15, True))
        p.drawText(self.rect().adjusted(50, 0, -10, 0), Qt.AlignmentFlag.AlignCenter, self.text)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color(WARN))
        p.drawEllipse(QPointF(x + 27, 27), 22, 22)
        p.setPen(pen("#17120a", 3))
        for dx in (-4, 4):
            p.drawPolyline(QPolygonF([QPointF(x + 24 + dx, 20), QPointF(x + 30 + dx, 27), QPointF(x + 24 + dx, 34)]))


class Meter(QWidget):
    """A bar with a mark for the best value seen, used while focusing."""

    def __init__(self, name):
        super().__init__()
        self.name, self.value, self.best = name, None, 0.
        self.setFixedHeight(40)

    def set(self, value):
        self.value = value
        if value is not None:
            self.best = max(self.best, value)
        self.update()

    def reset(self):
        self.value, self.best = None, 0.
        self.update()

    def paintEvent(self, _):
        p = painter(self)
        p.setFont(font(12))
        p.setPen(color(MUTED))
        p.drawText(QRectF(0, 0, self.width(), 18), Qt.AlignmentFlag.AlignLeft, self.name)
        shown = "—" if self.value is None else f"{self.value:.0f}  (best {self.best:.0f})"
        p.setPen(color(TEXT))
        p.drawText(QRectF(0, 0, self.width(), 18), Qt.AlignmentFlag.AlignRight, shown)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color(LINE))
        p.drawRoundedRect(QRectF(0, 24, self.width(), 8), 4, 4)
        if self.value is not None and self.best > 0:
            share = self.value / self.best
            p.setBrush(color(GOOD if share > .9 else WARN if share > .6 else BAD))
            p.drawRoundedRect(QRectF(0, 24, max(8, self.width() * share), 8), 4, 4)


class Histogram(QWidget):
    def __init__(self):
        super().__init__()
        self.values = None
        self.setFixedHeight(70)
        self.setToolTip("How many dark (left) and bright (right) pixels the picture has.")

    def set(self, values):
        self.values = values
        self.update()

    def paintEvent(self, _):
        p = painter(self)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), 6, 6)
        p.fillPath(path, color(BG))
        if not self.values:
            return
        top, width = max(max(self.values), .12), (self.width() - 8) / len(self.values)
        for index, value in enumerate(self.values):
            edge = index in (0, len(self.values) - 1) and value > .05
            height = (self.height() - 8) * value / top
            p.fillRect(QRectF(4 + index * width, self.height() - 4 - height, width - 1, height), color(WARN if edge else MUTED))


class CheckRow(QWidget):
    def __init__(self, name):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.mark = QLabel()
        self.mark.setFixedWidth(20)
        self.detail = label("", "small")
        self.detail.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.mark)
        layout.addWidget(label(name))
        layout.addStretch()
        layout.addWidget(self.detail)

    def set(self, ok, detail):
        icon, tint = {True: ("ok", GOOD), False: ("bad", BAD), None: ("none", FAINT)}[ok]
        self.mark.setText(ICONS[icon])
        self.mark.setStyleSheet(f"font-family: 'Segoe MDL2 Assets'; font-size: 14px; color: {tint};")
        self.detail.setText(detail)
