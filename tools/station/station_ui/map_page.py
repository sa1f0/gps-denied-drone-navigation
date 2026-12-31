"""The Map page: the ground drawn from the camera's pictures while it moves."""
import base64
import math
from pathlib import Path
import time

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QImage, QPainterPath, QPolygonF
from PySide6.QtWidgets import QFileDialog, QGridLayout, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from .theme import BG, FAINT, GOOD, ICONS, MUTED, TEXT, WARN, color, font, icon_font
from .widgets import Reading, button, card, label, painter, pen

STATES = {"tracking": ("On the map", GOOD), "new keyframe": ("On the map, adding a photo", GOOD), "found again": ("Found itself again", GOOD),
          "carried": ("Carried by optical flow", WARN), "new piece": ("Started a new piece of map", WARN),
          "lost": ("Lost. Go back over a mapped part", "#e5484d")}


class MapView(QWidget):
    """North is up. The yellow frame is what the camera sees now."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 320)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.empty = "Start the camera, then the map"
        self.reset()

    def reset(self):
        self.image = self.drawing = self.place = None
        self.update()

    def set_picture(self, event):
        self.image, self.drawing = QImage.fromData(base64.b64decode(event["jpeg"])), event
        self.update()

    def set_place(self, event):
        self.place = event
        self.update()

    def paintEvent(self, _):
        p = painter(self)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()), 10, 10)
        p.setClipPath(path)
        p.fillRect(self.rect(), color("#202020"))
        if self.image is None or self.image.isNull():
            p.setPen(color(FAINT))
            p.setFont(icon_font(40))
            p.drawText(QRectF(0, self.height() / 2 - 60, self.width(), 50), Qt.AlignmentFlag.AlignCenter, ICONS["map"])
            p.setPen(color(MUTED))
            p.setFont(font(14))
            return p.drawText(QRectF(0, self.height() / 2, self.width(), 30), Qt.AlignmentFlag.AlignCenter, self.empty)
        zoom = min(self.width() / self.image.width(), self.height() / self.image.height())
        left, top = (self.width() - zoom * self.image.width()) / 2, (self.height() - zoom * self.image.height()) / 2
        p.drawImage(QRectF(left, top, zoom * self.image.width(), zoom * self.image.height()), self.image)
        d, pixel = self.drawing, self.drawing["metres_per_pixel"] / zoom
        spot = lambda north, east: QPointF(left + (east - d["west"]) / pixel, top + (d["north"] - north) / pixel)
        if self.place and self.place["known"] and self.place["piece"] == d["piece"]:
            tint = STATES.get(self.place["state"], ("", GOOD))[1]
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(pen("#ffd23c", 2))
            p.drawPolygon(QPolygonF([spot(*corner) for corner in self.place["outline"]]))
            p.setPen(pen(BG, 2))
            p.setBrush(color(tint))
            p.drawEllipse(spot(self.place["north"], self.place["east"]), 6, 6)
        length = next((v for v in (20, 10, 5, 2, 1, .5, .2) if v / pixel < 180), .1)
        end = self.height() - 18
        p.fillRect(QRectF(12, end - 26, max(60, length / pixel + 20), 34), color(BG, 190))
        p.fillRect(QRectF(20, end, length / pixel, 3), color(TEXT))
        p.setPen(color(TEXT))
        p.setFont(font(12, True))
        p.drawText(QRectF(20, end - 22, 80, 18), Qt.AlignmentFlag.AlignVCenter, f"{length:g} m")
        p.drawText(QRectF(self.width() - 50, 10, 36, 18), Qt.AlignmentFlag.AlignRight, "N ↑")


class MapPage(QWidget):
    def __init__(self, send, config, height_box):
        super().__init__()
        self.send, self.config, self.height_box, self.target = send, config, height_box, None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)
        self.view = MapView()
        layout.addWidget(self.view, 1)
        side = QVBoxLayout()
        side.setSpacing(12)
        panel, inner = card()
        self.start_button = button("Start map", self.toggle, "primary")
        inner.addWidget(self.start_button)
        self.height_words = label("Camera height", "muted")
        line = QHBoxLayout()
        line.addWidget(self.height_words)
        line.addWidget(height_box, 1)
        inner.addLayout(line)
        self.source = label("", "small", wrap=True)
        inner.addWidget(self.source)
        self.save_button = button("Save map…", self.save)
        inner.addWidget(self.save_button)
        side.addWidget(panel)
        panel, inner = card()
        self.words = label("", "big", wrap=True)
        inner.addWidget(self.words)
        self.advice = label("", "muted", wrap=True)
        inner.addWidget(self.advice)
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        self.readings = dict(north=Reading("North", "m"), east=Reading("East", "m"), photos=Reading("Photos in the map", "", 0),
                             loops=Reading("Places recognised", "", 0, "How often a new photo was matched to an older part of the map"),
                             known=Reading("Place known", "%", 0), rate=Reading("Pictures", "/s", 0))
        for index, item in enumerate(self.readings.values()):
            grid.addWidget(item, index // 2, index % 2)
        inner.addLayout(grid)
        side.addWidget(panel)
        panel, inner = card("For a good map")
        inner.addWidget(label("Point the camera straight down.\n\nUse a short shutter on the Camera page, 2–4 ms, with more light or gain. "
                              "Long shutters smear the picture when you move fast.\n\nCross your own path now and then. "
                              "Each crossing corrects the map.", "muted", wrap=True))
        side.addWidget(panel)
        side.addStretch()
        holder = QWidget()
        holder.setLayout(side)
        side.setContentsMargins(0, 0, 0, 0)
        holder.setFixedWidth(330)
        layout.addWidget(holder)
        self.on, self.last_at = False, None

    def toggle(self):
        if not self.on:
            self.forget()
        self.send("map", on=not self.on, config=self.config(), height_m=self.height_box.value())

    def save(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save the map", str(Path.home() / f"map_{time.strftime('%Y%m%d_%H%M%S')}.jpg"), "Pictures (*.jpg)")
        if path:
            self.target = Path(path)
            self.send("save_map")

    def saved(self, event):
        """Returns what to tell the pilot."""
        words = f"The map, its size and the path are on the Pi in output/maps/{event['folder']}"
        if self.target:
            self.target.write_bytes(base64.b64decode(event["jpeg"]))
            words, self.target = f"Map saved to {self.target}. {words}", None
        return words

    def show_search(self, event):
        """The map drawn during a search flight, with the path and the crosshair already on it."""
        self.view.reset()
        self.view.set_picture(event)
        self.last_at = None
        self.words.setText("Search: crosshair found" if event["found"] else "Search: no crosshair")
        self.advice.setText("Orange is the way it flew." + (" The yellow ring is the crosshair." if event["found"] else ""))

    def forget(self):
        self.view.reset()
        self.last_at = None

    def on_event(self, event):
        if event["kind"] == "map_picture":
            return self.view.set_picture(event)
        self.last_at = time.monotonic()
        self.view.set_place(event)
        text, tint = STATES.get(event["state"], (event["state"], TEXT))
        self.words.setText(text)
        self.words.setStyleSheet(f"color: {tint}; font-size: 17px;")
        self.advice.setText("The camera seems to lean. Point it straight down, or connect the Pixhawk, which measures the lean." if event["tilted"] else
                            "The map is full. It still finds places, but adds no photos." if event["full"] else
                            f"The map is in {event['pieces']} pieces. Cross an older part to join them." if event["pieces"] > 1 else "")
        known = event["known"]
        self.readings["north"].set(event["north"] if known else None)
        self.readings["east"].set(event["east"] if known else None)
        for name, value in (("photos", event["photos"]), ("loops", event["loops"]), ("known", 100 * event["known_share"]), ("rate", event["rate_hz"])):
            self.readings[name].set(value)

    def refresh(self, connected, state):
        self.on = bool(state.get("map"))
        camera, idle = bool(state.get("camera")), connected and not state.get("mission")
        self.start_button.setText("Stop map" if self.on else "Start map")
        self.start_button.setEnabled(idle and camera)
        self.save_button.setEnabled(idle and self.on and self.view.image is not None)
        with_pixhawk = bool(state.get("fc"))
        self.height_words.setVisible(not with_pixhawk)
        self.height_box.setVisible(not with_pixhawk)
        self.height_box.setEnabled(not self.on)
        self.source.setText("Uses the Pixhawk's tilt, heading and height." if with_pixhawk else
                            "Without a Pixhawk, the height you enter sets the scale. Hold the camera level.")
        self.view.empty = "Not connected" if not connected else "Start the camera first" if not camera else "Start the map" if not self.on else "Waiting for the first pictures"
        if not self.on:
            if self.view.drawing and "found" in self.view.drawing:
                return
            self.words.setText("Map is off" if self.view.image is None else "Map stopped")
            self.words.setStyleSheet(f"color: {MUTED}; font-size: 17px;")
            self.advice.setText("Stops by itself when you prepare a flight." if connected else "")
        elif self.last_at and time.monotonic() - self.last_at > 2.5:
            self.words.setText("No new pictures")
            self.words.setStyleSheet(f"color: {WARN}; font-size: 17px;")
        if self.view.image is None:
            self.view.update()
