"""Colours, fonts and the shared style sheet."""
from pathlib import Path
from tempfile import gettempdir

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF

BG, PANEL, RAISED, LINE = "#0c0f13", "#141920", "#1d242d", "#2a333f"
TEXT, MUTED, FAINT = "#e9eef3", "#93a0ae", "#5d6977"
ACCENT, ACCENT_DARK, VISION = "#338ced", "#1f5f9f", "#e7863b"
GOOD, WARN, BAD = "#3cc371", "#f4b740", "#f2585b"
SKY, GROUND = "#2b6ca3", "#6d4a30"

# Glyphs from Segoe MDL2 Assets, which every Windows 10 and 11 PC has.
ICONS = dict(fly="\ue709", camera="\ue722", logs="\ue8a5", setup="\ue713", ok="\ue73e", bad="\ue783", wait="\ue823",
             link="\ue839", gps="\ue81d", battery="\ue83f", radio="\uec05", temp="\ue9ca", mode="\ue7fc", height="\ue74a",
             record="\ue7c8", eye="\ue7b3", land="\ue74b", map="\ue707", report="\ue9d9", none="\ue738", check="\ue9d5", debug="\uebe8")


def color(name, alpha=255):
    value = QColor(name)
    value.setAlpha(alpha)
    return value


def font(size, bold=False, family="Segoe UI"):
    value = QFont(family)
    value.setPixelSize(size)
    if bold:
        value.setWeight(QFont.Weight.DemiBold)
    return value


def icon_font(size):
    return font(size, family="Segoe MDL2 Assets")


STYLE = f"""
* {{ font-family: "Segoe UI"; font-size: 13px; color: {TEXT}; }}
QMainWindow, QWidget#page, QDialog {{ background: {BG}; }}
QWidget#bar, QWidget#rail {{ background: {PANEL}; }}
QFrame#card {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px; }}
QLabel#title {{ font-size: 14px; font-weight: 600; }}
QLabel#big {{ font-size: 20px; font-weight: 600; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#small {{ color: {MUTED}; font-size: 12px; }}
QLabel#demo {{ background: {WARN}; color: #16110a; border-radius: 4px; padding: 3px 9px; font-weight: 600; }}
QPushButton {{ background: {RAISED}; border: 1px solid {LINE}; border-radius: 7px; padding: 8px 14px; }}
QPushButton:hover {{ border-color: {FAINT}; }}
QPushButton:pressed {{ background: {LINE}; }}
QPushButton:disabled {{ color: {FAINT}; background: {PANEL}; }}
QPushButton:focus {{ border-color: {ACCENT}; }}
QPushButton:checked {{ background: {ACCENT_DARK}; border-color: {ACCENT}; }}
QPushButton#primary {{ background: {ACCENT_DARK}; border-color: {ACCENT}; font-weight: 600; }}
QPushButton#primary:hover {{ background: #2670b8; }}
QPushButton#primary:disabled {{ background: {PANEL}; border-color: {LINE}; color: {FAINT}; }}
QPushButton#land {{ background: #a92f33; border-color: {BAD}; font-size: 17px; font-weight: 700; padding: 12px 26px; }}
QPushButton#land:hover {{ background: #c4383c; }}
QPushButton#mode {{ background: transparent; border-color: transparent; text-align: left; padding: 6px 10px; }}
QPushButton#mode:hover {{ background: {RAISED}; }}
QPushButton#mode:checked {{ background: {ACCENT_DARK}; border-color: {ACCENT}; }}
QPushButton#rail {{ background: transparent; border: none; border-radius: 9px; padding: 0; color: {MUTED}; }}
QPushButton#rail:hover {{ background: {RAISED}; }}
QPushButton#rail:checked {{ background: {RAISED}; color: {TEXT}; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{ background: {BG}; border: 1px solid {LINE}; border-radius: 6px;
    padding: 6px 8px; selection-background-color: {ACCENT_DARK}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button, QSpinBox::up-button, QSpinBox::down-button {{ width: 0; border: none; }}
QComboBox::drop-down {{ border: none; width: 24px; }}
QComboBox::down-arrow {{ image: url(ARROW); width: 12px; height: 12px; }}
QStatusBar {{ background: {PANEL}; color: {TEXT}; }}
QStatusBar::item {{ border: none; }}
QSizeGrip {{ width: 0; height: 0; }}
QComboBox QAbstractItemView {{ background: {RAISED}; border: 1px solid {LINE}; selection-background-color: {ACCENT_DARK}; }}
QSlider::groove:horizontal {{ height: 4px; background: {LINE}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {TEXT}; width: 16px; height: 16px; margin: -6px 0; border-radius: 8px; }}
QSlider::handle:horizontal:disabled {{ background: {FAINT}; }}
QSlider::sub-page:horizontal:disabled {{ background: {LINE}; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox:disabled {{ color: {FAINT}; }}
QProgressBar {{ background: {BG}; border: none; border-radius: 3px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid {FAINT}; border-radius: 4px; background: {BG}; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url(TICK); }}
QPlainTextEdit, QListWidget {{ background: {BG}; border: 1px solid {LINE}; border-radius: 8px; padding: 6px; }}
QPlainTextEdit {{ font-family: Consolas; font-size: 12px; }}
QListWidget::item {{ padding: 7px; border-radius: 5px; }}
QListWidget::item:selected {{ background: {ACCENT_DARK}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; }}
QScrollBar::handle:vertical {{ background: {LINE}; border-radius: 5px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QToolTip {{ background: {RAISED}; color: {TEXT}; border: 1px solid {LINE}; padding: 5px; }}
"""


def style():
    """The style sheet can only show marks from image files, so draw the two it needs."""
    folder = Path(gettempdir()) / "x500_station"
    folder.mkdir(exist_ok=True)
    sheet = STYLE
    for name, points, tint in (("TICK", ((6, 17), (13, 24), (26, 9)), TEXT), ("ARROW", ((7, 12), (16, 21), (25, 12)), MUTED)):
        image = QImage(32, 32, QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)
        p = QPainter(image)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(tint), 4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        p.drawPolyline(QPolygonF([QPointF(*point) for point in points]))
        p.end()
        image.save(str(folder / f"{name}.png"))
        sheet = sheet.replace(name, (folder / f"{name}.png").as_posix())
    return sheet
