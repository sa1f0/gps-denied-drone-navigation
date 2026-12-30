"""A small animation tool: black background, serif text, smooth movement, saved as compact GIFs.

A scene is a function `draw(canvas, t)` for a time in seconds. Coordinates are those of the finished picture,
800 x 450. Everything is drawn at twice the size and shrunk, so lines stay smooth.
"""
from importlib.util import find_spec
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT, FPS, ZOOM = 800, 450, 12.5, 2
BACK, WHITE, GREY, DIM = (0, 0, 0), (236, 236, 236), (136, 136, 136), (60, 60, 60)
BLUE, YELLOW, GREEN, RED, TEAL, ORANGE = (88, 196, 221), (255, 255, 0), (131, 193, 103), (252, 98, 85), (92, 208, 179), (255, 134, 47)


def smooth(x):
    """0 to 1 with a soft start and end."""
    x = min(1., max(0., x))
    return x * x * x * (x * (6 * x - 15) + 10)


def step(t, begin, length=.8):
    """How far a change that begins at `begin` has come."""
    return smooth((t - begin) / length)


def mix(a, b, x):
    return tuple(np.asarray(a, float) * (1 - x) + np.asarray(b, float) * x)


def dim(colour, x):
    """A colour that lets the picture behind it show through."""
    return tuple(int(round(v)) for v in colour) + (int(round(255 * min(1., max(0., x)))),)


def _fonts():
    spec = find_spec("matplotlib")
    folder = Path(spec.origin).parent / "mpl-data/fonts/ttf" if spec else Path()
    for name in ("STIXGeneral.ttf", "DejaVuSerif.ttf"):
        if (folder / name).exists():
            return folder / name, folder / name.replace(".ttf", "Italic.ttf" if "STIX" in name else "-Italic.ttf")
    raise SystemExit("Needs the fonts that come with matplotlib")


class Canvas:
    cache = {}

    def __init__(self):
        self.image = Image.new("RGB", (WIDTH * ZOOM, HEIGHT * ZOOM), BACK)
        self.pen = ImageDraw.Draw(self.image, "RGBA")

    @classmethod
    def font(cls, size, italic=False):
        key = size, italic
        if key not in cls.cache:
            cls.cache[key] = ImageFont.truetype(str(_fonts()[italic]), round(size * ZOOM))
        return cls.cache[key]

    def text(self, x, y, words, size=20, colour=WHITE, show=1., anchor="mm", italic=False):
        if show > .01:
            self.pen.text((x * ZOOM, y * ZOOM), words, font=self.font(size, italic), fill=dim(colour, show), anchor=anchor)

    def title(self, words, show=1.):
        self.text(WIDTH / 2, 28, words, 26, WHITE, show)

    def caption(self, t, lines):
        """`lines`: (begin, words). Each replaces the one before with a soft change."""
        for i, (begin, words) in enumerate(lines):
            end = lines[i + 1][0] if i + 1 < len(lines) else 1e9
            self.text(WIDTH / 2, HEIGHT - 24, words, 20, YELLOW, step(t, begin, .35) * (1 - step(t, end - .3, .3)))

    def line(self, points, colour=WHITE, width=2., show=1.):
        if show > .01 and len(points) > 1:
            self.pen.line([(x * ZOOM, y * ZOOM) for x, y in points], fill=dim(colour, show), width=max(1, round(width * ZOOM)), joint="curve")

    def grow(self, a, b, x, colour=WHITE, width=2., show=1.):
        """A line that is drawn from a towards b."""
        if x > .001:
            self.line([a, mix(a, b, x)], colour, width, show)

    def arrow(self, a, b, colour=WHITE, width=2., show=1., head=6.):
        a, b = np.asarray(a, float), np.asarray(b, float)
        long = np.linalg.norm(b - a)
        if long < .5 or show < .01:
            return
        d, head = (b - a) / long, min(head, long * .6)
        side = np.array([-d[1], d[0]])
        self.line([a, b - d * head * .8], colour, width, show)
        self.polygon([b, b - d * head + side * head * .5, b - d * head - side * head * .5], fill=colour, show=show)

    def polygon(self, points, fill=None, outline=None, show=1., width=2.):
        if show < .01:
            return
        points = [(x * ZOOM, y * ZOOM) for x, y in points]
        if fill is not None:
            self.pen.polygon(points, fill=dim(fill, show))
        if outline is not None:
            self.pen.line([*points, points[0]], fill=dim(outline, show), width=max(1, round(width * ZOOM)), joint="curve")

    def box(self, x, y, w, h, outline=WHITE, width=2., show=1., fill=None):
        self.polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], fill, outline, show, width)

    def dot(self, x, y, r=4., colour=YELLOW, show=1.):
        if show > .01 and r > .05:
            self.pen.ellipse([(x - r) * ZOOM, (y - r) * ZOOM, (x + r) * ZOOM, (y + r) * ZOOM], fill=dim(colour, show))

    def ring(self, x, y, r, colour=YELLOW, width=2., show=1.):
        if show > .01 and r > .5:
            self.pen.ellipse([(x - r) * ZOOM, (y - r) * ZOOM, (x + r) * ZOOM, (y + r) * ZOOM], outline=dim(colour, show), width=max(1, round(width * ZOOM)))

    def picture(self, image, x, y, w, h=None, show=1.):
        """A BGR or grey picture."""
        if show < .01:
            return
        h = h or w * image.shape[0] / image.shape[1]
        size = max(1, round(w * ZOOM)), max(1, round(h * ZOOM))
        shrink = image.shape[1] > size[0]
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA if shrink else cv2.INTER_NEAREST if size[0] > 6 * image.shape[1] else cv2.INTER_CUBIC)
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB if image.ndim == 2 else cv2.COLOR_BGR2RGB)
        self.image.paste(Image.fromarray(np.uint8(image * show) if show < .99 else image), (round(x * ZOOM), round(y * ZOOM)))
        self.pen = ImageDraw.Draw(self.image, "RGBA")

    def warp(self, image, matrix, show=1.):
        """A picture under a homography from its pixels to the canvas."""
        to = np.diag([ZOOM, ZOOM, 1.]) @ matrix
        size = self.image.size
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB if image.ndim == 2 else cv2.COLOR_BGR2RGB)
        over = cv2.warpPerspective(image, to, size, flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full(image.shape[:2], 255, np.uint8), to, size)
        mask = Image.fromarray(np.uint8(mask * show))
        self.image.paste(Image.fromarray(over), (0, 0), mask)
        self.pen = ImageDraw.Draw(self.image, "RGBA")

    def done(self):
        return np.asarray(self.image.resize((WIDTH, HEIGHT), Image.LANCZOS))


def save(draw, seconds, path, colours=128, hold=1.5):
    """Renders a scene. One palette for all frames, and unchanged pixels are left out, which keeps files small."""
    frames = []
    for i in range(int(seconds * FPS)):
        canvas = Canvas()
        draw(canvas, i / FPS)
        frames.append(canvas.done())
    sample = np.concatenate([f[::3, ::3] for f in frames[::max(1, len(frames) // 16)]])
    # The drawing colours cover few pixels, so they get fixed places. Otherwise photos would use up the palette.
    ink = np.array([mix((0, 0, 0), c[:3], x) for c in (WHITE, BLUE, YELLOW, GREEN, RED, TEAL, ORANGE) for x in (1, .7, .4)], np.uint8)
    room = colours - 1 - len(ink)
    found = Image.fromarray(sample).quantize(room, method=Image.Quantize.MEDIANCUT).getpalette()[:3 * room]
    colour = np.vstack([np.array(found + [0] * (3 * room - len(found)), np.uint8).reshape(-1, 3), ink])
    palette = Image.new("P", (1, 1))
    palette.putpalette([*colour.ravel().tolist(), *colour[-1].tolist() * (256 - len(colour))])
    last, out, shown = None, [], None
    for frame in frames:
        # A pixel counts as unchanged when it hardly differs from what is already on the screen.
        index = np.array(Image.fromarray(frame).quantize(palette=palette, dither=Image.Dither.NONE))
        index = np.minimum(index, colours - 2)
        if last is not None:
            same = np.abs(frame.astype(int) - shown).max(2) < 7
            index = np.where(same, last, index)
            picture = np.where(index == last, colours - 1, index)
            shown = np.where(same[..., None], shown, frame)
        else:
            picture, shown = index, frame.astype(int)
        last = index
        image = Image.fromarray(np.uint8(picture), "P")
        image.putpalette([*colour.ravel().tolist(), *[0] * (768 - colour.size)])
        out.append(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    pause = [round(1000 / FPS)] * (len(out) - 1) + [round(hold * 1000)]
    out[0].save(path, save_all=True, append_images=out[1:], duration=pause, loop=0, transparency=colours - 1, disposal=1, optimize=False)
    print(f"{path.name}: {len(frames)} pictures, {path.stat().st_size / 1e6:.1f} MB", flush=True)
