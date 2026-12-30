"""Draw the animated figures in docs/guides/step_by_step.md.

Photos, points, matches, tracks, maps and network outputs all come from running this project's code on one recorded
flight. Only the scenes "springs" and "filter" are drawn from made-up numbers, and they say so.

    python tools/figures/make_step_gifs.py SESSION --output docs/images/steps
    python tools/figures/make_step_gifs.py SESSION --only sift_points ransac
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools/figures")]
import cv2
import numpy as np

from anim import (BLUE, DIM, GREEN, GREY, HEIGHT, ORANGE, RED, TEAL, WHITE, WIDTH, YELLOW, mix, save, smooth, step)
from localnav.dataset import camera_arm_timestamp
from localnav.field_replay import read_rows

PAIR = 2681, 2691            # Two photos of partly the same ground, half a second apart.
FOLLOW = 2640, 2790          # A stretch for optical flow.
SLAM = 2050, 3140            # One whole pass over the courtyard.


class Flight:
    def __init__(self, session):
        self.folder = Path(session)
        self.rows = {int(Path(r["image"]).stem): r for r in read_rows(self.folder / "frames.jsonl", Counter())}

    def photo(self, number, width=640):
        image = cv2.imread(str(self.folder / self.rows[number]["image"]))
        return cv2.resize(image, (width, width * image.shape[0] // image.shape[1]), interpolation=cv2.INTER_AREA)

    def between(self, first, last, every=1):
        return [n for n in sorted(self.rows) if first <= n <= last][::every]

    def seconds(self, number):
        return camera_arm_timestamp(self.rows[number]) / 1e9

    def attitude(self, first, last):
        for r in read_rows(self.folder / "telemetry.jsonl", Counter()):
            if r["message"] == "ATTITUDE" and first - 2 < r["received_monotonic_ns"] / 1e9 < last + 1:
                yield r


class Gate:
    """Open photos in place of a flight, for scenes that explain a method. Only the first number of PAIR is the first photo."""
    folder = ROOT / "docs/images/steps/photos"

    def photo(self, number, width=640):
        name = "gate_1" if number == PAIR[0] else "gate_2" if number == PAIR[1] else "skyline"
        return cv2.resize(cv2.imread(str(self.folder / f"{name}.jpg")), (width, width * 9 // 16), interpolation=cv2.INTER_AREA)


class Above:
    """A made-up camera that flies over one overhead image, looking straight down. It stands in for a recorded flight."""
    follow = FOLLOW
    credit, view = "", 640          # `view`: width of its photo in pixels of the overhead image.

    def __init__(self, lanes=False, wobble_deg=0.):
        self.wobble = math.radians(wobble_deg)
        half = np.array([self.view, self.view * 9 / 16]) / 2 + 4 + self.view * self.wobble * 1.2
        low, high = half, np.array(self.above.shape[1::-1]) - half
        if lanes:
            rows = np.linspace(low[1], high[1], 5)
            corners = np.array([((low, high)[(k + e) % 2][0], y) for k, y in enumerate(rows) for e in (0, 1)])
        else:                       # Around the edge, a little past the start, so SLAM sees the first places again.
            corners = np.array([low, (high[0], low[1]), high, (low[0], high[1]), low, (low[0] * .6 + high[0] * .4, low[1])])
        fine = np.concatenate([np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / self.view * 60)), endpoint=False) for a, b in zip(corners, corners[1:])])
        kernel = np.hanning(33) / np.hanning(33).sum()
        self.way = np.stack([np.convolve(np.pad(fine[:, k], 16, "edge"), kernel, "valid") for k in (0, 1)], 1)
        steps = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.way, axis=0), axis=1))]
        self.along = steps / steps[-1]

    def photo(self, number, width=640):
        x = (number - SLAM[0]) / (SLAM[1] - SLAM[0])
        centre = [np.interp(x, self.along, self.way[:, k]) for k in (0, 1)]
        k = width / self.view
        m = np.array([[k, 0, width / 2 - k * centre[0]], [0, k, width * 9 / 32 - k * centre[1]], [0, 0, 1.]])
        if self.wobble:             # The camera leans a little, and nothing tells the program.
            a, b = self.wobble * math.sin(number / 23), self.wobble * math.sin(number / 31 + 1)
            f, turn = width / 2 / math.tan(math.radians(33)), cv2.Rodrigues(np.array([a, b, 0.]))[0]
            lens = np.array([[f, 0, width / 2], [0, f, width * 9 / 32], [0, 0, 1.]])
            m = lens @ turn @ np.linalg.inv(lens) @ m
        return cv2.warpPerspective(self.above, m, (width, width * 9 // 16), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)

    def between(self, first, last, every=1):
        return list(range(first, last + 1, every))

    def seconds(self, number):
        return number / 20

    def attitude(self, first, last):
        for i in range(int((first - 1) * 50), int((last + 1) * 50)):
            yield dict(message="ATTITUDE", fields=dict(roll=0., pitch=0., yaw=0., time_boot_ms=i * 20), received_monotonic_ns=i * 20_000_000)


class Town(Above):
    """The old town of Heidelberg, 20 cm per pixel. See docs/images/steps/photos/README.md for source and licence."""
    credit = "photo: LGL, www.lgl-bw.de"
    follow = 2726, 2876             # With a turn in it.
    second, fits = "a simulated drone view", "Now both lie on each other, seen through one another."

    def __init__(self, **options):
        self.above = cv2.imread(str(ROOT / "docs/images/steps/photos/heidelberg.jpg"))
        super().__init__(**options)

    def pair(self):
        """What a leaning, turned drone would see in duller light, and the photo from straight above. 1000 pixels wide."""
        x, y = 560, 520
        flat = self.above[y:y + 562, x:x + 1000]
        corners = np.float32([[70, -60], [1010, 90], [1130, 640], [-130, 520]]) + np.float32([x, y])
        m = cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [1000, 0], [1000, 562], [0, 562]]))
        view = cv2.GaussianBlur(cv2.warpPerspective(self.above, m, (1000, 562), flags=cv2.INTER_AREA), (0, 0), 1.2)
        noise = np.random.default_rng(1).normal(0, 7, view.shape)
        return np.uint8(np.clip(view * .75 + 22 + noise, 0, 255)), flat

    def elsewhere(self):
        return cv2.resize(self.above[:438, 1200:1980], (1000, 562), interpolation=cv2.INTER_CUBIC)


class Park(Above):
    """A drone view and an overhead image of one park.

    The images are not in the repository. Animations made from them must not be published before their licence is clear.
    """
    folder = ROOT / "data/hong_kong/images"
    credit, view, second = "Kowloon Park, Hong Kong", 330, "from the drone"
    fits = "The path meets. Tall trees don't quite: only flat things fit."

    def __init__(self, **options):
        self.above = cv2.imread(str(self.folder / "satelite/kowloon park/kowloon park 1.png"))
        self.side = cv2.imread(str(self.folder / "drone perspective/kowloon park/kowloon park1.png"))
        if self.above is None or self.side is None:
            raise SystemExit(f"Needs the pictures in {self.folder}")
        super().__init__(**options)

    def pair(self):
        """The part both images show, 1000 pixels wide."""
        cut = lambda image, y: cv2.resize(image, (1000, 1000), interpolation=cv2.INTER_CUBIC)[y:y + 562]
        return cut(self.side, 110), cut(self.above, 290)

    def elsewhere(self):
        other = cv2.imread(str(self.folder / "satelite/peak park/peak park 4.png"))
        return cv2.resize(other, (1000, 1000), interpolation=cv2.INTER_CUBIC)[200:762]


def credit(c, y=54, source=None):
    c.text(786, y, getattr(source, "credit", "photo: Malkawi99, Wikimedia Commons"), 13, GREY, anchor="rm")


def grey(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def sift(image, count=700):
    from localnav.field_registration import root_features
    return root_features(image, cv2.SIFT_create(count, contrastThreshold=.015))


def pairs(flight):
    """Points, best and second-best matches both ways, and what MAGSAC makes of them."""
    a, b = (flight.photo(n) for n in PAIR)
    if isinstance(flight, Above):        # So different views need more, fainter points.
        from localnav.field_registration import root_features
        (pa, wa), (pb, wb) = (root_features(i, cv2.SIFT_create(6000, contrastThreshold=.01)) for i in flight.pair())
        a, b = (cv2.resize(i, (640, 360), interpolation=cv2.INTER_AREA) for i in flight.pair())
        for point in (*pa, *pb):
            point.pt = point.pt[0] * .64, point.pt[1] * .64
    else:
        (pa, wa), (pb, wb) = sift(a), sift(b)
    likeness = wa @ wb.T
    order = np.argsort(-likeness, 1)
    best, second = order[:, 0], order[:, 1]
    gap = lambda s: np.sqrt(np.maximum(0, 2 - 2 * s))
    rows = np.arange(len(wa))
    ratio = gap(likeness[rows, best]) / np.maximum(gap(likeness[rows, second]), 1e-9)
    both = likeness.argmax(0)[best] == rows
    xa, xb = np.float32([p.pt for p in pa]), np.float32([p.pt for p in pb])
    return a, b, xa, xb, best, second, ratio, both, wa, wb, pa, pb


# --- the scenes: each returns (draw, seconds) ----------------------------------------------------

def pixels(flight):
    photo = flight.photo(PAIR[0])
    n, x0, y0 = 12, 196, 217
    patch = grey(photo)[y0:y0 + n, x0:x0 + n]
    wide = cv2.resize(grey(photo)[y0 - 1:y0 + n + 1, x0 - 1:x0 + n + 1].astype(np.float32), None, fx=1, fy=1)
    gx, gy = (wide[1:-1, 2:] - wide[1:-1, :-2]) / 2, (wide[2:, 1:-1] - wide[:-2, 1:-1]) / 2
    small = 640 * .62
    left, top, cell = 440, 70, 27

    def draw(c, t):
        c.title("A photo is a grid of numbers")
        credit(c, 402)
        go = step(t, 1.2, 1.4)
        c.picture(photo, *mix((80, 55), (24, 115), go), 640 - (640 - small) * go, show=1 - .35 * go)
        size = 640 - (640 - small) * go
        ox, oy = mix((80, 55), (24, 115), go)
        k = size / 640
        spot = (ox + x0 * k, oy + y0 * k, n * k)
        c.box(spot[0], spot[1], spot[2], spot[2], YELLOW, 2, step(t, .6, .5))
        grow = step(t, 2.2, 1.2)
        if grow > .01:
            side = spot[2] + (n * cell - spot[2]) * grow
            x, y = mix((spot[0], spot[1]), (left, top), grow)
            c.picture(patch, x, y, side)
            c.box(x, y, side, side, YELLOW, 2)
            for a, b in (((spot[0] + spot[2], spot[1]), (x, y)), ((spot[0] + spot[2], spot[1] + spot[2]), (x, y + side))):
                c.line([a, b], YELLOW, 1, .5 * grow)
        numbers, arrows = step(t, 3.8, .8), step(t, 6.6, .8)
        if grow > .99:
            for r in range(n):
                for q in range(n):
                    x, y = left + (q + .5) * cell, top + (r + .5) * cell
                    v = int(patch[r, q])
                    late = min(1., max(0., numbers * 2 - (r + q) / (2 * n)))
                    ink = WHITE if v < 128 else (0, 0, 0)
                    back = (v, v, v)
                    if arrows < .99 and late > .02:
                        c.text(x, y, str(v), 10.5, tuple(int(i) for i in mix(back, ink, late * (1 - arrows))), 1)
                    if arrows > .02:
                        vector = np.array([gx[r, q], gy[r, q]]) * 1.2
                        long = np.linalg.norm(vector)
                        vector = vector / max(long, 1e-6) * min(long, cell * .85) * arrows
                        c.arrow((x - vector[0] / 2, y - vector[1] / 2), (x + vector[0] / 2, y + vector[1] / 2), BLUE if v < 150 else (0, 80, 160), 1.8, 1, 5)
        c.caption(t, [(.3, "One photo. To a computer it isn't a gate yet."), (2.2, "Zoom in on 12 × 12 pixels…"),
                      (3.8, "…and all the computer has is brightness, 0 to 255."), (6.6, "Arrows: which way it gets brighter, and how fast."),
                      (8.8, "Every step after this is built on these arrows.")])
    return draw, 10.5


def sift_points(flight):
    photo = flight.photo(PAIR[0])
    g = np.float32(grey(photo))
    levels = [cv2.GaussianBlur(g, (0, 0), 1.6 * 1.6 ** i) for i in range(4)]
    differences = [np.uint8(np.clip(128 + 9 * (levels[i + 1] - levels[i]), 0, 255)) for i in range(3)]
    points = sorted(sift(photo)[0], key=lambda p: -p.response)[:260]
    w = 178

    def draw(c, t):
        c.title("SIFT, part 1: find points worth remembering")
        credit(c, 402)
        away = step(t, 6.8, .8)
        for i in range(4):
            show = step(t, .5 + .45 * i, .6) * (1 - away)
            x = 22 + i * 193
            c.picture(np.uint8(levels[i]), x, 66 + 14 * (1 - show), w, show=show)
            c.text(x + w / 2, 180, f"blur {i + 1}", 15, GREY, show)
        for i in range(3):
            show = step(t, 3 + .45 * i, .6) * (1 - away)
            x = 118 + i * 193
            c.line([(22 + i * 193 + w / 2, 192), (x + w / 2, 232)], BLUE, 1.5, show)
            c.line([(22 + (i + 1) * 193 + w / 2, 192), (x + w / 2, 232)], BLUE, 1.5, show)
            c.text(x + w / 2, 219, "–", 24, WHITE, show)
            c.picture(differences[i], x, 240, w, show=show)
            c.text(x + w / 2, 354, f"difference {i + 1}", 15, GREY, show)
        c.picture(photo, 100, 55, 600, show=away)
        k = 600 / 640
        for n, p in enumerate(points):
            show = step(t, 7.8 + 2.4 * n / len(points), .35)
            if show > .01:
                x, y = 100 + p.pt[0] * k, 55 + p.pt[1] * k
                r, a = max(3.5, p.size * 1.1) * (2 - show), math.radians(p.angle)
                c.ring(x, y, r, YELLOW, 1.4, show)
                c.line([(x, y), (x + r * math.cos(a), y + r * math.sin(a))], YELLOW, 1.4, show)
        c.caption(t, [(.3, "Blur the photo a little more each time."), (3, "Subtract neighbours. Spots of one size stand out, bright or dark."),
                      (6.6, "Keep places that stand out most from everything around them."), (9.4, "Circle: size of the spot. Line: its main direction.")])
    return draw, 12


def sift_words(flight):
    photo = flight.photo(PAIR[0], 1280)
    g = grey(photo)
    detector = cv2.SIFT_create(700, contrastThreshold=.015)
    points = detector.detect(cv2.resize(g, (640, 360), interpolation=cv2.INTER_AREA), None)
    point = max((p for p in points if 9 < p.size < 22 and 160 < p.pt[0] < 420 and 180 < p.pt[1] < 270), key=lambda p: p.response)
    word = detector.compute(cv2.resize(g, (640, 360), interpolation=cv2.INTER_AREA), [point])[1][0]
    root = np.sqrt(word / word.sum())
    x, y, side = point.pt[0] * 2 + .5, point.pt[1] * 2 + .5, point.size * 6 * 2
    size, top, left = 256, 80, 60
    ar = math.radians(point.angle)

    def cut(turn):
        m = cv2.getRotationMatrix2D((x, y), math.degrees(turn), size / side)
        m[:, 2] += size / 2 - np.array([x, y])
        return cv2.warpAffine(photo, m, (size, size), flags=cv2.INTER_AREA)
    upright = cv2.GaussianBlur(grey(cut(ar)), (0, 0), 5).astype(np.float32)
    gx, gy = cv2.Sobel(upright, cv2.CV_32F, 1, 0), cv2.Sobel(upright, cv2.CV_32F, 0, 1)
    long = np.percentile(np.hypot(gx, gy), 97)
    bins = word.reshape(4, 4, 8)
    scale = word.max()

    def draw(c, t):
        c.title("SIFT, part 2: describe each point with 128 numbers")
        credit(c)
        turn = step(t, 1.3, 1.3)
        fade = step(t, 5.2, .8)
        c.picture(cut(ar * turn), left, top, size, show=1 - .75 * step(t, 3, .6))
        c.box(left, top, size, size, YELLOW, 2)
        for i in range(1, 4):
            show = step(t, 3, .6)
            c.line([(left + i * 64, top), (left + i * 64, top + size)], YELLOW, 1, show)
            c.line([(left, top + i * 64), (left + size, top + i * 64)], YELLOW, 1, show)
        arrows = step(t, 3.6, .8) * (1 - fade)
        if arrows > .01:
            for v in range(8, size, 16):
                for u in range(8, size, 16):
                    d = np.array([gx[v, u], gy[v, u]]) / long * 18 * arrows
                    d *= min(1, 22 / max(np.linalg.norm(d), 1e-6))
                    c.arrow((left + u - d[0] / 2, top + v - d[1] / 2), (left + u + d[0] / 2, top + v + d[1] / 2), BLUE, 1.4, arrows, 4)
        for r in range(4):
            for q in range(4):
                for b in range(8):
                    a, far = b * math.pi / 4, bins[r, q, b] / scale * 29 * fade
                    px, py = left + (q + .5) * 64, top + (r + .5) * 64
                    c.arrow((px, py), (px + far * math.cos(a), py + far * math.sin(a)), TEAL, 2, fade, 4)
        fly = step(t, 7, 1.2)
        rooted = step(t, 9.8, 1.2)
        x0, base, wide, high = 372, top + size - 24, 3.05, 150
        c.line([(x0, base), (x0 + 128 * wide, base)], GREY, 1, fly)
        for i in range(128):
            shown = step(t, 7 + i / 128 * 1.2, .5)
            value = mix((word[i] / scale,), (root[i] / root.max(),), rooted)[0]
            c.box(x0 + i * wide, base - value * high * shown, wide - .8, max(.5, value * high * shown), None, fill=mix(TEAL, ORANGE, rooted), show=shown)
        c.text(x0 + 64 * wide, base + 18, "16 squares × 8 directions = 128 numbers", 16, GREY, fly)
        c.text(x0 + 64 * wide, top + 30, "SIFT", 22, TEAL, fly * (1 - step(t, 9.8, .4)))
        c.text(x0 + 64 * wide, top + 30, "RootSIFT", 22, ORANGE, step(t, 10.3, .5))
        c.caption(t, [(.2, "Take the area around one point."), (1.3, "Turn it upright, so the camera's angle doesn't matter."),
                      (3, "Cut it into 16 squares and find the brightness arrows."), (5.2, "Add up the arrows in each square, in 8 directions."),
                      (7, "Written in a row, that is the point's fingerprint."), (9.8, "Square roots stop one strong edge from drowning the rest.")])
    return draw, 12.5


def _two(c, a, b, show=1.):
    c.picture(a, 14, 90, 380, show=show)
    c.picture(b, 406, 90, 380, show=show)


def _at(points, which):
    return np.asarray(points) * 380 / 640 + [14 if which == 0 else 406, 90]


def matching(flight):
    a, b, xa, xb, best, second, ratio, both, wa, wb, _, _ = pairs(flight)
    kept = (ratio < .8) & both
    rng = np.random.default_rng(4)
    shown = np.r_[rng.permutation(np.flatnonzero(kept))[:70], rng.permutation(np.flatnonzero(~kept))[:110]]
    rng.shuffle(shown)
    inside = lambda p: (p[:, 0] > 60) & (p[:, 0] < 580)
    good = np.flatnonzero(kept & inside(xa))
    star = good[np.argmin(ratio[good])]
    unsure = np.flatnonzero((ratio > .97) & inside(xa))[0]

    def word(c, values, x, colour, show, label):
        for i in range(128):
            c.box(x + i * 1.85, 372 - values[i] / wa.max() * 52, 1.4, max(.4, values[i] / wa.max() * 52), None, fill=colour, show=show)
        c.text(x + 118, 386, label, 14, colour, show)

    def draw(c, t):
        c.title("Matching: which point is which?")
        credit(c, 52, flight)
        _two(c, a, b)
        c.text(204, 74, flight.second if isinstance(flight, Above) else "from here", 16, GREY)
        c.text(596, 74, "straight from above" if isinstance(flight, Above) else "from over there", 16, GREY)
        first, all_, weak = step(t, .6, .5) * (1 - step(t, 6.4, .5)), step(t, 6.6, .4), step(t, 9.2, .8)
        for begin, end, i in ((.6, 3.4, star), (3.6, 6.4, unsure)):
            on = step(t, begin, .5) * (1 - step(t, end, .3))
            p, q, r = _at(xa[i], 0), _at(xb[best[i]], 1), _at(xb[second[i]], 1)
            c.ring(*p, 8, YELLOW, 2, on)
            c.grow(p, q, step(t, begin + .6), GREEN if i == star else RED, 2, on)
            c.ring(*q, 8, GREEN if i == star else RED, 2, on * step(t, begin + 1, .4))
            c.grow(p, r, step(t, begin + 1), RED, 1.4, on * (.9 if i == unsure else .5))
            c.ring(*r, 8, RED, 1.6, on * step(t, begin + 1.4, .4))
            word(c, wa[i], 20, YELLOW, on, "this point")
            word(c, wb[best[i]], 282, GREEN if i == star else RED, on * step(t, begin + .8, .4), "best")
            word(c, wb[second[i]], 544, RED, on * step(t, begin + 1.2, .4), "second best")
        for n, i in enumerate(shown):
            on = step(t, 6.6 + 1.8 * n / len(shown), .3) * (1 if kept[i] else 1 - weak)
            c.line([_at(xa[i], 0), _at(xb[best[i]], 1)], GREEN if kept[i] and weak > .5 else BLUE, 1.1, on * .85)
        c.caption(t, [(.4, "Compare fingerprints. Here the best is clearly better than the second."), (3.6, "Here two look equally good. Don't guess: throw it away."),
                      (6.6, "Do that for every point…"), (9.2, f"…and keep only clear matches, checked in both directions: {kept.sum()} of {len(kept)}.")])
    return draw, 11.5


def _agree(xa, xb, H, limit=3.):
    p = cv2.perspectiveTransform(xa[None], H)[0] if H is not None else np.full_like(xa, 1e9)
    return np.linalg.norm(p - xb, axis=1) < limit


def _loose_pairs(flight):
    """Clear matches plus some that a laxer test lets through, as repeating tiles do."""
    a, b, xa, xb, best, _, ratio, both, *_ = pairs(flight)
    use = np.flatnonzero((ratio < .92) & both)
    return a, b, xa[use], xb[best[use]]


def _gate_pairs(gate):
    """Two photos of a gate from different places: a flat sign with sharp letters, and much that isn't flat."""
    a, b, xa, xb, best, _, ratio, both, *_ = pairs(gate)
    use = np.flatnonzero((ratio < .85) & both)
    return a, b, xa[use], xb[best[use]]


def _careless_pairs(town):
    """Every point's best match, unless the second is just as good. Repeated roofs and windows then give many wrong ones."""
    a, b, xa, xb, best, _, ratio, *_ = pairs(town)
    use = np.random.default_rng(3).permutation(np.flatnonzero(ratio < .96))[:260]
    return a, b, xa[use], xb[best[use]]


def ransac(gate):
    a, b, p, q = _careless_pairs(gate) if isinstance(gate, Town) else _gate_pairs(gate)
    H, _ = cv2.findHomography(p, q, cv2.USAC_MAGSAC, 3., maxIters=20000, confidence=.9999)
    right = _agree(p, q, H)
    print("ransac:", len(p), "matches,", int(right.sum()), "agree")
    rng = np.random.default_rng(12)
    tries = []
    while len(tries) < 14:
        four = rng.choice(len(p), 4, replace=False)
        try:
            guess = cv2.getPerspectiveTransform(p[four], q[four])
        except cv2.error:
            continue
        tries.append((four, _agree(p, q, guess)))
    clean = rng.choice(np.flatnonzero(right), 4, replace=False)
    while _agree(p, q, cv2.getPerspectiveTransform(p[clean], q[clean])).sum() < .85 * right.sum():
        clean = rng.choice(np.flatnonzero(right), 4, replace=False)
    tries.insert(9, (clean, _agree(p, q, cv2.getPerspectiveTransform(p[clean], q[clean]))))
    counts = [int(m.sum()) for _, m in tries]
    top = int(np.argmax(counts))
    starts = [1.8, 3.4, 4.8] + [5.8 + .42 * i for i in range(len(tries) - 3)]
    end = starts[-1] + .9
    ends = [*starts[1:], end]
    lines = list(zip(_at(p, 0), _at(q, 1)))

    def draw(c, t):
        c.title("RANSAC: let the matches vote")
        credit(c, source=gate)
        _two(c, a, b, .8)
        now = max((i for i, s in enumerate(starts) if t >= s), default=-1)
        final = step(t, end, .7)
        for i, (u, v) in enumerate(lines):
            if final > .01:
                c.line([u, v], GREEN if right[i] else RED, 1.2, (.9 if right[i] else 1 - step(t, end + 1.6, .8)) * final)
            elif now < 0:
                c.line([u, v], BLUE, 1, step(t, .3 + i / len(lines), .3) * .8)
            else:
                on = tries[now][1][i] and t > starts[now] + (.5 if now < 3 else .1)
                c.line([u, v], GREEN if on else DIM, 1.2 if on else .8)
        if 0 <= now and final < .5:
            for i in tries[now][0]:
                c.line(lines[i], YELLOW, 2.4)
                for u in lines[i]:
                    c.dot(*u, 4, YELLOW)
        for i, n in enumerate(counts):
            on = step(t, starts[i] + (.6 if i < 3 else .1), .3)
            colour = GREEN if i == top and t > ends[-1] else BLUE
            high = n / max(counts) * 70
            c.box(130 + i * 37, 398 - high * on, 26, max(1, high * on), None, fill=colour, show=on)
            c.text(143 + i * 37, 392 - high * on, str(n), 13, WHITE, on)
        c.text(66, 380, "votes", 16, GREY, step(t, 2, .5))
        c.caption(t, [(.2, f"{len(p)} matches. {'Many are wrong: one roof or tree looks like another.' if isinstance(gate, Above) else 'Some are wrong: leaves and stones look alike.'}"), (1.8, "Pick 4 at random. They fix one way to lay photo on photo."),
                      (3.4, "How many others agree with it? Try again, and again."), (end, "Keep the try with the most votes."),
                      (end + 1.6, f"{int(right.sum())} agree. {int((~right).sum())} wrong ones are gone.")])
    return draw, end + 3.6


def alignment(flight):
    a, b, p, q = _gate_pairs(flight)
    H, _ = cv2.findHomography(q, p, cv2.USAC_MAGSAC, 3., maxIters=20000, confidence=.9999)
    k, y = (.52, 98) if isinstance(flight, Town) else (.56, 66)      # Room for a corner that sticks out.
    place = np.array([[k, 0, 60], [0, k, y], [0, 0, 1.]])
    begin = np.array([[k, 0, 425], [0, k, y], [0, 0, 1.]])
    target = place @ H
    box = np.float32([[0, 0], [640, 0], [640, 360], [0, 360]])
    start, goal = (cv2.perspectiveTransform(box[None], m)[0] for m in (begin, target))
    middle = cv2.perspectiveTransform(np.float32([[[320, 180]]]), H)[0, 0]
    gone = np.linalg.norm(middle - [320, 180])

    def draw(c, t):
        c.title("Alignment: one photo laid on the other")
        credit(c, 402, flight)
        go = step(t, 1.6, 2.2)
        c.warp(a, place, step(t, .2, .6))
        corners = np.float32([mix(s, g, go) for s, g in zip(start, goal)])
        m = cv2.getPerspectiveTransform(box, corners)
        see = 1 - .5 * step(t, 4.4, .6) * (1 - step(t, 6.2, .6))
        c.warp(b, m, step(t, .6, .6) * see)
        c.polygon(cv2.perspectiveTransform(box[None], place)[0], None, BLUE, step(t, .2, .6), 2)
        c.polygon(corners, None, YELLOW, step(t, .6, .6), 2)
        move = step(t, 7, 1)
        u, v = (cv2.perspectiveTransform(np.float32([[s]]), place)[0, 0] for s in ((320, 180), middle))
        c.dot(*u, 6, BLUE, step(t, 6.8, .4))
        c.arrow(u, np.asarray(mix(u, v, move)), YELLOW, 4, move, 12)
        c.caption(t, [(.2, "Blue: the first photo. Yellow: the second, from another spot."), (1.6, "The winning vote says how to shift, turn and stretch it."),
                      (4.4, flight.fits if isinstance(flight, Above) else "The sign meets exactly. The trees don't: only flat things fit."), (6.8, "Now the shift is known in pixels. For a drone, the height turns it into metres.")])
    return draw, 10


def optical_flow(flight):
    from localnav.flow_odometry import FlowOdometry, ground_points
    from localnav.flow_pipeline import FlowPipeline, PipelineConfig
    numbers, made_up = flight.between(*getattr(flight, "follow", FOLLOW)), isinstance(flight, Above)
    frames = [flight.photo(n) for n in numbers]
    greys = [grey(f) for f in frames]
    # The points shown are followed by the same method as in flight: Lucas-Kanade, checked forwards and backwards.
    tracks, live = [], []
    for i, g in enumerate(greys):
        if i:
            old = np.float32([tr[-1][1] for tr in live]).reshape(-1, 1, 2)
            new, ok, _ = cv2.calcOpticalFlowPyrLK(greys[i - 1], g, old, None, winSize=(21, 21), maxLevel=3)
            back, _, _ = cv2.calcOpticalFlowPyrLK(g, greys[i - 1], new, None, winSize=(21, 21), maxLevel=3)
            good = (ok.ravel() == 1) & (np.linalg.norm(back - old, axis=2).ravel() < 1)
            inside = ((new[:, 0] > 4) & (new[:, 0] < [636, 356])).all(1)
            for tr, spot, fine in zip(list(live), new[:, 0], good & inside):
                if fine:
                    tr.append((i, spot))
            live = [tr for tr in live if tr[-1][0] == i]
        if len(live) < 90:
            for spot in ground_points(g, 110)[:, 0]:
                if len(live) < 110 and all(np.hypot(*(spot - tr[-1][1])) > 22 for tr in live):
                    live.append([(i, spot)])
                    tracks.append(live[-1])
    # Movement in metres from the flight program's estimator, at the height the map of this flight gives.
    config = PipelineConfig(hfov_deg=66., constant_height_m=1.5)
    pipeline = FlowPipeline(config)
    first, last = flight.seconds(numbers[0]), flight.seconds(numbers[-1])
    for r in flight.attitude(first, last):
        pipeline.receive(r["message"], r["fields"], r["received_monotonic_ns"] / 1e9)
    path = []
    for n, g in zip(numbers, greys):
        s = flight.seconds(n)
        e = pipeline.update(s, pipeline.rectify(g), pipeline.orientation(s))
        path.append(e.position.copy())
    path = np.array(path)
    low, high = path.min(0), path.max(0)
    zoom = 170 / max((high - low).max(), .5)
    centre = (low + high) / 2
    spot = lambda p: (680 + (p[1] - centre[1]) * zoom, 218 - (p[0] - centre[0]) * zoom)
    seconds = len(frames) / 20 * 1.6 + 1.5

    def draw(c, t):
        c.title("Optical flow: follow the ground, photo to photo")
        i = min(len(frames) - 1, max(0, int((t - .8) * 20 / 1.6)))
        c.picture(frames[i], 16, 66, 540, show=.8)
        k = 540 / 640
        for tr in tracks:
            if tr[0][0] <= i <= tr[-1][0] and len(tr) > 3:
                tail = [(16 + s[0] * k, 66 + s[1] * k) for n, s in tr if i - 9 <= n <= i]
                c.line(tail, BLUE, 1.8)
                c.dot(*tail[-1], 2.6, YELLOW)
        c.text(680, 82, "path of the drone", 16, GREY)
        for n in range(-4, 5):
            for u, v in (((680 + n * .5 * zoom, 128), (680 + n * .5 * zoom, 308)), ((590, 218 + n * .5 * zoom), (770, 218 + n * .5 * zoom))):
                if 590 <= u[0] <= 770 and 128 <= u[1] <= 308:
                    c.line([u, v], (40, 50, 60), 1)
        c.line([spot(p) for p in path[:i + 1]], YELLOW, 2.5)
        c.dot(*spot(path[i]), 5, YELLOW)
        if made_up:
            credit(c, 54, flight)
            c.text(680, 330, "simulated flight over an image", 14, GREY)
        else:
            c.text(680, 330, "grid: about 0.5 m", 14, GREY)
        c.caption(t, [(.2, "Pick points that are easy to recognise again."), (2.4, "Find each one in the next photo, 20 times a second."),
                      (6, "The ground slides one way, so the drone moves the other way."), (9, "Add up the movements: that is the path.")])
    return draw, seconds


def slam_data(flight):
    from localnav.flow_pipeline import FlowPipeline, PipelineConfig
    from localnav.slam_tracker import SlamTracker
    numbers = flight.between(*SLAM, every=2)
    camera, tracker, shots = None, None, []
    for i, n in enumerate(numbers):
        photo = flight.photo(n)
        if tracker is None:
            f = 320 / math.tan(math.radians(33))
            camera = np.array([[f, 0, 319.5], [0, f, 179.5], [0, 0, 1.]])
            tracker = SlamTracker(camera, height_m=1.5, steady=True, every_s=.19)
        tracker.update(flight.seconds(n), photo)
        if i % 5 == 0 or i == len(numbers) - 1:
            m = tracker.map
            links = [(l.a, l.b) for l in m.links if l.step is None and l.b - l.a > 3]
            shots.append((m.a.copy(), m.b.copy(), m.piece.copy(), tracker.path(int(m.piece[0])), links, tracker.place()))
    return tracker, shots


def slam_map(flight):
    tracker, shots = slam_data(flight)
    m = tracker.map
    w, h = m.size
    box = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    from localnav.slam_map import on_ground
    # Leave room for the map at every moment: corrections move it.
    corners = np.concatenate([a[i] * on_ground(m.keyframes[i].matrix, box) + b[i] for a, b, piece, *_ in shots[::8] + shots[-1:]
                              for i in range(len(a)) if piece[i] == piece[0]])
    wide, high = np.ptp(corners.imag), np.ptp(corners.real)
    turned = high > wide                 # The long side goes across the picture.
    if turned:
        wide, high = high, wide
    zoom = min(760 / wide, 330 / high)
    mid = complex((corners.real.max() + corners.real.min()) / 2, (corners.imag.max() + corners.imag.min()) / 2)
    across = 270 if isinstance(flight, Above) else 400       # The text goes beside it.
    basis = np.array([[zoom, 0, across - mid.real * zoom], [0, zoom, 224 - mid.imag * zoom], [0, 0, 1.]]) if turned else \
        np.array([[0, zoom, across - mid.imag * zoom], [-zoom, 0, 224 + mid.real * zoom], [0, 0, 1.]])
    photos = [cv2.imdecode(np.frombuffer(k.jpeg, np.uint8), 1) for k in m.keyframes]
    spot = lambda z: tuple((basis @ [z.real, z.imag, 1])[:2])
    seconds = 13.5
    cache = {}

    def draw(c, t):
        s = min(len(shots) - 1, int(max(0, t - .5) / (seconds - 2.5) * len(shots)))
        a, b, piece, path, links, place = shots[s]
        if s not in cache:
            cache.clear()
            from anim import Canvas
            under = Canvas()
            for i in range(len(a)):
                if piece[i] == piece[0]:
                    under.warp(photos[i], basis @ np.array([[a[i].real, -a[i].imag, b[i].real], [a[i].imag, a[i].real, b[i].imag], [0, 0, 1.]]) @ m.keyframes[i].matrix)
            cache[s] = under.image
        c.image.paste(cache[s])
        for i, j in links:
            new = s > 0 and (i, j) not in shots[max(0, s - 4)][4]
            if j < len(piece) and piece[i] == piece[j] == piece[0]:
                c.line([spot(b[i]), spot(b[j])], YELLOW if new else GREEN, 3 if new else 1.2, 1 if new else .7)
        c.line([spot(z) for z in path], BLUE, 2)
        for i in range(len(a)):
            if piece[i] == piece[0]:
                c.dot(*spot(b[i]), 2.6, WHITE)
        if place.known and place.piece == piece[0]:
            c.polygon([spot(place.a * z + place.b) for z in on_ground(m.keyframes[0].matrix, box)], None, YELLOW, 1, 2)
        c.box(0, 0, WIDTH, 50, None, fill=(0, 0, 0))
        c.title("SLAM: draw the map while using it")
        c.text(786, 60, f"{len(a)} photos kept, {len(links)} places recognised", 15, WHITE, anchor="rm")
        c.box(0, 404, WIDTH, 46, None, fill=(0, 0, 0))
        if isinstance(flight, Above):
            credit(c, 76, flight)
            return c.caption(t, [(.2, "Simulated flight over an image. Yellow frame: what the camera sees."), (3.4, "Each new view is added to the map."),
                                 (6.4, "The blue path and the map come from the same photos."), (10, "Back at the start: it knows this place, and corrects the map.")])
        c.caption(t, [(.2, "Real flight, no GPS. Yellow frame: what the camera sees."), (2.6, "Yellow line: a place seen before is recognised, and the map corrected."),
                      (5.6, "Each new view is added to the map."), (9.5, "The blue path and the map come from the same photos.")])
    return draw, seconds


def springs(_):
    rng = np.random.default_rng(3)
    corners = np.array([(0, 0), (4, 0), (4, 2.2), (0, 2.2)], float)
    way = np.concatenate([np.linspace(corners[i], corners[(i + 1) % 4], 6, endpoint=False) for i in range(4)] + [corners[:1]])
    moves = np.diff(way, axis=0)
    wrong = moves + rng.normal(0, .03, moves.shape) + [.032, -.022]
    guess = np.vstack([[0, 0], np.cumsum(wrong, 0)])
    n = len(guess)
    rows, goal = [np.eye(n)[0] * 100], [np.zeros(2)]
    for i, d in enumerate(wrong):
        rows.append(np.eye(n)[i + 1] - np.eye(n)[i])
        goal.append(d)
    rows.append((np.eye(n)[-1] - np.eye(n)[0]) * 12)
    goal.append(np.zeros(2))
    solved = np.linalg.lstsq(np.array(rows), np.array(goal), rcond=None)[0]
    spot = lambda p: (225 + p[0] * 82, 325 - p[1] * 82)

    def zigzag(c, a, b, colour, show):
        a, b = np.asarray(a), np.asarray(b)
        d = b - a
        side = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-6) * 4
        c.line([a, *[a + d * (.15 + .7 * i / 8) + side * (-1) ** i for i in range(9)], b], colour, 1.5, show)

    def draw(c, t):
        c.title("Loop closure: share out the error")
        fixed = step(t, 7.2, 2)
        here = guess + (solved - guess) * fixed
        walked = min(n - 1, max(0, (t - .8) / 3.6 * (n - 1)))
        c.line([spot(p) for p in way], GREY, 1.4, .6)
        for i in range(int(walked)):
            zigzag(c, spot(here[i]), spot(here[i + 1]), BLUE, 1)
        for i in range(int(walked) + 1):
            c.dot(*spot(here[i]), 5, YELLOW if i in (0, n - 1) else WHITE)
        gap = step(t, 5, .6)
        c.line([spot(here[-1]), spot(here[0])], RED, 3, gap * (1 - step(t, 7.2, 1.8)))
        c.ring(*spot(here[0]), 13 + 3 * math.sin(t * 5), YELLOW, 2, gap)
        c.text(786, 66, "made-up numbers", 14, GREY, anchor="rm")
        c.text(786, 86, "grey: the true path", 14, GREY, anchor="rm")
        c.caption(t, [(.2, "Each photo is a ring. Flow ties it to the next with a spring."), (3, "Every step is a little wrong, and it adds up."),
                      (5, "Back at the start: “I know this place!” Red is the error."), (7.2, "Let go. The springs pull every photo a little, not just the last."),
                      (9.6, "One recognised place improves the whole path.")])
    return draw, 12


def fusion(_):
    rng = np.random.default_rng(5)
    count = 140
    s = np.linspace(0, 1, count)
    true = np.stack([90 + 620 * s, 250 - 95 * np.sin(s * 5.2)], 1)
    moves = np.diff(true, axis=0)
    drift = np.cumsum(rng.normal(0, .25, (count, 2)) + [0.05, .42], 0)
    flow = true + drift
    places, sizes, fixed, error, size = [], [], [], np.zeros(2), 5.
    for i in range(count):
        if i:
            error = error + (drift[i] - drift[i - 1])
            size += .42
        if i and i % 28 == 0:
            measured = true[i] + rng.normal(0, 3, 2)
            gain = size ** 2 / (size ** 2 + 4 ** 2)
            fixed.append((i, measured, size))
            error = error + gain * (measured - true[i] - error)
            size = size * math.sqrt(1 - gain)
        places.append(true[i] + error)
        sizes.append(size)
    places = np.array(places)

    def draw(c, t):
        c.title("Joining flow and map: trust each one the right amount")
        i = int(min(count - 1, max(0, (t - .6) / 9 * count)))
        c.line(true[:i + 1], GREY, 1.5, .8)
        c.line(flow[:i + 1], RED, 1.8, .9)
        c.line(places[:i + 1], BLUE, 2.6)
        for k, m, before in fixed:
            if k <= i:
                age = (i - k) / 14
                c.dot(*m, 5, GREEN)
                c.ring(*m, 7 + 22 * min(1, age), GREEN, 2, 1 - age)
        c.ring(*places[i], sizes[i] * 2, YELLOW, 2)
        c.dot(*places[i], 5, YELLOW)
        for n, (words, colour) in enumerate((("true path", GREY), ("flow alone", RED), ("flow and map", BLUE), ("place found on the map", GREEN))):
            c.line([(560, 74 + 20 * n), (584, 74 + 20 * n)], colour, 3)
            c.text(592, 74 + 20 * n, words, 15, WHITE, anchor="lm")
        c.text(14, 74, "made-up numbers", 14, GREY, anchor="lm")
        c.caption(t, [(.2, "Flow is quick and smooth, but its error keeps growing."), (2.6, "Yellow circle: how unsure we are. A map match shrinks it."),
                      (6, "Unsure? Believe the map more. Sure? Believe flow more."), (9, "This is a Kalman filter.")])
    return draw, 11


def network(flight, encoders=ROOT / "weights/onnx_v2_small_ground"):
    import onnx
    import onnxruntime
    from localnav.retrieval import Encoder, preprocess
    if isinstance(flight, Town):        # A map without a hole in the middle.
        flight = Town(lanes=True)
    query = flight.photo(PAIR[0])
    if isinstance(flight, Above):       # Turned and in duller light, so it isn't simply a copy of the map.
        query = np.uint8(cv2.rotate(query, cv2.ROTATE_180) * .75 + 22)
    tracker, _ = slam_data(flight)
    drawn, scale, _ = tracker.map.picture((1500, 1500), place=None)
    # Pieces of the drone's own map about as large as one photo, cut only where the map is complete.
    size = int(1.35 / scale)
    whole = (drawn != 32).any(2)         # Where nothing was drawn it is this grey.
    spots = [(y, x) for y in range(0, drawn.shape[0] - size, size // 2) for x in range(0, drawn.shape[1] - size, size // 2)
             if whole[y:y + size, x:x + size].mean() > .97]
    tiles = [drawn[y:y + size, x:x + size] for y, x in spots]
    model = onnx.load(str(encoders / "drone.onnx"))
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in onnx.shape_inference.infer_shapes(model).graph.value_info}
    layers = [(n.output[0], shapes.get(n.output[0], [])) for n in model.graph.node if n.op_type == "Conv"]
    layers = [(n, s) for n, s in layers if len(s) == 4]
    picks = [next((n for n, s in layers if s[2] == edge), None) for edge in (128, 64, 32, 16)]
    picks = [p for p in picks if p]
    for p in picks:
        model.graph.output.append(onnx.helper.make_tensor_value_info(p, onnx.TensorProto.FLOAT, None))
    session = onnxruntime.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    maps = session.run(picks, {session.get_inputs()[0].name: preprocess(query)})
    sheets = []
    for m in maps:
        strong = np.argsort(-m[0].std((1, 2)))[:3]
        sheets.append([cv2.applyColorMap(np.uint8(255 * np.clip((m[0, k] - np.percentile(m[0, k], 1)) / (np.ptp(np.percentile(m[0, k], [1, 99])) + 1e-6), 0, 1)),
                                         cv2.COLORMAP_VIRIDIS) for k in strong])
    vector = Encoder(encoders / "drone.onnx")(query)[0]
    look = Encoder(encoders / "sat.onnx")
    words = np.array([look(tile)[0] for tile in tiles])
    likeness = words @ vector
    order = np.argsort(-likeness)[:5]
    # The project's own check: SIFT, then MAGSAC. How many points agree on one alignment?
    from localnav.registration_verified import two_way_pairs
    checked, (pq, wq) = [], sift(query)
    for i in order:
        pt, wt = sift(cv2.resize(tiles[i], (360, 360)))
        r, q = two_way_pairs(wq, wt)
        found = (None, None)
        if len(r) >= 4:
            found = cv2.findHomography(np.float32([pq[k].pt for k in r]), np.float32([pt[k].pt for k in q]), cv2.USAC_MAGSAC, 3.,
                                       maxIters=5000, confidence=.999)
        checked.append(int(found[1].sum()) if found[0] is not None else 0)
    winner = int(np.argmax(checked))
    print("network: agreeing points", checked)
    print("network: pieces", len(tiles), "best", likeness[order].round(2).tolist())
    show_dims = np.linspace(0, 511, 96).astype(int)
    bar = lambda c, v, x, y, w, show: [c.box(x + i * w / 96, y, w / 96 + .4, 16, None, show=show,
                                             fill=mix(BLUE, ORANGE, np.clip(.5 + v[d] * 6, 0, 1))) for i, d in enumerate(show_dims)]

    def draw(c, t):
        c.title("The neural network: a photo becomes a point in space")
        away = step(t, 6.4, .8)
        if isinstance(flight, Above):
            credit(c, 54, flight)
        c.picture(query, 20, 66, 190, show=step(t, .2, .5))
        for i, sheet in enumerate(sheets):
            edge = (118, 96, 78, 62)[i]
            for k, image in enumerate(sheet[::-1]):
                on = step(t, 1.2 + .8 * i + .1 * k, .5) * (1 - away)
                x = 240 + i * 138 + (2 - k) * 9
                c.picture(image, x, 122 - edge / 2 + (2 - k) * 9, edge, edge, on)
            c.text(240 + i * 138 + 55, 206, f"{maps[i].shape[1]} maps, {maps[i].shape[2]} × {maps[i].shape[3]}", 13, GREY, step(t, 1.4 + .8 * i, .5) * (1 - away))
        fly = step(t, 5, .7)
        if fly > .01:
            y = 250 - 145 * away
            bar(c, vector, 236, y, 540, fly)
            c.text(506, y + 30, "512 numbers: the photo's fingerprint", 15, GREY, fly)
        for r, i in enumerate(order):
            on = step(t, 7.2 + .3 * r, .5)
            x = 24 + r * 154
            c.picture(tiles[i], x, 196, 128, 128, on)
            c.box(x, 196, 128, 128, GREY, 1, on)
            c.box(x, 196, 128, 128, GREEN, 3, step(t, 9.8, .5) * (r == winner))
            bar(c, words[i], x, 332, 128, on)
            c.text(x + 64, 366, f"likeness {likeness[i]:.2f}", 15, WHITE, on)
            c.text(x + 64, 386, f"{checked[r]} points agree", 14, GREEN if r == winner else GREY, step(t, 9.4 + .1 * r, .4))
        c.caption(t, [(.2, "The network looks for patterns, first small, then larger."), (5, "At the end, only a list of 512 numbers is left."),
                      (6.8, f"Every piece of the map has such a list too. Best 5 of {len(tiles)}:"), (9.2, "The network only suggests. SIFT and RANSAC check, and decide.")])
    return draw, 12


SCENES = dict(pixels=pixels, sift_points=sift_points, sift_words=sift_words, matching=matching, ransac=ransac, alignment=alignment,
              optical_flow=optical_flow, network=network, slam_map=slam_map, springs=springs, fusion=fusion)

PARK = ("matching", "ransac", "alignment", "optical_flow", "slam_map", "network")     # Scenes about a moving camera.


def make(job):
    name, session, output, still, park = job
    cv2.setNumThreads(1)
    draw, seconds = SCENES[name](Park() if park else Flight(session) if session else Town() if name in PARK else Gate())
    if still:
        from anim import Canvas
        shots = []
        for i in range(6):
            canvas = Canvas()
            draw(canvas, seconds * (i + .9) / 6)
            shots.append(canvas.done())
        sheet = np.vstack([np.hstack(shots[k:k + 2]) for k in (0, 2, 4)])
        cv2.imwrite(str(output / f"{name}.png"), sheet[:, :, ::-1])
    else:
        save(draw, seconds, output / f"{name}.gif", 48 if name == "optical_flow" else 128)
    return name


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("session", type=Path, nargs="?", help="a recorded flight, instead of the open photos")
    p.add_argument("--output", type=Path, default=Path("docs/images/steps"))
    p.add_argument("--only", nargs="+", choices=SCENES)
    p.add_argument("--stills", action="store_true", help="save six moments of each scene as one PNG, for checking")
    p.add_argument("--park", action="store_true", help="use the Kowloon Park images (keep the results private, see Park)")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    a.only = a.only or (list(PARK) if a.park else list(SCENES))
    a.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as pool:
        for job in [pool.submit(make, (name, a.session, a.output, a.stills, a.park)) for name in a.only]:
            try:
                job.result()
            except Exception as error:
                print("FAILED", repr(error)[:600], flush=True)


if __name__ == "__main__":
    main()
