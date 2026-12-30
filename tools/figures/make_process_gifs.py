"""Draw the second set of animations for docs/guides/step_by_step.md: one for every other process in the project.

Scenes in REAL and ROUTE use open photos unless a recording is given, FLOWN needs a simulated hold. The others only explain an idea with made-up numbers.

    python tools/figures/make_process_gifs.py --session SESSION --flight output/flow_hold_.../clean_1 --output docs/images/steps
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools/figures"), str(ROOT / "tools/mapping")]
import cv2
import numpy as np

from anim import BLUE, DIM, GREEN, GREY, ORANGE, RED, TEAL, WHITE, YELLOW, Canvas, mix, save, smooth, step
from make_step_gifs import PAIR, SLAM, Above, Flight, Gate, Park, Town, credit, grey, sift

MADE_UP = "made-up numbers"


def note(c, words=MADE_UP):
    c.text(786, 60, words, 14, GREY, anchor="rm")


def drone(c, x, y, lean=0., size=26., show=1.):
    """A small drone from the side."""
    u, v = np.array([math.cos(lean), math.sin(lean)]), np.array([-math.sin(lean), math.cos(lean)])
    p = np.array([x, y])
    c.line([p - u * size, p + u * size], WHITE, 3, show)
    for s in (-1, 1):
        tip = p + s * u * size
        c.line([tip, tip - v * 7], WHITE, 2, show)
        c.line([tip - v * 7 - u * 11, tip - v * 7 + u * 11], GREY, 2, show)
    c.polygon([p - u * 6 + v * 2, p + u * 6 + v * 2, p + u * 4 + v * 10, p - u * 4 + v * 10], BLUE, show=show)
    return p + v * 10


def from_above(c, x, y, heading=0., size=13., colour=WHITE, show=1.):
    for k in range(4):
        a = heading + math.pi / 4 + k * math.pi / 2
        q = x + size * math.cos(a), y + size * math.sin(a)
        c.line([(x, y), q], colour, 2, show)
        c.ring(*q, size * .45, colour, 1.4, show)


# --- ideas, with made-up numbers ----------------------------------------------------------------

def camera():
    ground, focal = 350, 46

    def draw(c, t):
        c.title("From pixels to metres")
        note(c, "not to scale")
        high = 110 + 110 * step(t, 5.2, 1.6)
        x, y = 330, ground - high
        c.line([(60, ground), (740, ground)], GREY, 2)
        eye = drone(c, x, y - 10)
        off = 34.
        spot = np.array([x + off / focal * (ground - eye[1]), ground])
        chip = eye[1] + focal
        c.line([(eye[0] - 48, chip), (eye[0] + 48, chip)], BLUE, 3, step(t, .8, .5))
        c.text(eye[0] - 56, chip, "picture", 16, BLUE, step(t, .8, .5), anchor="rm")
        c.grow(eye, spot, step(t, 1.6, .8), YELLOW, 2)
        c.line([eye, (eye[0], ground)], GREY, 1.2, step(t, 1.6, .5))
        on = step(t, 2.4, .5)
        c.line([(eye[0], chip), (eye[0] + off, chip)], ORANGE, 5, on)
        c.text(eye[0] + off + 8, chip - 12, "pixels", 17, ORANGE, on, anchor="lm")
        c.line([(eye[0], ground), spot], GREEN, 5, on)
        c.text((eye[0] + spot[0]) / 2, ground + 20, "metres", 17, GREEN, on)
        tall = step(t, 3.2, .5)
        c.arrow((x - 150, (eye[1] + ground) / 2), (x - 150, eye[1]), TEAL, 2, tall)
        c.arrow((x - 150, (eye[1] + ground) / 2), (x - 150, ground), TEAL, 2, tall)
        c.text(x - 162, (eye[1] + ground) / 2, "height", 17, TEAL, tall, anchor="rm")
        c.text(600, 120, "metres = pixels × height ÷ focal length", 18, WHITE, step(t, 3.4, .6))
        c.caption(t, [(.2, "Each pixel looks along one straight line."), (2.4, "Two triangles with the same shape, one small and one large."),
                      (5, "Twice as high: the same pixels now cover twice the metres."), (7.4, "So a height that is 5% wrong makes every distance 5% wrong.")])
    return draw, 9.5


def tilt():
    ground, high = 350, 210

    def draw(c, t):
        c.title("Leaning is not moving")
        note(c, "not to scale")
        lean = math.radians(14) * (step(t, 1.2, 1) - step(t, 3, 1) + step(t, 5.2, 1))
        c.line([(60, ground), (740, ground)], GREY, 2)
        for i in range(17):
            c.dot(80 + 40 * i, ground, 3.5, GREY)
        eye = drone(c, 400, ground - high, lean)
        for a, colour in ((-.5, BLUE), (.5, BLUE), (0, YELLOW)):
            angle = lean + a
            c.line([eye, (eye[0] - math.tan(angle) * (ground - eye[1]), ground)], colour, 2)
        sees = eye[0] - math.tan(lean) * (ground - eye[1])
        c.dot(sees, ground, 7, YELLOW)
        fixed = step(t, 6.8, .8)
        c.line([eye, (eye[0], ground)], GREEN, 2.5, fixed)
        c.dot(eye[0], ground, 7, GREEN, fixed)
        c.arrow((sees, ground + 18), (eye[0], ground + 18), GREEN, 3, fixed, 9)
        c.text(640, 150, f"lean {abs(math.degrees(lean)):.0f}°", 20, YELLOW)
        c.caption(t, [(.2, "Hovering. The yellow line is the middle of the picture."), (1.2, "A small lean, and the whole picture slides. The drone didn't move!"),
                      (5, "The Pixhawk measures the lean many times a second."), (6.8, "So we take it out, and only real movement is left.")])
    return draw, 9.5


def lens():
    lines = [np.column_stack([np.full(41, x), np.linspace(-1, 1, 41)]) for x in np.linspace(-1.6, 1.6, 9)]
    lines += [np.column_stack([np.linspace(-1.6, 1.6, 41), np.full(41, y)]) for y in np.linspace(-1, 1, 6)]

    def draw(c, t):
        c.title("Calibrating the lens")
        note(c)
        k = -.075 * (1 - step(t, 4.6, 1.8))
        place = lambda p, k: (400 + 165 * p[0] * (1 + k * (p @ p)), 225 + 150 * p[1] * (1 + k * (p @ p)))
        for l in lines:
            c.line([place(p, 0) for p in l], DIM, 1, step(t, 2.4, .6))
            c.line([place(p, k) for p in l], BLUE, 2)
        for x in np.linspace(-1.6, 1.6, 9):
            for y in np.linspace(-1, 1, 6):
                p = np.array([x, y])
                c.dot(*place(p, k), 3.5, YELLOW, step(t, 1.2, .5))
                c.arrow(place(p, k), place(p, 0), RED, 1.6, step(t, 2.6, .5) * (1 - step(t, 4.6, .8)), 5)
        c.caption(t, [(.2, "A board of straight lines, as a real lens shows it: bent."), (1.4, "The program finds the corners, whose true pattern it knows."),
                      (2.8, "Red: how far each one is from where it should be."), (4.6, "Find the bend that explains them all, and undo it."),
                      (7, "Every later photo is straightened the same way.")])
    return draw, 8.8


def height():
    true = lambda s: .4 + 1.1 * smooth(s / 4) - .5 * smooth((s - 7) / 2)
    rng = np.random.default_rng(2)
    seen = [(s, true(s) + rng.normal(0, .012)) for s in np.arange(0, 10, .12) if not 4.6 < s < 6.2]
    air = [(s, true(s) + .3 + rng.normal(0, .035)) for s in np.arange(0, 10, .08)]
    spot = lambda s, h: (70 + 66 * s, 360 - 125 * h)

    def draw(c, t):
        c.title("Knowing the height")
        note(c)
        now = min(10., max(0., t - .6) * 1.15)
        c.line([spot(0, 0), spot(10, 0)], GREY, 2)
        c.text(72, 80, "height", 15, GREY, anchor="lm")
        c.text(730, 376, "time", 15, GREY, anchor="rm")
        for s, h in air:
            if s <= now:
                c.dot(*spot(s, h), 1.8, TEAL, .8)
        for s, h in seen:
            if s <= now:
                c.dot(*spot(s, h), 3, YELLOW)
        gap = [s for s in np.linspace(4.56, 6.24, 18) if s <= now]
        base = true(4.56) - np.mean([h for s, h in air if 4.3 < s < 4.8])
        c.line([spot(s, np.mean([h for q, h in air if abs(q - s) < .25]) + base) for s in gap], ORANGE, 3)
        for i, (words, colour) in enumerate((("distance sensor", YELLOW), ("air pressure", TEAL), ("bridged", ORANGE))):
            c.dot(600, 290 + 20 * i, 4, colour)
            c.text(612, 290 + 20 * i, words, 15, WHITE, anchor="lm")
        c.caption(t, [(.2, "The distance sensor is exact, but it can drop out."), (3, "Air pressure is always there, but shaky and shifted."),
                      (4.8, "So in a gap, use only how much the pressure changed."), (7.2, "For 2 seconds at most. After that: “height unknown”.")])
    return draw, 10


def clocks():
    lean = lambda s: 12 * math.sin(s * 1.5) + 4 * math.sin(s * 3.1)
    at = lambda s, v=0: (60 + 84 * s, 200 - 6 * v)
    samples = np.arange(.25, 8, .5)
    photo = 4.48

    def draw(c, t):
        c.title("Two clocks, one moment")
        note(c)
        now = max(0., t - .4) * 2.6
        for s in samples:
            if s < now:
                c.dot(*at(s, lean(s)), 4.5, BLUE)
        c.text(60, 84, "lean, from the Pixhawk", 16, BLUE, anchor="lm")
        c.line([at(0, -20), at(8, -20)], GREY, 1.5)
        shot = step(t, 2.8, .4)
        c.line([(at(photo)[0], 100), (at(photo)[0], 350)], YELLOW, 2, shot)
        c.box(at(photo)[0] - 24, 334, 48, 30, YELLOW, 2, shot, fill=(50, 50, 20))
        c.text(at(photo)[0] + 34, 350, "photo taken", 16, YELLOW, shot, anchor="lm")
        late = step(t, 4.2, .6) * (1 - step(t, 6, .4))
        c.arrow((at(photo)[0], 296), (at(photo)[0] + 116, 296), RED, 2.5, late, 9)
        c.text(at(photo)[0] + 124, 296, "arrives later", 16, RED, late, anchor="lm")
        near = [s for s in samples if abs(s - photo) < .5]
        x = step(t, 6.2, .7)
        c.grow(at(near[0], lean(near[0])), at(near[1], lean(near[1])), x, GREEN, 3)
        share = (photo - near[0]) / (near[1] - near[0])
        c.dot(*at(photo, lean(near[0]) * (1 - share) + lean(near[1]) * share), 7, GREEN, step(t, 7, .4))
        c.caption(t, [(.2, "The Pixhawk reports how the drone leans, many times a second."), (2.8, "The camera takes a photo in between."),
                      (4.2, "It reaches the program late, so “now” would be the wrong moment."), (6.2, "Both are put on one clock, and the lean is read off for that instant.")])
    return draw, 9.5


def keyframes():
    rng = np.random.default_rng(9)
    n = 90
    step_error = rng.normal(0, 3.1, (n, 2)) + [.18, .1]
    chain = np.cumsum(step_error, 0)
    held = rng.normal(0, 3.1, (n, 2))
    where = np.array([(215, 225), (585, 225)])

    def draw(c, t):
        c.title("Keyframes: don't add up errors you don't have to")
        c.text(786, 384, MADE_UP, 14, GREY, anchor="rm")
        i = int(min(n - 1, max(0, (t - 1) * 11)))
        for k, (path, words, colour) in enumerate(((chain, "compared with the photo just before", RED), (held, "compared with one kept photo", GREEN))):
            o = where[k]
            c.text(o[0], 74, words, 17, colour)
            c.box(o[0] - 150, 98, 300, 270, DIM, 1)
            c.line([(o[0] - 8, o[1]), (o[0] + 8, o[1])], GREY, 2)
            c.line([(o[0], o[1] - 8), (o[0], o[1] + 8)], GREY, 2)
            pts = [np.clip(o + p, o - [146, 125], o + [146, 140]) for p in path[:i + 1]]
            c.line(pts, colour, 1.4, .7)
            c.dot(*pts[-1], 6, colour)
        c.caption(t, [(.2, "A drone hovers over one spot. Every measurement is a little wrong."), (2.6, "Photo to photo, the small errors add up and it drifts away."),
                      (5.6, "Measured against one kept photo, they don't."), (7.8, "A new photo is kept only when the old one is nearly out of view.")])
    return draw, 10


def training():
    rng = np.random.default_rng(4)
    count, angles = 6, None
    a, b = rng.uniform(0, 2 * math.pi, count), rng.uniform(0, 2 * math.pi, count)
    history = [(a.copy(), b.copy())]

    def loss(x):
        x, y = x[:count], x[count:]
        s = np.cos(x[:, None] - y[None]) / .25
        return float(sum(-np.diag(m) + np.log(np.exp(m).sum(1)) for m in (s, s.T)).sum())
    z = np.r_[a, b]
    for _ in range(260):
        grad = np.array([(loss(z + e) - loss(z - e)) / 2e-4 for e in np.eye(2 * count) * 1e-4])
        z = z - .02 * grad
        history.append((z[:count].copy(), z[count:].copy()))
    colours = (BLUE, YELLOW, GREEN, RED, TEAL, ORANGE)
    o, r = np.array([400, 226]), 150

    def draw(c, t):
        c.title("Training the network")
        note(c, "a toy with 6 places and 2 numbers")
        x, y = history[int(260 * min(1, max(0, (t - 3.4) / 4.6)) ** 1.6)]
        c.ring(*o, r, DIM, 1.5)
        for i in range(count):
            p, q = (o + r * np.array([math.cos(v[i]), math.sin(v[i])]) for v in (x, y))
            c.line([p, q], colours[i], 1.4, .6)
            c.dot(*p, 8, colours[i])
            c.box(q[0] - 7, q[1] - 7, 14, 14, WHITE, 1.4, 1, fill=colours[i])
        c.dot(56, 120, 8, GREY)
        c.text(74, 120, "drone photo", 16, WHITE, anchor="lm")
        c.box(49, 143, 14, 14, WHITE, 1.4, 1, fill=GREY)
        c.text(74, 150, "map photo", 16, WHITE, anchor="lm")
        c.text(48, 180, "same colour: same place", 15, GREY, anchor="lm")
        c.caption(t, [(.2, "Before training, the photos land anywhere."), (1.9, "Rule: pull the same place together, push different places apart."),
                      (3.6, "Repeat thousands of times, a small nudge each time."), (8, "Now a drone photo lands next to its own map photo.")])
    return draw, 9.6


def teacher():
    rng = np.random.default_rng(1)
    n = 6
    v = rng.normal(size=(n, 3)) + np.repeat(rng.normal(size=(3, 3)) * 1.6, 2, 0)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    goal = (v @ v.T + 1) / 2
    first = rng.uniform(.2, .9, (n, n))
    first = (first + first.T) / 2
    np.fill_diagonal(first, 1)

    def table(c, m, x, words, colour, show=1.):
        c.text(x + 105, 92, words, 17, colour, show)
        for i in range(n):
            for j in range(n):
                c.box(x + j * 35, 112 + i * 35, 33, 33, None, fill=mix((14, 22, 34), colour, float(np.clip(m[i, j], 0, 1)) ** 1.6), show=show)

    def draw(c, t):
        c.title("Learning from a bigger network")
        note(c)
        x = step(t, 4, 3.4)
        table(c, goal, 90, "teacher: large and slow", ORANGE, step(t, .3, .6))
        table(c, first * (1 - x) + goal * x, 500, "ours: small and quick", BLUE, step(t, 1.8, .6))
        c.arrow((325, 216), (475, 216), WHITE, 3, step(t, 3.6, .5), 12)
        c.text(400, 196, "copy this", 16, WHITE, step(t, 3.6, .5))
        c.caption(t, [(.3, "Each square: how alike the teacher finds two places."), (1.9, "At first, our small network disagrees."),
                      (4, "It is trained until its table looks like the teacher's."), (7.4, "The knowledge moves over. The size doesn't.")])
    return draw, 9.2


def search():
    rng = np.random.default_rng(12)
    ways = np.sort(rng.uniform(0, 2 * math.pi, 15))
    ask = ways[4] + .09
    order = np.argsort(-np.cos(ways - ask))
    o, r = np.array([250, 226]), 145

    def draw(c, t):
        c.title("Searching the map")
        note(c, "2 numbers here, 512 in reality")
        tip = lambda a, k=1.: o + k * r * np.array([math.cos(a), math.sin(a)])
        best = step(t, 6, .5)
        for i, a in enumerate(ways):
            win = i == order[0]
            c.arrow(o, tip(a), GREEN if win and best > .5 else BLUE, 3 if win and best > .5 else 1.8, step(t, .4 + .05 * i, .4) * (1 if win else 1 - .55 * best), 8)
        c.arrow(o, tip(ask, 1.12), YELLOW, 3.5, step(t, 2, .5), 11)
        for k, i in enumerate(order[:7]):
            on, score = step(t, 3.6 + .2 * k, .4), math.cos(ways[i] - ask)
            c.text(480, 110 + 34 * k, f"piece {i + 1}", 16, WHITE, on, anchor="lm")
            c.box(550, 102 + 34 * k, max(1, 150 * score * on), 16, None, fill=GREEN if k == 0 and best > .5 else BLUE, show=on)
            c.text(712, 110 + 34 * k, f"{score:.2f}", 16, WHITE, on, anchor="lm")
        c.caption(t, [(.2, "Each arrow is one piece of the map, worked out before the flight."), (2, "The camera photo becomes an arrow too."),
                      (3.6, "Likeness is how closely two arrows point the same way."), (6, "The closest few go on to SIFT and RANSAC to be checked.")])
    return draw, 8.6


def correction():
    from localnav.flow_odometry import Estimate
    from localnav.slam_runtime import Corrector
    box, rows, answers = Corrector(), [], []
    n = 260
    for i in range(n):
        s = i / 10
        true = np.array([.35 * s, .8 * math.sin(s / 4)])
        flow = true + [.012 * s, .021 * s]
        e = Estimate(s, "tracking", flow, np.zeros(2), .03 + .012 * s, 100, 0, "")
        out = box.flow(e)
        rows.append((*true, *flow, *out.position))
        if i and i % 20 == 0:
            wrong = i in (120, 200)
            place = true + (np.array([-.5, 1.05]) if wrong else np.array([.01, -.01]))
            if i == 20:
                place = flow
            answers.append((i, place + 0, box.place(s, place, 0, .02)))
    rows = np.array(rows)
    spot = lambda p: (50 + p[0] * 76, 235 - p[1] * 100)

    def draw(c, t):
        c.title("How SLAM corrects the drone")
        note(c, "made-up flight, our real correction code")
        i = int(min(n - 1, max(0, (t - .6) / 9 * n)))
        for k, colour, w in ((0, GREY, 1.6), (2, RED, 1.8), (4, BLUE, 3)):
            c.line([spot(p) for p in rows[:i + 1, k:k + 2]], colour, w)
        for at, p, action in answers:
            if at <= i:
                fine = action in ("used", "repeated")
                c.dot(*spot(p), 5, GREEN if fine else RED)
                if not fine:
                    x, y = spot(p)
                    c.line([(x - 9, y - 9), (x + 9, y + 9)], RED, 2.5)
                    c.line([(x - 9, y + 9), (x + 9, y - 9)], RED, 2.5)
                    c.text(x, y - 20, "refused", 15, RED)
        from_above(c, *spot(rows[i, 4:6]), show=1)
        for k, (words, colour) in enumerate((("true path", GREY), ("flow alone", RED), ("what the drone gets", BLUE), ("SLAM's answer", GREEN))):
            c.line([(50, 320 + 20 * k), (74, 320 + 20 * k)], colour, 3)
            c.text(82, 320 + 20 * k, words, 15, WHITE, anchor="lm")
        c.caption(t, [(.2, "Flow steers, 20 times a second. SLAM answers less often."), (2.8, "The position slides over gently. It never jumps."),
                      (5, "An answer that can't be true is refused."), (8, "And if SLAM stops, flow simply carries on.")])
    print("correction:", [(a, w) for a, _, w in answers])
    return draw, 10.6


def hold():
    dt, x, v, rows, seen = .02, 0., 0., [], 0.
    lean, total = 0., 0.
    for i in range(int(12 / dt)):
        s = i * dt
        wind = 1.6 if 2.5 < s < 7.5 else 0.
        error = -x
        total = np.clip(total + error * dt, -2, 2)
        want = np.clip(3.2 * error + 1.1 * total - 2.9 * v, -4, 4)
        lean += (want - lean) * dt / .18
        v += (lean + wind - .25 * v) * dt
        x += v * dt
        rows.append((x, lean, wind))
    rows = np.array(rows)

    def draw(c, t):
        c.title("Holding still is constant work")
        note(c, "made-up numbers, simple model")
        i = int(min(len(rows) - 1, max(0, t - .5) / dt))
        x, lean, wind = rows[i]
        px = 400 + x * 230
        c.line([(60, 210), (740, 210)], DIM, 1.5)
        c.line([(400, 196), (400, 224)], GREEN, 3)
        c.text(400, 240, "target", 15, GREEN)
        drone(c, px, 150, math.atan(lean / 9.81) * 1.6, 34)
        c.arrow((400 + 8 * np.sign(px - 400), 180), (px, 180), RED, 2.5, float(abs(px - 400) > 12), 7)
        for k in range(4):
            y, move = 84 + 26 * k, (t * 150 + 60 * k) % 130
            c.arrow((70 + move, y + 20), (112 + move, y + 20), TEAL, 2, float(wind > 0) * .9, 7)
        c.text(120, 72, "wind", 16, TEAL, float(wind > 0))
        for k in range(0, i, 6):
            u = 60 + 680 * k / len(rows)
            c.dot(u, 325 - rows[k, 0] * 150, 1.8, RED)
            c.dot(u, 325 - rows[k, 1] * 18, 1.8, BLUE)
        c.line([(60, 325), (740, 325)], DIM, 1)
        c.text(66, 272, "red: off target    blue: lean", 14, GREY, anchor="lm")
        c.caption(t, [(.2, "The Pi says where the drone is. The Pixhawk does the flying."), (3, "Wind pushes it away, so it leans against the wind."),
                      (5.2, "It learns how much lean holds it in place."), (8, "Wind gone: it overshoots a little, and comes back.")])
    return draw, 11.5


def takeover():
    ring = lambda c, x, y, dx, dy, colour: (c.ring(x, y, 44, GREY, 2), c.line([(x, y), (x + dx * 34, y + dy * 34)], WHITE, 4), c.dot(x + dx * 34, y + dy * 34, 12, colour))

    def draw(c, t):
        c.title("Any stick takes over")
        note(c, "timing from simulated flights")
        moved = step(t, 3, .35)
        taken = step(t, 3.75, .25)
        c.polygon([(70, 180), (330, 180), (350, 330), (50, 330)], (28, 32, 38), GREY)
        ring(c, 135, 250, 0, 0, GREY)
        ring(c, 265, 250, .75 * moved, -.2 * moved, RED if moved > .1 else GREY)
        c.text(200, 352, "pilot's transmitter", 16, GREY)
        for y, words, on, colour in ((130, "Raspberry Pi: hold position", 1 - taken, BLUE), (290, "Pilot: Alt Hold", taken, GREEN)):
            c.box(430, y, 300, 62, colour, 2.5, .25 + .75 * on, fill=mix((0, 0, 0), colour, .28 * on))
            c.text(580, y + 31, words, 20, WHITE, .35 + .65 * on)
        c.arrow((350, 250), (424, 315), GREEN, 3, taken, 10)
        c.text(580, 236, "mode changes after about 0.1 to 0.2 s", 17, YELLOW, taken)
        c.caption(t, [(.2, "The Pi is flying. The pilot's hands rest on the sticks."), (3, "Something looks wrong: move any stick."),
                      (4.4, "The pilot has it. No switch, no menu, no asking the Pi."), (7, "The Pixhawk checks this by itself, so it works even if the Pi has crashed.")])
    return draw, 9.5


def whole():
    boxes = {"camera": (24, 190, 104, 58, WHITE), "flow": (190, 96, 150, 58, BLUE), "network": (190, 250, 150, 44, ORANGE), "sift": (190, 318, 150, 44, ORANGE),
             "filter": (430, 180, 130, 74, YELLOW), "pixhawk": (640, 180, 130, 74, GREEN)}
    words = {"camera": ["camera"], "flow": ["optical flow"], "network": ["neural network"], "sift": ["SIFT + RANSAC"], "filter": ["filter"], "pixhawk": ["Pixhawk", "flies"]}

    def draw(c, t):
        c.title("Everything together")
        slow = step(t, 3.2, .6)
        shown = dict(camera=1, flow=step(t, .8, .5), network=slow, sift=slow, filter=step(t, 1.6, .5), pixhawk=step(t, 1.6, .5))
        routes = [([(128, 210), (190, 125)], shown["flow"]), ([(340, 125), (430, 200)], shown["filter"]), ([(560, 217), (640, 217)], shown["pixhawk"]),
                  ([(128, 230), (190, 272)], slow), ([(265, 294), (265, 318)], slow), ([(340, 340), (430, 238)], slow)]
        for p, on in routes:
            c.arrow(*p, GREY, 1.6, on, 7)
        back = step(t, 8, .7)
        c.line([(495, 254), (495, 384), (160, 384), (160, 280), (186, 276)], TEAL, 1.6, back)
        c.text(330, 396, "where to look", 14, TEAL, back)
        for name, (x, y, w, h, colour) in boxes.items():
            c.box(x, y, w, h, colour, 2, shown[name], fill=(12, 14, 18))
            for k, line in enumerate(words[name]):
                c.text(x + w / 2, y + h / 2 + (k - (len(words[name]) - 1) / 2) * 22, line, 18, WHITE, shown[name])
        # Dots at the true pace, slowed 5 times.
        for k in range(200):
            begin = .9 + k * .25
            for (a, b), wait, on in ((routes[0][0], 0, 1), (routes[1][0], .6, shown["filter"]), (routes[2][0], 1.1, shown["pixhawk"])):
                x = (t - begin - wait) / .45
                if 0 < x < 1:
                    c.dot(*mix(a, b, x), 4.5, BLUE, on)
        for k in range(3):
            begin = 3.6 + k * 5
            for (a, b), wait in ((routes[3][0], 0), (routes[4][0], 1.6), (routes[5][0], 3.2)):
                x = (t - begin - wait) / .6
                if 0 < x < 1:
                    c.dot(*mix(a, b, x), 8, ORANGE)
        c.text(265, 82, "about 20 times a second", 14, BLUE, shown["flow"])
        c.text(268, 240, "about once a second", 14, ORANGE, slow)
        c.caption(t, [(.2, "Shown 5 times slower. Every photo goes through optical flow."), (3.2, "Now and then, one is looked up on the map."),
                      (6, "Flow is quick but drifts. The map is slow but doesn't."), (8.2, "The filter joins them, and tells the matcher where to look next.")])
    return draw, 12


def altitude():
    def draw(c, t):
        c.title("What changes when flying high")
        note(c, "drawn to scale, except the drone")
        high = 1.5 * (100 / 1.5) ** step(t, 1.6, 4)
        ground, y = 372, 92
        zoom = (ground - y - 8) / high
        half = math.tan(math.radians(33)) * high
        c.line([(20, ground), (780, ground)], GREY, 2)
        x = 330
        eye = drone(c, x, y, size=20)
        for s in (-1, 1):
            c.line([eye, (x + s * half * zoom, ground)], BLUE, 2)
        for at, wide, tall in ((-48, 14, 8), (-22, 12, 15), (12, 16, 6), (34, 10, 20), (70, 14, 12)):
            left = x + at * zoom
            if 0 < left < 780 and tall * zoom > 0 and left + wide * zoom < 800:
                c.box(left, ground - tall * zoom, wide * zoom, tall * zoom, ORANGE, 1.4, step(t, 3.6, 1), fill=(60, 36, 16))
        lean = math.tan(math.radians(1)) * high
        c.line([eye, (x + lean * zoom, ground)], RED, 2, step(t, 6.4, .5))
        for k, (words, colour) in enumerate(((f"height {high:.1f} m" if high < 10 else f"height {high:.0f} m", WHITE), (f"sees {2 * half:.0f} m across", BLUE), (f"1° of lean = {lean:.2f} m", RED))):
            c.text(560, 96 + 28 * k, words, 20, colour, 1 if k < 2 else step(t, 6.4, .5), anchor="lm")
        c.caption(t, [(.2, "Today we fly at 1 to 2 m."), (1.8, "Higher up, one photo covers far more ground."), (4.2, "But buildings stick up, so the ground isn't flat."),
                      (6.4, "And a tiny lean error becomes metres."), (8.4, "That is why a high flight also needs a satellite map.")])
    return draw, 10


# --- from recorded photos -----------------------------------------------------------------------

def homography(flight):
    photo = flight.photo(OVER if isinstance(flight, Above) else PAIR[0])
    w, h = 640, 360
    s = .6
    centre = np.array([[1, 0, 400], [0, 1, 222], [0, 0, 1.]])
    middle = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.]])

    def draw(c, t):
        c.title("Homography: four ways a flat photo can change")
        credit(c, 402, flight)
        wave = lambda b: math.sin(math.pi * min(1, max(0, (t - b) / 1.9)))
        shift, turn, size, lean = wave(.6), wave(2.7), wave(4.8), wave(6.9)
        a = .5 * turn
        k = s * (1 - .35 * size)
        m = np.array([[k * math.cos(a), -k * math.sin(a), 110 * shift], [k * math.sin(a), k * math.cos(a), 24 * shift], [0, .0016 * lean, 1.]])
        m = centre @ m @ middle
        box = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        c.polygon(cv2.perspectiveTransform(box[None], centre @ np.diag([s, s, 1.]) @ middle)[0], None, DIM, 1, 1.5)
        c.warp(photo, m)
        corners = cv2.perspectiveTransform(box[None], m)[0]
        c.polygon(corners, None, YELLOW, 1, 2)
        for q in corners:
            c.dot(*q, 6, YELLOW)
        c.caption(t, [(.4, "Shift: the drone moved sideways."), (2.6, "Turn: it changed its heading."), (4.7, "Size: it climbed or sank."),
                      (6.8, "Slant: it leaned."), (8.8, "Four corners fix all of it. That is why RANSAC picks 4 matches.")])
    return draw, 10.4


def contrast(gate):
    photo = gate.photo(None)
    g = grey(photo)
    even = cv2.createCLAHE(2., (8, 8)).apply(g)
    a = cv2.SIFT_create(4000).detect(g, None)
    b = cv2.SIFT_create(4000, contrastThreshold=.015).detect(even, None)
    shown = [np.random.default_rng(1).permutation(len(p)) for p in (a, b)]

    def draw(c, t):
        c.title("Boosting faint details")
        credit(c)
        for k, (image, points, words, begin) in enumerate(((g, a, "as taken, usual settings", .3), (even, b, "after CLAHE, more sensitive", 3))):
            on, x = step(t, begin, .7), 14 + 392 * k
            c.picture(image, x, 96, 380, show=on)
            c.text(x + 190, 80, words, 17, WHITE, on)
            many = int(len(points) * step(t, begin + 1, 1.4))
            for i in shown[k][:many]:
                c.dot(x + points[i].pt[0] * 380 / 640, 96 + points[i].pt[1] * 380 / 640, 1.8, YELLOW, .85)
            c.text(x + 190, 336, f"{many} points" + (" (our limit)" if many >= 4000 else ""), 24, YELLOW, on)
        c.caption(t, [(.3, "A hazy photo. SIFT finds little to hold on to."), (3, "CLAHE stretches the contrast in each small area by itself."),
                      (5.6, "Faint buildings become usable points. On our drone, stones and stains do.")])
    print("contrast:", len(a), len(b))
    return draw, 8


OVER = 2420                  # The flying camera's photo used to explain following a patch.


def lucas_kanade(flight):
    old = grey(flight.photo(OVER if isinstance(flight, Above) else PAIR[0]))
    new = cv2.warpAffine(old, np.float32([[1, 0, -8.4], [0, 1, -6.2]]), (640, 360), borderMode=cv2.BORDER_REPLICATE)
    from localnav.flow_odometry import ground_points
    spots = ground_points(old, 200)[:, 0]
    moved, ok, _ = cv2.calcOpticalFlowPyrLK(old, new, spots.reshape(-1, 1, 2), None, winSize=(31, 31), maxLevel=3)
    far = np.linalg.norm(moved[:, 0] - spots, axis=1)
    inside = ((spots > [90, 185]) & (spots < [420, 262])).all(1) & (ok.ravel() == 1)
    half, reach = 15, max(10, int(np.median(far[inside])) + 6)
    corner = cv2.cornerMinEigenVal(cv2.GaussianBlur(old, (0, 0), 2.5), 31)
    sharp = [corner[int(y), int(x)] if i else 0 for (x, y), i in zip(spots, inside)]
    p, q = spots[int(np.argmax(sharp))], moved[int(np.argmax(sharp)), 0]
    x, y = np.rint(p).astype(int)
    patch = old[y - half:y + half + 1, x - half:x + half + 1].astype(float)
    cost = np.array([[abs(new[y + v - half:y + v + half + 1, x + u - half:x + u + half + 1].astype(float) - patch).mean() for u in range(-reach, reach + 1)] for v in range(-reach, reach + 1)])
    best = np.array(np.unravel_index(cost.argmin(), cost.shape))[::-1] - reach
    # The real method's own steps: solve for a small shift, move the window, repeat.
    way, at = [np.zeros(2)], np.zeros(2)
    cut = lambda im, c: cv2.getRectSubPix(im, (31, 31), (float(c[0]), float(c[1])))
    for blur in (6., 6., 6., 6., 2.5, 2.5, 2.5, 1.5, 1.5, 1.5):
        a, b = (cv2.GaussianBlur(im, (0, 0), blur).astype(np.float32) for im in (old, new))
        X, Y = (cut(cv2.Sobel(a, cv2.CV_32F, *d, scale=1 / 8), (x, y)).ravel() for d in ((1, 0), (0, 1)))
        d = (cut(a, (x, y)) - cut(b, np.array([x, y]) + at)).ravel()
        at = at + np.linalg.solve(np.array([[X @ X, X @ Y], [X @ Y, Y @ Y]]), [X @ d, Y @ d])
        way.append(at.copy())
    print("lucas_kanade: best", best, "steps end", at.round(1), "opencv", (q - p).round(1))
    around = 2 * (half + reach) + 1
    region = lambda im: im[y - half - reach:y + half + reach + 1, x - half - reach:x + half + reach + 1]
    heat = cv2.applyColorMap(np.uint8(255 * (cost - cost.min()) / np.ptp(cost)), cv2.COLORMAP_VIRIDIS)
    side = 210
    k = side / around

    def draw(c, t):
        c.title("Lucas–Kanade: where did this patch go?")
        credit(c, source=flight)
        c.picture(region(old), 24, 96, side, show=step(t, .2, .5))
        c.picture(region(new), 294, 96, side, show=step(t, 1.2, .5))
        c.text(129, 80, "photo", 16, GREY)
        c.text(399, 80, "camera moved", 16, GREY, step(t, 1.2, .5))
        c.box(24 + reach * k, 96 + reach * k, 31 * k, 31 * k, YELLOW, 2.5, step(t, .5, .4))
        tour = min(1., max(0., (t - 2.4) / 3))
        n = tour * (2 * reach)
        row = int(min(2 * reach, n))
        u = (reach * (1 - 2 * (n % 1)) if row % 2 else reach * (2 * (n % 1) - 1)) if tour < 1 else 0
        s = min(len(way) - 1, max(0., (t - 6.4) * 4))
        slide = way[int(s)] * (1 - s % 1) + way[min(len(way) - 1, int(s) + 1)] * (s % 1)
        spot = (u, row - reach) if t < 5.6 else slide
        c.box(294 + (reach + spot[0]) * k, 96 + (reach + spot[1]) * k, 31 * k, 31 * k, YELLOW if t < 5.6 else GREEN, 2.5, step(t, 2, .4))
        cell = side / (2 * reach + 1)
        if t > 2.4:
            seen = heat.copy()
            seen[row + 1:] = 0
            c.picture(cv2.resize(seen, (420, 420), interpolation=cv2.INTER_NEAREST), 564, 96, side)
            c.text(669, 80, "how different?", 16, GREY)
            c.text(669, 322, "dark: a good fit", 15, GREY)
            c.line([(564 + (reach + .5 + w[0]) * cell, 96 + (reach + .5 + w[1]) * cell) for w in way[:int(s) + 1]] + [(564 + (reach + .5 + slide[0]) * cell, 96 + (reach + .5 + slide[1]) * cell)], GREEN, 2.5, step(t, 6.2, .3))
            c.dot(564 + (reach + .5 + spot[0]) * cell, 96 + (reach + .5 + spot[1]) * cell, 5, WHITE if t < 5.6 else GREEN)
        c.caption(t, [(.2, "Take a small patch of ground."), (1.4, "The camera moved a little. Where is the patch now?"), (2.4, "Trying every place shows a valley of good fits, but takes long."),
                      (6, "Lucas–Kanade uses the slope and rolls straight down into it.")])
    return draw, 9.8


def pyramid(flight):
    p, move = np.array([198., 223.]), np.array([33., -23.])
    new = cv2.warpAffine(flight.photo(OVER if isinstance(flight, Above) else PAIR[0]), np.float32([[1, 0, move[0]], [0, 1, move[1]]]), (640, 360), borderMode=cv2.BORDER_REFLECT)
    q = p + move
    far = float(np.linalg.norm(q - p))
    sizes = [(80, 60), (160, 180), (320, 400)]

    def draw(c, t):
        c.title("Image pyramid: big steps on small photos")
        credit(c, source=flight)
        for i, (w, x) in enumerate(sizes):
            on = step(t, .3 + .5 * (2 - i), .6)
            small = cv2.resize(new, (w, w * 9 // 16), interpolation=cv2.INTER_AREA)
            wide = (150, 220, 360)[i]
            left, top = (30, 200, 430)[i], (150, 130, 90)[i]
            c.picture(cv2.resize(small, (720, 405), interpolation=cv2.INTER_NEAREST), left, top, wide, show=on * .8)
            c.text(left + wide / 2, top - 14, f"{w} pixels wide", 15, GREY, on)
            begin = 3 + 1.9 * i
            k = wide / 640
            a, b = np.array([left, top]) + p * k, np.array([left, top]) + q * k
            error = (0, .22, .05)[i]
            start = a if i == 0 else mix(b, a, error)
            c.dot(*a, 5, YELLOW, step(t, begin - .3, .3))
            c.grow(start, b, step(t, begin, .9), GREEN, 3)
            c.dot(*mix(start, b, step(t, begin, .9)), 5, GREEN, step(t, begin, .3))
            c.text(left + wide / 2, top + wide * 9 / 16 + 20, f"moved {far * w / 640:.0f} pixels" if i == 0 else "only a small fix left", 16, GREEN, step(t, begin + .6, .4))
        c.caption(t, [(.2, "Lucas–Kanade only works for small movements."), (2.8, f"{far:.0f} pixels is far. On a tiny copy, the same move is only {far / 8:.0f}."),
                      (4.8, "Use that answer to start on the next larger copy…"), (6.7, "…and again, until the full photo gives the exact place.")])
    return draw, 9.2


def _matches(a, b):
    from localnav.registration_verified import two_way_pairs
    (pa, wa), (pb, wb) = sift(a), sift(b)
    r, q = two_way_pairs(wa, wb)
    return np.float32([pa[i].pt for i in r]), np.float32([pb[i].pt for i in q])


def trust(gate):
    def closer(number):          # The rules want points over a good part of the photo, so the sign has to be large.
        x, y = {PAIR[0]: (100, 150), PAIR[1]: (240, 60)}.get(number, (250, 270))
        return cv2.resize(gate.photo(number, 1280)[2 * y:2 * y + 360, 2 * x - 100:2 * x + 540], (640, 360))
    if isinstance(gate, Above):
        now, *others = (cv2.resize(i, (640, 360), interpolation=cv2.INTER_AREA) for i in (*gate.pair(), gate.elsewhere()))
    else:
        now, *others = (closer(number) for number in (*PAIR, None))
    tests = []
    for other in others:
        p, q = _matches(now, other)
        H, mask = cv2.findHomography(p, q, cv2.USAC_MAGSAC, 3., maxIters=5000, confidence=.999) if len(p) > 7 else (None, None)
        good = mask.ravel() > 0 if H is not None else np.zeros(len(p), bool)
        hull = 0. if good.sum() < 3 else cv2.contourArea(cv2.convexHull(p[good])) / (640 * 360)
        tests.append((other, p, q, good, hull))
    print("trust:", [(len(t[1]), int(t[3].sum()), round(t[4], 2)) for t in tests])

    def draw(c, t):
        c.title("Deciding whether to trust a match")
        credit(c, source=gate)
        for k, (other, p, q, good, hull) in enumerate(tests):
            begin, end = (.2, 5) if k == 0 else (5.2, 99)
            on = step(t, begin, .5) * (1 - step(t, end - .4, .4))
            if on < .02:
                continue
            c.picture(now, 14, 66, 290, show=on)
            c.picture(other, 14, 240, 290, show=on)
            s = 290 / 640
            for i in np.flatnonzero(good)[:60]:
                c.line([(14 + p[i, 0] * s, 66 + p[i, 1] * s), (14 + q[i, 0] * s, 240 + q[i, 1] * s)], BLUE, 1.2, on * step(t, begin + .7, .5))
            rules = ((f"{good.sum()} points agree", good.sum() >= 16), (f"{100 * good.mean() if len(good) else 0:.0f}% of all matches", len(good) > 0 and good.mean() >= .35), (f"spread over {100 * hull:.0f}% of the photo", hull >= .04))
            for i, (words, fine) in enumerate(rules):
                show = on * step(t, begin + 1.2 + .5 * i, .4)
                x, y = 370, 110 + 48 * i
                colour = GREEN if fine else RED
                c.line([(x, y), (x + 7, y + 8), (x + 20, y - 9)] if fine else [(x, y - 8), (x + 16, y + 8)], colour, 3.5, show)
                if not fine:
                    c.line([(x, y + 8), (x + 16, y - 8)], colour, 3.5, show)
                c.text(x + 36, y, words, 19, WHITE, show, anchor="lm")
            fine = all(r[1] for r in rules)
            show = on * step(t, begin + 3, .4)
            c.box(370, 282, 360, 56, GREEN if fine else RED, 2.5, show)
            c.text(550, 310, "position accepted" if fine else "no position", 24, GREEN if fine else RED, show)
        c.caption(t, [(.2, "Two photos of the same place. Every rule must pass."), (5.2, "Now a photo of another place."), (8.2, "“I don't know” is safer than a wrong position.")])
    return draw, 10.4


def _place(basis, m, a, b, i):
    return basis @ np.array([[a[i].real, -a[i].imag, b[i].real], [a[i].imag, a[i].real, b[i].imag], [0, 0, 1.]]) @ m.keyframes[i].matrix


def _second_pass(flight):
    """SLAM over the other pass, which returns to the same ground."""
    from localnav.slam_tracker import SlamTracker
    f = 320 / math.tan(math.radians(33))
    t = SlamTracker(np.array([[f, 0, 319.5], [0, f, 179.5], [0, 0, 1.]]), height_m=1.5, steady=True, every_s=.19)
    if isinstance(flight, Above):
        numbers = flight.between(*SLAM, every=2)
        for n in numbers:
            t.update(flight.seconds(n), flight.photo(n))
        return t.map, numbers
    times = {n: flight.seconds(n) for n in flight.between(min(flight.rows), max(flight.rows))}
    start = min(times.values())
    numbers = [n for n, s in times.items() if 232 < s - start < 285][::2]
    for n in numbers:
        t.update(flight.seconds(n), flight.photo(n))
    return t.map, numbers


def mapping(folder):
    from localnav.slam_map import between, compose
    from localnav.slam_tracker import SlamTracker
    f = 320 / math.tan(math.radians(33))
    tracker = SlamTracker(np.array([[f, 0, 319.5], [0, f, 179.5], [0, 0, 1.]]), height_m=1.5, steady=True, every_s=.19)
    if folder:
        route = Flight(Path(folder) / "session")
        numbers = sorted(route.rows)
        numbers = numbers[len(numbers) // 4:len(numbers) * 3 // 4:2]
    else:
        route = Town(lanes=True, wobble_deg=1.5)
        numbers = route.between(*SLAM, every=2)
    for n in numbers:
        tracker.update(route.seconds(n), route.photo(n))
    m = tracker.map
    here = [int(i) for i in np.flatnonzero(m.piece == np.bincount(m.piece).argmax())]
    a, b = m.a.copy(), m.b.copy()
    a0, b0 = a.copy(), b.copy()              # Each photo only hung onto one earlier photo, as if nothing were corrected.
    done = {here[0]}
    for n in here[1:]:
        l = min((l for l in m.links if l.b == n and l.a in done), key=lambda l: n - l.a, default=None)
        if l is None:
            step_ = between((a[n - 1], b[n - 1]), (a[n], b[n]))
            a0[n], b0[n] = compose((a0[n - 1], b0[n - 1]), step_)
        elif l.step is None:
            p, q = l.first - l.first.mean(), l.second - l.second.mean()
            turn = (np.conj(q) * p).sum() / (abs(q) ** 2).sum()
            a0[n], b0[n] = compose((a0[l.a], b0[l.a]), (turn, l.first.mean() - turn * l.second.mean()))
        else:
            a0[n], b0[n] = compose((a0[l.a], b0[l.a]), l.step)
        done.add(n)
    w, h = m.size
    box = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    from localnav.slam_map import on_ground
    z = np.concatenate([x[i] * on_ground(m.keyframes[i].matrix, box) + y[i] for x, y in ((a, b), (a0, b0)) for i in here])
    zoom = min(750 / np.ptp(z.imag), 330 / np.ptp(z.real))
    basis = np.array([[0, zoom, 400 - (z.imag.max() + z.imag.min()) / 2 * zoom], [-zoom, 0, 228 + (z.real.max() + z.real.min()) / 2 * zoom], [0, 0, 1.]])
    photos = {i: cv2.imdecode(np.frombuffer(m.keyframes[i].jpeg, np.uint8), 1) for i in here}
    spot = lambda v: tuple((basis @ [v.real, v.imag, 1])[:2])
    loops = [(l.a, l.b) for l in m.links if l.step is None and l.b - l.a > 3 and l.a in photos and l.b in photos]
    print("mapping:", len(here), "photos", len(loops), "loops, moved up to", float(abs(b0[here] - b[here]).max()))

    def draw(c, t):
        go = step(t, 6, 2)
        x, y = a0 * (1 - go) + a * go, b0 * (1 - go) + b * go
        shown = [i for k, i in enumerate(here) if t > .5 + 3 * k / len(here)]
        for i in shown:
            c.warp(photos[i], _place(basis, m, x, y, i))
        on = step(t, 4.2, .6)
        for i, j in loops:
            c.line([spot(y[i]), spot(y[j])], mix(RED, GREEN, go), 2, on * (1 - .6 * step(t, 8.6, .6)))
        for i in shown:
            c.dot(*spot(y[i]), 2.6, YELLOW, on)
        c.box(0, 0, 800, 48, None, fill=(0, 0, 0))
        c.title("From photos to a map")
        c.box(0, 404, 800, 46, None, fill=(0, 0, 0))
        c.caption(t, [(.2, "Lay each photo onto the one before. Small errors add up."), (4.2, "Red: photos that show the same ground, but don't lie on it yet."),
                      (6, "Move all of them at once until every pair agrees."), (8.4, "The same photos, now one map. (Photos from a simulated flight.)")])
        if not folder:
            credit(c, 62, route)
    return draw, 10


def unlost(flight):
    m, numbers = _second_pass(flight)
    here = np.flatnonzero(m.piece == np.bincount(m.piece).argmax())
    # A photo the map didn't keep, taken well before the end.
    kept = {round(k.seconds, 3) for k in m.keyframes}
    number = [n for n in numbers if round(flight.seconds(n), 3) not in kept][len(numbers) // 3]
    photo = flight.photo(number)
    small = cv2.resize(photo, m.size)
    points, words = m._describe(small)
    from localnav.registration_verified import similarity
    s = similarity(words[:300], m.short)
    best = s.argmax(1)
    votes = np.bincount(m.short_of[best[s[np.arange(len(best)), best] > .85]], minlength=len(m.keyframes))
    order = [int(i) for i in np.argsort(-votes) if i in here][:5]
    checks = []
    for i in order:
        k = m.keyframes[i]
        found = m._compare(k, points[:, 0] * k.pixel + 1j * points[:, 1] * k.pixel, words, k.pixel)
        checks.append(found.inliers if found else 0)
    print("unlost: votes", votes[order], "agree", checks)
    thumbs = [cv2.imdecode(np.frombuffer(m.keyframes[int(i)].jpeg, np.uint8), 1) for i in here]
    across = 11
    w = 740 / across - 5
    pos = {int(i): (30 + (k % across) * (w + 5), 190 + (k // across) * (w * .5625 + 5)) for k, i in enumerate(here)}
    win = order[int(np.argmax(checks))]

    def draw(c, t):
        c.title("Lost? Compare with every photo kept")
        if isinstance(flight, Above):
            credit(c, source=flight)
        c.picture(photo, 30, 60, 200, show=step(t, .2, .5))
        c.box(30, 60, 200, 112.5, RED if t < 7.4 else GREEN, 3, step(t, .4, .4))
        c.text(250, 84, "where am I?" if t < 7.4 else "found", 24, RED if t < 7.4 else GREEN, 1, anchor="lm")
        look = (t - 1.6) / 2.2 * len(here)
        for k, i in enumerate(here):
            x, y = pos[int(i)]
            on = step(t, 1 + .01 * k, .4)
            fade = step(t, 4.2, .6) * (int(i) not in order) + step(t, 7, .5) * (int(i) != win and int(i) in order)
            c.picture(thumbs[k], x, y, w, show=on * (1 - .72 * min(1, fade)))
            if abs(look - k) < 1:
                c.box(x, y, w, w * .5625, YELLOW, 2.5)
        for r, i in enumerate(order):
            x, y = pos[i]
            c.box(x, y, w, w * .5625, YELLOW if i != win or t < 7 else GREEN, 3, step(t, 4.2, .5) * (1 if i == win else 1 - step(t, 7, .5)))
            if i == win:
                c.line([(230, 116), (x + w / 2, y)], GREEN, 2.5, step(t, 7.2, .5))
        c.text(250, 118, f"best 5 checked with RANSAC: {', '.join(map(str, checks))} points agree", 16, WHITE, step(t, 5.6, .5), anchor="lm")
        c.caption(t, [(.2, "The lens was covered, or the drone moved too fast."), (1.6, "Look through all kept photos at once, by their strongest points."),
                      (4.2, "Five look promising."), (5.6, "RANSAC checks each one properly."), (7.4, "The best match wins. The drone knows where it is again.")])
    return draw, 9.6


def leaves():
    from moving_view import scenes
    a, b, still, tracks = scenes()

    def draw(c, t):
        c.title("Ignoring blown leaves")
        c.text(786, 60, "drawn by a computer", 14, GREY, anchor="rm")
        c.picture(a if t < 1.4 else b, 80, 72, 560, show=.9 - .4 * step(t, 4.6, .6))
        k = 560 / 640
        if t > 4.6:
            c.warp(np.dstack([still * 0, still * 0, 255 - still]), np.array([[k, 0, 80], [0, k, 72], [0, 0, 1.]]), .3 * step(t, 4.6, .6))
        for p, q, floor in tracks:
            p, q = np.array([80, 72]) + p * k, np.array([80, 72]) + q * k
            on = step(t, 2, .8) * (1 if floor else 1 - step(t, 6.6, .6))
            c.arrow(p, p + (q - p) * 1.6, mix(YELLOW, GREEN if floor else RED, step(t, 3.2, .5)), 2, on, 6)
        c.caption(t, [(.2, "Two photos, a tenth of a second apart. The propellers blow leaves about."), (2, "Follow points from one to the other."), (3.4, "Green moves with the ground. Red are leaves, going their own way."),
                      (4.8, "Lay the photos on each other and mark what still differs."), (6.8, "Measure again without it. Only the ground is left.")])
    return draw, 9.4


def flight_sim(folder):
    import csv
    folder = Path(folder)
    rows = [r for r in csv.DictReader(open(folder / "flight.csv"))]
    truth = [json.loads(l) for l in open(folder / "truth.jsonl")]
    T = np.array([[r["t"], r["n"], r["e"], r["up"]] for r in truth])
    result = json.loads((folder / "result.json").read_text())
    begin = T[np.argmax(T[:, 3] > .25), 0] - 1.5
    on, off = result["vision_started_s"], result["hold_end_s"]
    end = T[np.nonzero(T[:, 3] > .22)[0][-1], 0] + 1
    keys = [(0, begin), (3, on - 1), (4.6, on + 3), (9, off - 2), (10.4, off + 1.5), (13, end)]
    drift = result["true_drift"]["max_m"]
    print("flight: on vision", on, off, "drift", drift)
    side = lambda s, h: (70 + (s - begin) / (end - begin) * 660, 372 - 60 * h)
    look = lambda n, e: (190 + 70 * n, 180 + 70 * e)

    def draw(c, t):
        c.title("One whole flight")
        note(c, "a simulated flight, real program")
        s = float(np.interp(t - .4, *zip(*keys)))
        i = int(np.searchsorted(T[:, 0], s).clip(0, len(T) - 1))
        vision = on <= s < off
        colour = GREEN if vision else ORANGE
        past = T[:i + 1:60]
        for k in range(len(past) - 1):
            seen = on <= past[k, 0] < off
            c.line([side(past[k, 0], past[k, 3] - .19), side(past[k + 1, 0], past[k + 1, 3] - .19)], GREEN if seen else ORANGE, 3)
            c.line([look(*past[k, 1:3]), look(*past[k + 1, 1:3])], GREEN if seen else ORANGE, 2.5)
        c.line([(70, 372), (730, 372)], GREY, 1.5)
        c.text(70, 270, "height over time", 14, GREY, anchor="lm")
        c.dot(*side(s, T[i, 3] - .19), 6, colour)
        c.text(120, 80, "from above", 14, GREY)
        for g in range(-1, 5):
            c.line([look(g * .5, -.8), look(g * .5, .8)], (34, 42, 50), 1)
        for g in (-.5, 0, .5):
            c.line([look(-.5, g), look(2.4, g)], (34, 42, 50), 1)
        from_above(c, *look(T[i, 1], T[i, 2]), size=16)
        c.box(440, 96, 300, 56, colour, 2.5, fill=mix((0, 0, 0), colour, .2))
        c.text(590, 124, "position from: camera" if vision else "position from: GPS", 20, WHITE)
        c.text(590, 180, f"{max(0., min(s, off) - on):.0f} s on the camera", 20, GREEN, step(t, 3.6, .5))
        c.text(590, 210, f"drifted at most {100 * drift:.0f} cm", 18, WHITE, step(t, 9.4, .5))
        c.caption(t, [(.2, "Take off and fly to the spot with GPS."), (2.4, "First compare: do camera and GPS agree?"), (3.8, "Yes. From here, the drone holds on the camera alone."),
                      (6.6, "GPS is still recorded, but not used."), (9.8, "Back to GPS, and land.")])
    return draw, 13.6


IDEAS = dict(camera=camera, tilt=tilt, lens=lens, height=height, clocks=clocks, keyframes=keyframes, training=training, teacher=teacher, search=search,
             correction=correction, hold=hold, takeover=takeover, whole=whole, altitude=altitude, leaves=leaves)
REAL = dict(homography=homography, contrast=contrast, lucas_kanade=lucas_kanade, pyramid=pyramid, trust=trust, unlost=unlost)
FLOWN = dict(flight=flight_sim)
ROUTE = dict(mapping=mapping)
SCENES = [*IDEAS, *REAL, *FLOWN, *ROUTE]


def make(name, session, flown, route, output, stills, park=False):
    cv2.setNumThreads(1)
    draw, seconds = IDEAS[name]() if name in IDEAS else REAL[name](Park() if park else Flight(session) if session else Gate() if name == "contrast" else Town()) if name in REAL else FLOWN[name](flown) if name in FLOWN else ROUTE[name](route)
    if not stills:
        return save(draw, seconds, output / f"{name}.gif", 64 if name == "homography" else 128)
    shots = []
    for i in range(6):
        canvas = Canvas()
        draw(canvas, seconds * (i + .9) / 6)
        shots.append(canvas.done())
    cv2.imwrite(str(output / f"{name}.png"), np.vstack([np.hstack(shots[k:k + 2]) for k in (0, 2, 4)])[:, :, ::-1])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", type=Path)
    p.add_argument("--flight", type=Path, help="a simulated 60 s hold")
    p.add_argument("--route", type=Path, help="a simulated route that returns to the same ground")
    p.add_argument("--output", type=Path, default=Path("docs/images/steps"))
    p.add_argument("--only", nargs="+", choices=SCENES)
    p.add_argument("--stills", action="store_true", help="save six moments of each scene as one PNG, for checking")
    p.add_argument("--park", action="store_true", help="use the Kowloon Park images (keep the results private, see Park)")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    names = a.only or [n for n in SCENES if n not in FLOWN or a.flight]
    a.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as pool:
        jobs = {n: pool.submit(partial(make, n, a.session, a.flight, a.route, a.output, a.stills, a.park)) for n in names}
        for n, job in jobs.items():
            try:
                job.result()
            except Exception as error:
                print("FAILED", n, repr(error)[:400], flush=True)


if __name__ == "__main__":
    main()
