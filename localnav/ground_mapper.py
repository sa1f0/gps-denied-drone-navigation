"""Make a flat map from photos of the ground, taken by the drone itself.

Every pair of photos that shows the same ground is found and checked with RootSIFT and MAGSAC. Then
all camera poses are solved together (planar bundle adjustment), so returning to an earlier place
removes the drift collected on the way. It runs after a flight, not during one.

Height, tilt and heading from the FC are used as starting values that may be corrected a little.
Without them the map still has the right shape, but needs known points for its size and direction.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
import math

import cv2
import numpy as np

from .field_registration import root_features
from .geometry import body_to_ned
from .registration_verified import two_way_pairs


@dataclass(frozen=True)
class MapperConfig:
    points: int = 3000
    quick_points: int = 500           # For comparing every photo with every other one.
    quick_matches: int = 7
    min_inliers: int = 20
    min_ratio: float = .4
    min_coverage: float = .05
    kept_points: int = 40             # Per pair of photos, spread over the overlap.
    tilt_sigma: float = math.radians(1.5)
    yaw_sigma: float = math.radians(4)
    height_sigma: float = .05
    flow_sigma: float = .05           # Share of the distance between neighbours.
    solve_lens: bool = False
    max_error_px: float = 4.
    workers: int = 4


@dataclass
class View:
    name: str
    image: np.ndarray                 # BGR, free of lens distortion unless the lens is solved too.
    rotation: np.ndarray              # Camera to north, east, down.
    height: float
    position: np.ndarray | None = None   # North, east from optical flow, if there is any.
    points: np.ndarray | None = field(default=None, repr=False)
    words: np.ndarray | None = field(default=None, repr=False)
    strength: np.ndarray | None = field(default=None, repr=False)


@dataclass
class Link:
    a: int
    b: int
    first: np.ndarray
    second: np.ndarray
    inliers: int
    ratio: float


def describe(view, config):
    sift = cv2.SIFT_create(nfeatures=config.points, contrastThreshold=.015)
    points, words = root_features(view.image, sift)
    view.points = np.float64([p.pt for p in points]).reshape(-1, 2)
    view.strength = np.array([p.size for p in points])
    view.words = words


def quick_candidates(views, config, neighbours=3):
    """Pairs worth a full check: neighbours in time, and any two whose largest features agree."""
    reach = 2 * max(v.height for v in views) + 1.5
    few = []
    for v in views:
        # Large features are stable and few, which keeps comparing all pairs cheap.
        order = np.argsort(-v.strength)[:config.quick_points]
        few.append(v.words[order] if v.words is not None else np.empty((0, 128), np.float32))
    pairs = []
    for a in range(len(views)):
        for b in range(a + 1, len(views)):
            one, two = views[a], views[b]
            if one.position is not None and two.position is not None and np.linalg.norm(one.position - two.position) > reach:
                continue   # Too far apart to share ground, even if flow has drifted.
            if b - a <= neighbours or len(two_way_pairs(few[a], few[b])[0]) >= config.quick_matches:
                pairs.append((a, b))
    return pairs


def spread(points, count, size):
    """Keep points from all parts of the overlap, so one busy corner can't dominate."""
    if len(points) <= count:
        return np.arange(len(points))
    cells = (points // (max(size) / 8)).astype(int)
    seen, order = {}, []
    for i, cell in enumerate(map(tuple, cells)):
        seen[cell] = seen.get(cell, 0) + 1
        order.append((seen[cell], i))
    return np.array([i for _, i in sorted(order)[:count]])


def link(views, a, b, config):
    one, two = views[a], views[b]
    if one.words is None or two.words is None:
        return None
    rows, cols = two_way_pairs(one.words, two.words)
    if len(rows) < config.min_inliers:
        return None
    first, second = one.points[rows], two.points[cols]
    matrix, mask = cv2.findHomography(first, second, cv2.USAC_MAGSAC, 3., maxIters=5000, confidence=.999)
    if matrix is None or mask is None:
        return None
    agree = mask.ravel().astype(bool)
    size = one.image.shape[1::-1]
    if agree.sum() < config.min_inliers or agree.mean() < config.min_ratio:
        return None
    first, second = first[agree], second[agree]
    if cv2.contourArea(cv2.convexHull(np.float32(first))) < config.min_coverage * size[0] * size[1]:
        return None
    keep = spread(first, config.kept_points, size)
    return Link(a, b, first[keep], second[keep], int(agree.sum()), float(agree.mean()))


def turns(v):
    """Rotation matrices for rows of tilt about north, tilt about east, then heading."""
    x, y, angle = v[:, 0], v[:, 1], np.hypot(v[:, 0], v[:, 1]) + 1e-12
    o, sine, rest = np.zeros(len(v)), np.sin(angle) / angle, (1 - np.cos(angle)) / angle ** 2
    k = np.stack([np.stack([o, o, y], 1), np.stack([o, o, -x], 1), np.stack([-y, x, o], 1)], 1)
    tilt = np.eye(3) + sine[:, None, None] * k + rest[:, None, None] * (k @ k)
    c, s, one = np.cos(v[:, 2]), np.sin(v[:, 2]), np.ones(len(v))
    return np.stack([np.stack([c, -s, o], 1), np.stack([s, c, o], 1), np.stack([o, o, one], 1)], 1) @ tilt


class Solution:
    """Poses as six numbers a view: north, east, log height change, two tilts and heading change."""

    def __init__(self, views, camera, poses, lens=(0., 0.), used=None):
        self.views, self.camera, self.poses, self.lens = views, np.asarray(camera, float), poses, np.asarray(lens, float)
        self.used = np.ones(len(views), bool) if used is None else used
        self.base = np.array([v.rotation for v in views], float)
        self.start_height = np.array([v.height for v in views], float)

    def changed(self, poses, lens=None):
        other = object.__new__(Solution)
        other.__dict__ = self.__dict__ | dict(poses=poses, lens=self.lens if lens is None else np.asarray(lens, float))
        return other

    @property
    def matrix(self):
        k = self.camera.copy()
        k[[0, 1], [0, 1]] *= math.exp(self.lens[0])
        return k

    @property
    def heights(self):
        return self.start_height * np.exp(self.poses[:, 2])

    def rays(self, pixels):
        k = self.matrix
        x, y = (pixels[:, 0] - k[0, 2]) / k[0, 0], (pixels[:, 1] - k[1, 2]) / k[1, 1]
        stretch = 1 + self.lens[1] * (x * x + y * y)
        return np.column_stack([x * stretch, y * stretch, np.ones(len(x))])

    def ground(self, index, pixels):
        """North, east in metres of ground points seen at `pixels` of view `index` (one or one per pixel)."""
        pixels = np.asarray(pixels, float).reshape(-1, 2)
        index = np.broadcast_to(index, len(pixels))
        ray = np.einsum("nij,nj->ni", (turns(self.poses[:, 3:]) @ self.base)[index], self.rays(pixels))
        return self.poses[index, :2] + self.heights[index, None] * ray[:, :2] / np.maximum(ray[:, 2:], .1)

    def height(self, i):
        return float(self.heights[i])


def spanning_start(views, links, camera):
    """First guess of the poses: follow the strongest links outwards from the best connected view."""
    n = len(views)
    poses, used = np.zeros((n, 6)), np.zeros(n, bool)
    around = [[] for _ in range(n)]
    for l in links:
        around[l.a].append((l.inliers, l.b, l))
        around[l.b].append((l.inliers, l.a, l))
    flat = Solution(views, camera, poses.copy())
    groups = []
    left = set(range(n))
    while left:
        root = max(left, key=lambda i: len(around[i]))
        group, edge = [root], [(-c, root, j, k) for k, (c, j, _) in enumerate(around[root])]
        left.discard(root)
        while edge:
            best = min(range(len(edge)), key=lambda e: edge[e][0])
            _, i, j, k = edge.pop(best)
            if j not in left:
                continue
            l = around[i][k][2]
            mine, other = (l.first, l.second) if l.a == i else (l.second, l.first)
            work = Solution(views, camera, poses)
            target, source = work.ground(i, mine), flat.ground(j, other)
            fit, _ = cv2.estimateAffinePartial2D(np.float32(source), np.float32(target),
                                                 ransacReprojThreshold=8 * views[i].height / camera[0, 0])
            if fit is None:
                continue
            poses[j, 2] = np.clip(math.log(max(1e-3, math.hypot(fit[0, 0], fit[1, 0]))), -1., 1.)
            poses[j, 5] = math.atan2(fit[1, 0], fit[0, 0])
            poses[j, :2] = fit[:, 2]
            left.discard(j)
            group.append(j)
            edge += [(-c, j, m, q) for q, (c, m, _) in enumerate(around[j]) if m in left]
        groups.append(group)
    largest = max(groups, key=len)
    used[largest] = True
    return poses, used


def solve(views, links, camera, config, poses, used, lens=(0., 0.), softness=(50., 10., 2.), rounds=40):
    """Levenberg-Marquardt. Each softness is the error in pixels above which a point counts less."""
    links = [l for l in links if used[l.a] and used[l.b]]
    a = np.concatenate([np.full(len(l.first), l.a) for l in links])
    b = np.concatenate([np.full(len(l.first), l.b) for l in links])
    first, second = np.concatenate([l.first for l in links]), np.concatenate([l.second for l in links])
    index = np.flatnonzero(used)
    steps = np.array([(i, j) for i, j in zip(index, index[1:])
                      if views[i].position is not None and views[j].position is not None], int).reshape(-1, 2)
    moved = np.array([views[j].position - views[i].position for i, j in steps]).reshape(-1, 2)
    step_weight = 1 / (.02 + config.flow_sigma * np.linalg.norm(moved, axis=1)) ** 2
    n, extra = len(views), 2 if config.solve_lens else 0
    size = 6 * n + extra
    prior = np.r_[1 / config.height_sigma, np.full(2, 1 / config.tilt_sigma), 1 / config.yaw_sigma] ** 2
    solution = Solution(views, camera, np.array(poses, float), lens, used)
    focal = solution.camera[0, 0]

    def gaps(s, one, two):
        """Disagreement on the ground, in pixels of the two photos."""
        return (s.ground(a, first) if one is None else one) - (s.ground(b, second) if two is None else two)

    def scale(ha, hb):
        return (focal / np.sqrt(ha * hb))[:, None]

    def cost(s, soft):
        h = s.heights
        r = np.linalg.norm(gaps(s, None, None) * scale(h[a], h[b]), axis=1)
        p = s.poses[index]
        total = (2 * soft ** 2 * (np.sqrt(1 + (r / soft) ** 2) - 1)).sum() + (p[:, 2:] ** 2 * prior).sum()
        if len(steps):
            total += (((s.poses[steps[:, 1], :2] - s.poses[steps[:, 0], :2] - moved) ** 2).sum(1) * step_weight).sum()
        return total + (np.sum((s.lens / [.2, .1]) ** 2) if extra else 0.)

    def system(s, soft):
        ga, gb, h = s.ground(a, first), s.ground(b, second), s.heights
        r = (ga - gb) * scale(h[a], h[b])
        weight = 1 / np.sqrt(1 + (np.linalg.norm(r, axis=1) / soft) ** 2)
        slope, tiny = np.zeros((len(a), 2, 12 + extra)), 1e-5
        for k in range(6):
            poses = s.poses.copy()
            poses[:, k] += tiny
            other = s.changed(poses)
            ho = other.heights
            slope[:, :, k] = ((other.ground(a, first) - gb) * scale(ho[a], h[b]) - r) / tiny
            slope[:, :, 6 + k] = ((ga - other.ground(b, second)) * scale(h[a], ho[b]) - r) / tiny
        for k in range(extra):
            other = s.changed(s.poses, s.lens + tiny * np.eye(2)[k])
            slope[:, :, 12 + k] = (gaps(other, None, None) * scale(h[a], h[b]) - r) / tiny
        matrix, vector = np.zeros((size, size)), np.zeros(size)
        begin = 0
        for l in links:   # One small block for each pair of photos.
            part = np.s_[begin:begin + len(l.first)]
            begin += len(l.first)
            where = np.r_[6 * l.a:6 * l.a + 6, 6 * l.b:6 * l.b + 6, 6 * n:size]
            j = (slope[part] * np.sqrt(weight[part])[:, None, None]).reshape(-1, 12 + extra)
            matrix[np.ix_(where, where)] += j.T @ j
            vector[where] += j.T @ (r[part] * np.sqrt(weight[part])[:, None]).ravel()
        for i in index:
            where = np.arange(6 * i + 2, 6 * i + 6)
            matrix[where, where] += prior
            vector[where] += prior * s.poses[i, 2:]
        for (i, j), d, w in zip(steps, moved, step_weight):
            miss = s.poses[j, :2] - s.poses[i, :2] - d
            for k in range(2):
                p, q = 6 * i + k, 6 * j + k
                matrix[[p, q], [p, q]] += w
                matrix[[p, q], [q, p]] -= w
                vector[p] -= w * miss[k]
                vector[q] += w * miss[k]
        for k in range(extra):
            stiff = 1 / (.2, .1)[k] ** 2
            matrix[6 * n + k, 6 * n + k] += stiff
            vector[6 * n + k] += stiff * s.lens[k]
        return matrix, vector

    free = np.concatenate([np.arange(6 * i, 6 * i + 6) for i in index] + [np.arange(6 * n, size)])
    free = free[2:]   # The first view stays where it is.
    for soft in softness:
        damping, now = 1e-3, cost(solution, soft)
        for _ in range(rounds):
            matrix, vector = system(solution, soft)
            matrix, vector = matrix[np.ix_(free, free)], vector[free]
            better = False
            while damping < 1e6:
                change = np.zeros(size)
                change[free] = -np.linalg.solve(matrix + damping * np.diag(np.diag(matrix) + 1e-9), vector)
                trial = solution.changed(solution.poses + change[:6 * n].reshape(n, 6),
                                         solution.lens + change[6 * n:] if extra else None)
                value = cost(trial, soft)
                if value < now:
                    better = now - value > 1e-5 * now
                    solution, now, damping = trial, value, damping * .3
                    break
                damping *= 5
            if not better:
                break
    return solution


def solve_all(views, links, camera, config, poses, used):
    """Positions first. Freeing the lens while they are still wrong can send it far off."""
    solution = solve(views, links, camera, replace(config, solve_lens=False), poses, used)
    if config.solve_lens:
        solution = solve(views, links, camera, config, solution.poses, used, softness=(20., 5., 2.))
    return solution


def link_errors(solution, links):
    """Typical disagreement of each link in pixels."""
    errors = []
    for l in links:
        gap = solution.ground(l.a, l.first) - solution.ground(l.b, l.second)
        height = math.sqrt(solution.height(l.a) * solution.height(l.b))
        errors.append(float(np.median(np.linalg.norm(gap, axis=1)) * solution.matrix[0, 0] / height))
    return np.array(errors)


def largest_group(count, links):
    """How many photos are joined to each other by matches, directly or through others."""
    parent = list(range(count))

    def top(i):
        while parent[i] != i:
            parent[i] = i = parent[parent[i]]
        return i
    for l in links:
        parent[top(l.a)] = top(l.b)
    return int(np.bincount([top(i) for i in range(count)]).max())


def build(views, camera, config=None, known_pose=True, say=lambda *_: None):
    """Solve all views. Returns the solution, the links it kept and a short report."""
    config = config or MapperConfig()
    with ThreadPoolExecutor(config.workers) as pool:
        list(pool.map(lambda view: view.words is None and describe(view, config), views))
        pairs = quick_candidates(views, config)
        say(f"{len(views)} photos, {len(pairs)} pairs to check")
        links = [l for l in pool.map(lambda pair: link(views, *pair, config), pairs) if l]
    if not links:
        raise ValueError("No two photos show the same ground clearly enough.")
    if known_pose and all(v.position is not None for v in views):
        used = np.ones(len(views), bool)
        poses = np.zeros((len(views), 6))
        poses[:, :2] = [v.position for v in views]
    else:
        poses, used = spanning_start(views, links, camera)
    solution = solve_all(views, links, camera, config, poses, used)
    kept, dropped = links, 0
    for _ in range(4):   # A wrong link disagrees with all the others once they are solved together.
        kept = [l for l in kept if used[l.a] and used[l.b]]
        errors = link_errors(solution, kept)
        good = errors < config.max_error_px
        if good.all():
            break
        dropped += int((~good).sum())
        if dropped > .3 * len(links):
            raise ValueError(f"The photos don't fit together: {dropped} of {len(links)} matches disagree with the rest.")
        kept = [l for l, ok in zip(kept, good) if ok]
        solution = solve(views, kept, camera, config, solution.poses, used, solution.lens, softness=(2.,))
    errors = link_errors(solution, kept)
    report = dict(photos=len(views), placed=int(used.sum()), joined_by_matches=largest_group(len(views), kept), pairs_checked=len(pairs), links=len(kept),
                  far_links=sum(l.b - l.a > 10 for l in kept), links_dropped=dropped,
                  typical_error_px=float(np.median(errors)), largest_error_px=float(errors.max()),
                  focal_change=float(math.exp(solution.lens[0])), lens_bend=float(solution.lens[1]))
    if report["joined_by_matches"] < .9 * len(views):
        report["warning"] = "Many photos were not matched to the rest. Their places rest on flow alone, or are missing."
    say(report)
    return solution, kept, report


def straighten(solution):
    """The same solution with the solved lens bend taken out of its photos."""
    bend = solution.lens[1]
    if abs(bend) < 1e-9:
        return solution
    h, w = solution.views[0].image.shape[:2]
    k = solution.matrix
    y, x = np.mgrid[0:h, 0:w]
    goal = np.stack([(x - k[0, 2]) / k[0, 0], (y - k[1, 2]) / k[1, 1]])
    seen = goal.copy()
    for _ in range(30):   # Which bent ray ends up at each straight one.
        seen = goal / (1 + bend * (seen ** 2).sum(0))
    table = np.float32(seen[0] * k[0, 0] + k[0, 2]), np.float32(seen[1] * k[1, 1] + k[1, 2])
    views = [replace(v, image=cv2.remap(v.image, *table, cv2.INTER_LINEAR)) for v in solution.views]
    return Solution(views, k, solution.poses, (0., 0.), solution.used)


def mosaic(solution, metres_per_pixel=.004, margin_m=.1, max_pixels=60e6, to_map=None):
    """North-up picture, its centre in metres, and which pixels were seen.

    Each pixel comes from the photo that looks at it most directly. `to_map` is an optional 2 x 3
    matrix that turns solved positions into surveyed ones.
    """
    solution = straighten(solution)
    views, index = solution.views, np.flatnonzero(solution.used)
    move = (lambda p: p @ to_map[:, :2].T + to_map[:, 2]) if to_map is not None else (lambda p: p)
    h, w = views[index[0]].image.shape[:2]
    corners = np.float64([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    quads = {i: move(solution.ground(i, corners)) for i in index}
    low, high = np.min([q.min(0) for q in quads.values()], 0) - margin_m, np.max([q.max(0) for q in quads.values()], 0) + margin_m
    metres_per_pixel = max(metres_per_pixel, math.sqrt(np.prod(high - low) / max_pixels))
    rows, cols = np.ceil((high - low) / metres_per_pixel).astype(int)
    picture, best = np.zeros((rows, cols, 3), np.uint8), np.zeros((rows, cols), np.float32)
    levels = {i: float(np.mean(views[i].image)) for i in index}
    middle = float(np.median(list(levels.values())))
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    weight = np.clip(1.01 - np.hypot((x - w / 2) / (w / 2), (y - h / 2) / (h / 2)) / math.sqrt(2), .01, 1).astype(np.float32)
    sheet = lambda p: np.column_stack([(p[:, 1] - low[1]) / metres_per_pixel - .5, (high[0] - p[:, 0]) / metres_per_pixel - .5])
    for i in index:
        view = views[i]
        target = sheet(quads[i])
        corner = np.maximum(np.floor(target.min(0)).astype(int), 0)
        size = np.minimum(np.ceil(target.max(0)).astype(int) + 1, [cols, rows]) - corner
        if min(size) <= 0:
            continue
        matrix = cv2.getPerspectiveTransform(np.float32(corners), np.float32(target - corner))
        image = cv2.convertScaleAbs(view.image, alpha=middle / max(1., levels[i]))
        patch = cv2.warpPerspective(image, matrix, tuple(int(s) for s in size), flags=cv2.INTER_AREA)
        value = cv2.warpPerspective(weight, matrix, tuple(int(s) for s in size))
        window = np.s_[corner[1]:corner[1] + size[1], corner[0]:corner[0] + size[0]]
        better = value > best[window]
        picture[window][better] = patch[better]
        best[window][better] = value[better]
    centre = np.array([high[0] - rows * metres_per_pixel / 2, low[1] + cols * metres_per_pixel / 2])
    return picture, centre, metres_per_pixel, best > 0


def nadir(roll=0., pitch=0., yaw=0.):
    """Camera rotation for a downward camera, for photos without FC data."""
    from .field_replay import NADIR_TO_BODY
    return body_to_ned(roll, pitch, yaw) @ NADIR_TO_BODY
