"""Teach a trained network our own ground, from maps and photos of our own flights.

First make a map with `tools/mapping/build_ground_map.py ... --save-photos`. Then:

    python tools/retrieval/train_on_ground.py weights/onnx_v2_small/checkpoint.pt --flight output/map_a --flight output/map_b \
        --test-area -4 0 -4 4 --output output/ground_test
    python tools/retrieval/train_on_ground.py weights/onnx_v2_small/checkpoint.pt --flight output/map_a --flight output/map_b \
        --output output/ground_final

The first command keeps one part of each map (north from, to, east from, to, in metres) out of training
and tests on photos taken there. Add --swap to train on that part and test on the rest. The second trains
on everything, so it can't say how good the result is. Always do the test first.

Each step mixes three kinds of pairs, so the network learns our ground without forgetting buildings:
our photos with our map, pieces cut from satellite photos, and University-1652 drone and satellite photos.

A test is only fair if the map was made from ANOTHER flight than the test photos. If photos.npz belongs to
the same flight as the map, the numbers come out too good.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.retrieval.train_matcher import SIZE, Matcher, erase, groups, normal, recolour, warp

STEP = .01                 # Metres per map pixel here.
WIDE, HIGH = 640, 360      # Size of the stored photos.


def rgb(pictures, device):
    return torch.from_numpy(np.ascontiguousarray(pictures[..., ::-1])).to(device).permute(0, 3, 1, 2).float() / 255


class Flight:
    """One map at 1 cm per pixel and the photos that lie on it."""

    def __init__(self, folder, area, swap):
        spec = json.loads((folder / "map.json").read_text(encoding="utf-8"))
        g, (north, east) = spec["geometry"], spec.get("centre_north_east_m", (0., 0.))
        scale = g["width_m"] / g["width_px"] / STEP
        self.name, self.map = str(folder), cv2.resize(cv2.imread(str(folder / "map.png")), None, fx=scale, fy=scale,
                                                 interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        data = np.load(folder / "photos.npz")
        self.photos = data["image"]
        to_small = np.array([[scale, 0, (scale - 1) / 2], [0, scale, (scale - 1) / 2], [0, 0, 1]])
        self.to_map = to_small @ data["H"]
        h, w = self.map.shape[:2]
        corners = np.float64([[[0, 0], [WIDE - 1, 0], [WIDE - 1, HIGH - 1], [0, HIGH - 1], [(WIDE - 1) / 2, (HIGH - 1) / 2]]])
        spots = np.array([cv2.perspectiveTransform(corners, m)[0] for m in self.to_map])
        self.centres = spots[:, 4]
        y, x = np.mgrid[:h, :w]
        ne = north + g["height_m"] / 2 - (y + .5) * STEP, east - g["width_m"] / 2 + (x + .5) * STEP
        held = np.zeros((h, w), bool) if area is None else \
            (ne[0] >= area[0]) & (ne[0] < area[1]) & (ne[1] >= area[2]) & (ne[1] < area[3])
        if swap:
            held = ~held
        self.learn = (self.map.max(2) > 0) & ~held
        inside = lambda p: held[np.clip(p[:, 1], 0, h - 1).astype(int), np.clip(p[:, 0], 0, w - 1).astype(int)]
        self.test = np.flatnonzero(inside(self.centres))
        # No photo that shows any of the test ground may be learned from.
        self.use = np.flatnonzero(~np.any([inside(spots[:, i]) for i in range(5)], 0))


def score(model, flight, device, tile=300):
    """Rank every 3 m tile of the whole map for each test photo, as the flight program does."""
    h, w = flight.map.shape[:2]
    pieces, centres = [], []
    for y in range(tile // 2, h, tile // 2):
        for x in range(tile // 2, w, tile // 2):
            m = np.float32([[SIZE / tile, 0, -(x - tile / 2) * SIZE / tile], [0, SIZE / tile, -(y - tile / 2) * SIZE / tile]])
            piece = cv2.warpAffine(flight.map, m, (SIZE, SIZE), flags=cv2.INTER_AREA)
            if (piece.max(2) > 0).mean() > .4:
                pieces.append(piece)
                centres.append((x, y))
    if not pieces or not len(flight.test):
        return None
    shrunk = np.stack([cv2.resize(flight.photos[i], (SIZE, SIZE), interpolation=cv2.INTER_AREA) for i in flight.test])
    model.eval()
    run = lambda x: torch.cat([model(normal(rgb(x[i:i + 128], device))).float() for i in range(0, len(x), 128)])
    with torch.inference_mode():
        alike = (run(shrunk) @ run(np.stack(pieces)).T).cpu().numpy()
    # Right means that the middle of the photo is within 1 m of the middle of the tile, north and east.
    right = np.abs(flight.centres[flight.test][:, None] - np.array(centres)[None]).max(2) <= 100
    alike, right = alike[right.any(1)], right[right.any(1)]
    if not len(right):
        return None
    rank = np.take_along_axis(right, np.argsort(-alike, 1), 1).argmax(1) + 1
    n, r = len(centres), right.sum(1)
    guess = 1 - np.prod([(n - r - j) / (n - j) for j in range(min(5, n))], 0)
    return dict(photos=len(rank), tiles=n, first=float((rank == 1).mean()), top5=float((rank <= 5).mean()),
                guessing_first=float((r / n).mean()), guessing_top5=float(guess.mean()))


class Pairs:
    def __init__(self, flights, data, device):
        self.device, self.flights = device, [f for f in flights if f.learn.any()]
        self.maps = [rgb(np.where(f.learn[..., None], f.map, 0)[None], device) for f in self.flights]
        self.seen = [torch.from_numpy(f.learn.astype(np.float32)).to(device)[None, None] for f in self.flights]
        self.spots = [np.column_stack(np.nonzero(f.learn)[::-1]) for f in self.flights]
        places = sorted(p.name for p in (data / "drone").iterdir() if (data / "satellite" / p.name).is_dir())

        def read(name):
            first = lambda p, size: cv2.resize(cv2.imread(str(p)), (size, size), interpolation=cv2.INTER_AREA)
            views = sorted((data / "drone" / name).glob("*.jp*g"))
            return first(next((data / "satellite" / name).iterdir()), 512), \
                np.stack([first(p, SIZE) for p in views[::max(1, len(views) // 6)][:6]])
        with ThreadPoolExecutor(8) as pool:
            self.satellite, self.drone = (np.stack(x) for x in zip(*pool.map(read, places)))
        y, x = torch.meshgrid(*[(torch.arange(SIZE) + .5) / SIZE - .5] * 2, indexing="ij")
        self.grid = torch.stack([x, y, torch.ones_like(x)]).reshape(3, -1).to(device)

    def window(self, centre, turn, wide, high):
        """Matrices from a unit square to a turned window in a picture."""
        c, a, w, h = (torch.as_tensor(np.asarray(v), dtype=torch.float32, device=self.device) for v in (centre, turn, wide, high))
        o = torch.zeros_like(a)
        return torch.stack([torch.stack([torch.cos(a) * w, -torch.sin(a) * h, c[:, 0]], 1),
                            torch.stack([torch.sin(a) * w, torch.cos(a) * h, c[:, 1]], 1), torch.stack([o, o, o + 1], 1)], 1)

    def look(self, pictures, matrices):
        """What each window shows. One picture for all windows, or one each."""
        p = matrices @ self.grid
        p = p[:, :2] / p[:, 2:].clamp(min=1e-3)
        h, w = pictures.shape[2:]
        at = torch.stack([(p[:, 0] + .5) * 2 / w - 1, (p[:, 1] + .5) * 2 / h - 1], -1)
        if len(pictures) == 1:   # One tall sheet, so the map isn't copied for every window.
            out = F.grid_sample(pictures, at.reshape(1, -1, SIZE, 2), "bilinear", "zeros", False)
            return out.reshape(pictures.shape[1], len(matrices), SIZE, SIZE).transpose(0, 1)
        return F.grid_sample(pictures, at.reshape(-1, SIZE, SIZE, 2), "bilinear", "zeros", False)

    def ground(self, count, tries=30):
        """Half real photos and half pieces of the map drawn like photos, each with a 3 m tile near it."""
        k = random.randrange(len(self.flights))
        f, big, made = self.flights[k], self.maps[k], count * 3 // 2
        turn = lambda n: np.random.uniform(-math.pi, math.pi, n)
        for _ in range(tries):
            shown, centres, real = [], [], made // 2 if len(f.use) else 0
            if real:
                i = np.random.choice(f.use, real)
                zoom = np.random.uniform(.55, 1, real)
                move = (1 - zoom)[:, None] * np.random.uniform(-.5, .5, (real, 2)) * [WIDE, HIGH]
                a = np.random.uniform(-.25, .25, real) + math.pi * np.random.randint(0, 2, real)
                m = self.window(np.array([WIDE / 2, HIGH / 2]) + move, a, zoom * WIDE, zoom * HIGH)
                shown.append(self.look(rgb(f.photos[i], self.device), m))
                c = (torch.from_numpy(f.to_map[i]).float().to(self.device) @ m)[:, :, 2]
                centres.append((c[:, :2] / c[:, 2:]).cpu().numpy())
            n = made - real
            c = self.spots[k][np.random.randint(0, len(self.spots[k]), n)].astype(float)
            wide = np.exp(np.random.uniform(math.log(110), math.log(400), n))
            m = self.window(c, turn(n), wide, wide * HIGH / WIDE)
            m[:, 2, :2] = torch.randn(n, 2, device=self.device) * .06     # a little tilt
            shown.append(self.look(big, m))
            centres.append(c)
            shown, c = torch.cat(shown), np.concatenate(centres)
            t = c + np.random.uniform(-85, 85, c.shape)
            m = self.window(t, turn(made), np.full(made, 300.), np.full(made, 300.))
            good = (self.look(self.seen[k], m).mean((1, 2, 3)) > .35) & ((shown.amax(1) > 0).float().mean((1, 2)) > .6)
            good = torch.nonzero(good).ravel()
            good = good[torch.randperm(len(good), device=self.device)[:count]]
            if len(good) == count:
                gap = np.abs(c[:, None] - t[None]).max(2)
                same = torch.from_numpy(np.exp(-(gap / 70) ** 4)).float().to(self.device)   # near tiles count partly
                return shown[good], self.look(big, m[good]), same[good][:, good]
        raise SystemExit("Too little of the map is seen to train on it.")

    def pieces(self, count):
        """Two different windows of the same satellite photo."""
        x = rgb(self.satellite[np.random.choice(len(self.satellite), count, replace=False)], self.device)
        c, size = np.random.uniform(150, 362, (count, 2)), np.random.uniform(130, 230, count)
        small, turn = size * np.random.uniform(.45, 1.2, count), np.random.uniform(-math.pi, math.pi, (2, count))
        return self.look(x, self.window(c, turn[0], small, small * HIGH / WIDE)), \
            self.look(x, self.window(c + np.random.uniform(-40, 40, c.shape), turn[1], size, size)), torch.eye(count, device=self.device)

    def buildings(self, count):
        i = np.random.choice(len(self.drone), count, replace=False)
        d = rgb(self.drone[i, np.random.randint(0, self.drone.shape[1], count)], self.device)
        s = F.interpolate(rgb(self.satellite[i], self.device), SIZE, mode="area")
        return warp(d, .26, (.7, 1.1), .1), warp(s, math.pi, (.6, 1.1), .12), torch.eye(count, device=self.device)


def soften(x):
    """Our Pi camera is softer than the camera that made the map."""
    y = F.interpolate(F.interpolate(x, scale_factor=.35, mode="area"), SIZE, mode="bilinear")
    return torch.where(torch.rand(len(x), 1, 1, 1, device=x.device) < .4, y, x)


def loss_of(q, r, same, scale):
    s = scale.exp().clamp(max=100) * q @ r.T
    one = lambda s, y: -((y / y.sum(1, keepdim=True).clamp(min=1e-6) * .95 + .05 / len(y)) * s.log_softmax(1)).sum(1).mean()
    return (one(s, same) + one(s.T, same.T)) / 2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path, help="trained network to start from")
    p.add_argument("--flight", type=Path, action="append", required=True, help="folder with map.json, map.png and photos.npz")
    p.add_argument("--output", type=Path, required=True, help="new folder")
    p.add_argument("--data", type=Path, default=Path("data/university1652/train"))
    p.add_argument("--test-area", type=float, nargs=4, metavar=("N0", "N1", "E0", "E1"))
    p.add_argument("--swap", action="store_true")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--rate", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=3)
    a = p.parse_args()
    if a.swap and a.test_area is None:
        p.error("--swap needs --test-area")
    a.output.mkdir(parents=True)
    torch.manual_seed(a.seed), random.seed(a.seed), np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    flights = [Flight(f, a.test_area, a.swap) for f in a.flight]
    saved = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    model = Matcher(saved["model"])
    model.load_state_dict(saved["state"])
    model.to(device)
    results = {f.name: dict(learned_from=len(f.use), before=score(model, f, device)) for f in flights}
    pairs = Pairs(flights, a.data, device)
    model.backbone.set_grad_checkpointing()
    optimiser = torch.optim.AdamW(groups(model, a.rate), weight_decay=.05)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    average = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.99),
                                                  use_buffers=True)
    began = time.time()
    for step in range(a.steps):
        model.train()
        sets = [pairs.pieces(64), pairs.buildings(48), pairs.ground(64)]
        x = normal(torch.cat([erase(recolour(soften(s[0]))) for s in sets] + [erase(recolour(s[1])) for s in sets]))
        for g in optimiser.param_groups:
            g["lr"] = g["top"] * min(1, (step + 1) / 100) * .5 * (1 + math.cos(math.pi * step / a.steps))
        with torch.autocast(device, enabled=device == "cuda"):
            y = model(x)
        q, r = y.float().chunk(2)
        loss, begin = 0, 0
        for (one, _, same), weight in zip(sets, (.5, 1, 1.5)):
            part = slice(begin, begin + len(one))
            loss, begin = loss + weight * loss_of(q[part], r[part], same, model.scale), part.stop
        if not torch.isfinite(loss):
            raise RuntimeError("Training became unstable")
        optimiser.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimiser)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        scaler.step(optimiser), scaler.update()
        average.update_parameters(model)
        if (step + 1) % 100 == 0:
            print(f"step {step + 1}/{a.steps}, loss {loss.item():.2f}, {time.time() - began:.0f} s", flush=True)
    for f in flights:
        results[f.name]["after"] = score(average.module, f, device)
        print(f.name, json.dumps(results[f.name]))
    state = {k: v.cpu() for k, v in average.module.state_dict().items()}
    torch.save(dict(model=saved["model"], state=state), a.output / "best.pt")
    (a.output / "results.json").write_text(json.dumps(dict(steps=a.steps, seed=a.seed, test_area=a.test_area, swap=a.swap,
                                                           flights=results), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
