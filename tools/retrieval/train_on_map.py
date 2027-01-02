"""Get a trained network used to the satellite map it will fly over. Needs the map only, no drone photos.

    python tools/retrieval/train_on_map.py weights/onnx_v2_hgnet_b2/checkpoint.pt --map config/map.json --piece-m 290 \
        --output output/my_network

Each step shows pairs of map windows that lie close together, turned, zoomed and recoloured differently, and the network
learns that they belong together. Buildings from University-1652 are mixed in, so it doesn't forget drone photos.
It works without a graphics card: 160 steps took about 2 minutes on a PC. Afterwards, export it with evaluate_matcher.py.
"""
import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.retrieval.train_matcher import IMAGES, SIZE, Matcher, erase, groups, info_nce, normal, recolour, tensor, warp


class Map:
    def __init__(self, spec, piece_m):
        self.image, g = cv2.imread(spec["image"]), spec["geometry"]
        if self.image is None:
            raise FileNotFoundError(spec["image"])
        # One map pixel more or less fills one pixel of the network's picture.
        scale = min(1, 1.25 * SIZE / piece_m * g["width_m"] / g["width_px"])
        self.image = cv2.resize(self.image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        self.side = piece_m * self.image.shape[1] / g["width_m"]
        if min(self.image.shape[:2]) < 2.2 * self.side:
            raise SystemExit("The map is too small for pieces of this size")

    def windows(self, centres, turns, sides):
        out = []
        for (x, y), turn, side in zip(centres, turns, sides):
            m = cv2.getRotationMatrix2D((x, y), math.degrees(turn), SIZE / side)
            m[:, 2] += SIZE / 2 - np.array([x, y])
            out.append(cv2.warpAffine(self.image, m, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[..., ::-1])
        return np.stack(out)

    def pairs(self, count):
        """A window as a drone might see it, and a map piece near it."""
        h, w = self.image.shape[:2]
        centres = np.random.uniform([self.side, self.side], [w - self.side, h - self.side], (count, 2))
        near = centres + np.random.uniform(-.22, .22, (count, 2)) * self.side
        seen = self.windows(centres, np.random.uniform(-.3, .3, count), self.side * np.random.uniform(.75, 1.2, count))
        return seen, self.windows(near, np.random.uniform(-.1, .1, count), self.side * np.random.uniform(.95, 1.05, count))


class Buildings:
    def __init__(self, data):
        self.names = sorted(p.name for p in (data / "drone").iterdir() if (data / "satellite" / p.name).is_dir())
        self.photos = lambda kind, name: [p for p in sorted((data / kind / name).iterdir()) if p.suffix.lower() in IMAGES]

    def pairs(self, count):
        read = lambda path: cv2.resize(cv2.imread(str(path)), (SIZE, SIZE), interpolation=cv2.INTER_AREA)[..., ::-1]
        names = random.sample(self.names, count)
        return [np.stack([read(random.choice(self.photos(kind, n))) for n in names]) for kind in ("drone", "satellite")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--map", type=Path, default=Path("config/map.json"))
    p.add_argument("--piece-m", type=float, required=True, help="width of a map piece, as in the index")
    p.add_argument("--output", type=Path, required=True, help="new folder")
    p.add_argument("--data", type=Path, default=Path("data/university1652/train"))
    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--pieces", type=int, default=40, help="map windows in a step")
    p.add_argument("--buildings", type=int, default=16, help="buildings in a step")
    p.add_argument("--rate", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=3)
    a = p.parse_args()
    a.output.mkdir(parents=True)
    random.seed(a.seed), np.random.seed(a.seed), torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    saved = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    model = Matcher(saved["model"], size=saved.get("size", 224)).to(device).train()
    model.load_state_dict(saved["state"])
    ground, buildings = Map(json.loads(a.map.read_text(encoding="utf-8")), a.piece_m), Buildings(a.data)
    optimiser = torch.optim.AdamW(groups(model, a.rate), weight_decay=.05)
    average = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.995), use_buffers=True)
    began = time.time()
    for step in range(a.steps):
        (drone, satellite), (seen, near) = buildings.pairs(a.buildings), ground.pairs(a.pieces)
        drone, satellite, seen, near = (tensor(np.ascontiguousarray(x), device) for x in (drone, satellite, seen, near))
        x = [recolour(warp(drone, .26, (.7, 1.1), .1)), recolour(warp(satellite, math.pi, (.6, 1.1), .12)),
             recolour(recolour(seen)), recolour(recolour(near))]
        for g in optimiser.param_groups:
            g["lr"] = g["top"] * min(1, (step + 1) / 60) * .5 * (1 + math.cos(math.pi * step / a.steps))
        q, r, s, t = model(normal(torch.cat([erase(v) for v in x]))).split([a.buildings] * 2 + [a.pieces] * 2)
        loss = info_nce(q, r, torch.arange(len(q), device=device), model.scale) + info_nce(s, t, torch.arange(len(s), device=device), model.scale)
        if not torch.isfinite(loss):
            raise RuntimeError("Training became unstable")
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimiser.step()
        average.update_parameters(model)
        if step % 10 == 0:
            print(f"step {step}/{a.steps}, loss {loss.item():.3f}, {time.time() - began:.0f} s", flush=True)
    torch.save(dict(saved, state={k: v.cpu() for k, v in average.module.state_dict().items()}), a.output / "checkpoint.pt")


if __name__ == "__main__":
    main()
