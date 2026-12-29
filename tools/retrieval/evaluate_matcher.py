"""Test networks from train_matcher.py on places they have never seen, using their exported ONNX files.

Exporting first means the test measures exactly what the Pi would run. Three tests: the University-1652
test set, the Hong Kong photos, and our own paving (each only if its photos are present).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
IMAGES = {".jpg", ".jpeg", ".png", ".jfif"}
_encoder = {}


def export(checkpoint, target):
    import torch
    from timm.utils import reparameterize_model
    from tools.retrieval.train_matcher import Matcher
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = Matcher(saved["model"])
    model.load_state_dict(saved["state"])
    model = reparameterize_model(model.eval())
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, torch.zeros(1, 3, 256, 256), target, input_names=["image"],
                      output_names=["embedding"], opset_version=17, dynamo=False)


def listing(folder):
    return [(str(p), p.parent.name) for p in sorted(Path(folder).glob("*/*")) if p.suffix.lower() in IMAGES]


def _encode(job):
    from localnav.retrieval import Encoder
    model, paths = job
    encoder = _encoder.setdefault(model, Encoder(model, 1))
    return np.concatenate([encoder(cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)) for p in paths])


def fingerprints(pool, model, items):
    return np.concatenate(list(pool.map(_encode, [(str(model), [p for p, _ in items[i:i + 100]])
                                                  for i in range(0, len(items), 100)])))


def score(q, q_names, g, g_names):
    """Place of the best correct photo. Ties count against us."""
    s = q @ g.T
    right = np.array(q_names)[:, None] == np.array(g_names)[None]
    best = np.where(right, s, -2).max(1)
    rank = ((s >= best[:, None]) & ~right).sum(1) + 1
    return dict(photos=len(q), choices=len(g), **{f"top{k}": float((rank <= k).mean()) for k in (1, 5, 10)},
                mean_inverse_rank=float((1 / rank).mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--output", type=Path, required=True, help="new folder for the ONNX file and results")
    p.add_argument("--paving", type=Path, help="CSV with image and label columns")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    a.output.mkdir(parents=True)
    model = a.output / "matcher.onnx"
    export(a.checkpoint, model)
    uni, hk, paving = Path("data/university1652/test"), Path("data/hong_kong/images"), Path("data/grid_labels_20261120")
    tests = {}
    if uni.exists():
        tests["university1652"] = listing(uni / "query_drone"), listing(uni / "gallery_satellite")
    if hk.exists():
        tests["hong_kong"] = listing(hk / "drone perspective"), listing(hk / "satelite")
    if a.paving:
        rows = list(csv.DictReader(a.paving.open(newline="", encoding="utf-8")))
        tests["own_paving"] = [(r["image"], r["label"]) for r in rows], [(str(f), f.stem) for f in sorted(paving.iterdir())]
    results = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for name, (queries, gallery) in tests.items():
            results[name] = score(fingerprints(pool, model, queries), [n for _, n in queries],
                                  fingerprints(pool, model, gallery), [n for _, n in gallery])
            print(name, json.dumps(results[name]), flush=True)
    (a.output / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
