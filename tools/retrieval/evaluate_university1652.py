"""Measure how often the network finds the right satellite photo on University-1652.

Compares three ways of using it: the two trained halves together, the drone half for both photos,
and a plain ImageNet network with no training on this data. The test buildings are new to the
network. Use --split train to see how it does on the buildings it learned from.
Needs the dataset in data/university1652/ and torch.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

IMAGES = {".jpg", ".jpeg", ".png"}


def listing(folder):
    return [(p, p.parent.name) for p in sorted(folder.glob("*/*")) if p.suffix.lower() in IMAGES]


class Photos(Dataset):
    # The same steps as in training.
    prepare = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor(),
                                  transforms.Normalize([.485, .456, .406], [.229, .224, .225])])

    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        with Image.open(self.items[i][0]) as image:
            return self.prepare(image.convert("RGB"))


def trained(checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    nets = {}
    for branch in ("drone", "sat"):
        net = models.resnet50(weights=None)
        net.fc = torch.nn.Linear(2048, 512)
        prefix = branch + "_net."
        net.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
        nets[branch] = net
    return nets


def untrained():
    net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    net.fc = torch.nn.Identity()
    return dict(drone=net, sat=net)


@torch.inference_mode()
def vectors(net, items, device, batch, workers):
    net = net.to(device).eval()
    parts = []
    for x in DataLoader(Photos(items), batch_size=batch, num_workers=workers, pin_memory=device == "cuda"):
        with torch.autocast(device, enabled=device == "cuda"):
            y = net(x.to(device, non_blocking=True))
        parts.append(torch.nn.functional.normalize(y.float(), dim=1).cpu())
    return torch.cat(parts).numpy()


def ranks(queries, query_ids, gallery, gallery_ids):
    """Place of the correct satellite photo for each drone photo. 1 is a correct first answer."""
    scores = queries @ gallery.T
    column = {name: i for i, name in enumerate(gallery_ids)}
    if len(column) != len(gallery_ids):
        raise ValueError("Expected one satellite photo per building")
    correct = scores[np.arange(len(queries)), [column[q] for q in query_ids]]
    return (scores >= correct[:, None]).sum(axis=1)


def summary(rank):
    return dict(recall={str(k): float((rank <= k).mean()) for k in (1, 5, 10)},
                average_precision=float((1 / rank).mean()), median_rank=float(np.median(rank)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/university1652"))
    p.add_argument("--split", choices=("test", "train"), default="test")
    p.add_argument("--checkpoint", type=Path, default=Path("weights/geo_model_classification_best.pth"))
    p.add_argument("--output", type=Path, required=True, help="JSON file to write")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    if a.output.exists():
        p.error("Choose a new output file")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folders = ("gallery_satellite", "query_drone") if a.split == "test" else ("satellite", "drone")
    gallery, queries = (listing(a.data / a.split / f) for f in folders)
    names, wanted = [n for _, n in gallery], [n for _, n in queries]
    report = dict(dataset="University-1652, drone to satellite", split=a.split, gallery_images=len(gallery),
                  queries=len(queries), query_buildings=len(set(wanted)), chance_recall_1=1 / len(gallery), results={})

    def run(net, items):
        return vectors(net, items, device, a.batch, a.workers)

    ours, plain = trained(a.checkpoint), untrained()
    drone = run(ours["drone"], queries)
    for name, q, g in (("two_halves", lambda: drone, ours["sat"]), ("drone_half_for_both", lambda: drone, ours["drone"]),
                       ("imagenet_only", lambda: run(plain["drone"], queries), plain["sat"])):
        report["results"][name] = summary(ranks(q(), wanted, run(g, gallery), names))
        print(a.split, name, json.dumps(report["results"][name]), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
