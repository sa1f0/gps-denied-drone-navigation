"""Train one network to match drone photos with satellite photos of the same place.

Both kinds of photo go through the same weights. A photo and its partner are pulled together and
all other places in the batch are pushed away (symmetric InfoNCE). A larger network can act as a
teacher. Progress is judged on buildings held back from training; the University-1652 test set is
never opened here. Use evaluate_matcher.py once training is finished.

    python tools/retrieval/train_matcher.py cache  --cache output/run/photos
    python tools/retrieval/train_matcher.py train  --cache output/run/photos --output output/run/teacher --model teacher
    python tools/retrieval/train_matcher.py train  --cache output/run/photos --output output/run/medium --model medium \
        --teacher output/run/teacher/best.pt
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

SIZE = 256
IMAGES = {".jpg", ".jpeg", ".png"}
MODELS = dict(teacher="vit_base_patch14_dinov2.lvd142m",
              teacher_reg="vit_base_patch14_reg4_dinov2.lvd142m",
              medium="mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k",
              small="mobilenetv4_conv_small.e2400_r224_in1k",
              hgnet_b0="hgnetv2_b0.ssld_stage2_ft_in1k",
              hgnet_b1="hgnetv2_b1.ssld_stage2_ft_in1k",
              hgnet_b2="hgnetv2_b2.ssld_stage2_ft_in1k",
              hgnet_b3="hgnetv2_b3.ssld_stage2_ft_in1k",
              repvit="repvit_m0_9.dist_300e_in1k")
MEAN, STD = (.485, .456, .406), (.229, .224, .225)


class Matcher(nn.Module):
    """Any backbone, then 512 numbers of length one. Input is normalised as in localnav.retrieval."""

    def __init__(self, model, pretrained=False, teacher_width=0, size=224):
        """`size`: width of the pictures the teacher sees, a multiple of 14. The other networks take any."""
        super().__init__()
        import timm
        self.name, self.size = model, size
        self.patches = model.startswith("teacher")
        extra = dict(img_size=size) if self.patches else {}
        self.backbone = timm.create_model(MODELS[model], pretrained=pretrained, num_classes=0, **extra)
        width = self.backbone.num_features
        self.head = nn.Linear(width * (2 if self.patches else 1), 512)
        self.to_teacher = nn.Linear(512, teacher_width) if teacher_width else None
        self.scale = nn.Parameter(torch.tensor(math.log(1 / .07)))

    def forward(self, x):
        if self.patches:
            x = F.interpolate(x, self.size, mode="bilinear", antialias=True, align_corners=False)
            tokens = self.backbone.forward_features(x)
            y = torch.cat([tokens[:, 0], tokens[:, self.backbone.num_prefix_tokens:].mean(1)], 1)
        else:
            y = self.backbone.forward_features(x).mean((2, 3))
        return F.normalize(self.head(y), dim=1)


# --- photos ---------------------------------------------------------------------------------

def _read(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR))


def build_cache(data, folder, workers):
    """Decode every training photo once, so training doesn't wait for the disk."""
    folder.mkdir(parents=True)
    names = sorted(p.name for p in (data / "drone").iterdir() if (data / "satellite" / p.name).is_dir())
    for kind in ("drone", "satellite"):
        files = [(p, i) for i, n in enumerate(names) for p in sorted((data / kind / n).iterdir())
                 if p.suffix.lower() in IMAGES]
        out = np.lib.format.open_memmap(folder / f"{kind}.npy", "w+", np.uint8, (len(files), SIZE, SIZE, 3))
        with ProcessPoolExecutor(workers) as pool:
            for i, image in enumerate(pool.map(_read, [p for p, _ in files], chunksize=64)):
                out[i] = image
        out.flush()
        np.save(folder / f"{kind}_place.npy", np.array([i for _, i in files]))
        print(kind, len(files), flush=True)
    (folder / "names.json").write_text(json.dumps(names))


# --- changing the photos during training ----------------------------------------------------

def warp(x, turn, zoom, shift):
    """Random turn, zoom and shift on the GPU. Edges are mirrored."""
    n = len(x)
    a = (torch.rand(n, device=x.device) * 2 - 1) * turn
    s = torch.exp(torch.rand(n, device=x.device) * (math.log(zoom[1]) - math.log(zoom[0])) + math.log(zoom[0]))
    t = (torch.rand(n, 2, device=x.device) * 2 - 1) * shift
    cos, sin = torch.cos(a) * s, torch.sin(a) * s
    m = torch.stack([torch.stack([cos, -sin, t[:, 0]], 1), torch.stack([sin, cos, t[:, 1]], 1)], 1)
    return F.grid_sample(x, F.affine_grid(m, x.shape, align_corners=False), "bilinear", "reflection", False)


def recolour(x):
    n, one = len(x), lambda lo, hi: torch.rand(len(x), 1, 1, 1, device=x.device) * (hi - lo) + lo
    x = x * one(.65, 1.35)
    x = (x - x.mean((1, 2, 3), keepdim=True)) * one(.6, 1.4) + x.mean((1, 2, 3), keepdim=True)
    grey = x.mean(1, keepdim=True)
    x = grey + (x - grey) * one(.4, 1.4)
    x = x * (1 + (torch.rand(n, 3, 1, 1, device=x.device) - .5) * .2)
    x = torch.where(torch.rand(n, 1, 1, 1, device=x.device) < .1, grey.expand_as(x), x).clamp(0, 1)
    soft = F.interpolate(F.interpolate(x, scale_factor=.4, mode="area"), x.shape[-1], mode="bilinear")
    return torch.where(torch.rand(n, 1, 1, 1, device=x.device) < .25, soft, x)


def erase(x):
    for i in (torch.rand(len(x)) < .3).nonzero().flatten().tolist():
        h, w = (random.randint(SIZE // 8, SIZE // 3) for _ in range(2))
        top, left = random.randint(0, SIZE - h), random.randint(0, SIZE - w)
        x[i, :, top:top + h, left:left + w] = x[i].mean()
    return x


def tensor(batch, device):
    return torch.from_numpy(batch).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255


def normal(x):
    mean, std = (torch.tensor(v, device=x.device).view(1, 3, 1, 1) for v in (MEAN, STD))
    return (x - mean) / std


# --- learning -------------------------------------------------------------------------------

def info_nce(q, r, place, scale, smooth=.1):
    """Every view of the same building counts as a correct partner."""
    scores = scale.exp().clamp(max=100) * q @ r.T
    same = (place[:, None] == place[None]).float()
    same = same / same.sum(1, keepdim=True) * (1 - smooth) + smooth / len(q)
    return -((same * scores.log_softmax(1)).sum(1).mean() + (same * scores.T.log_softmax(1)).sum(1).mean()) / 2


def copy_teacher(q, r, tq, tr, extra=None, heat=.05):
    """Rank the batch the way the teacher does, and land near its fingerprints."""
    loss = 0
    for a, b, ta, tb in ((q, r, tq, tr), (r, q, tr, tq), (q, q, tq, tq)):
        loss = loss + F.kl_div((a @ b.T / heat).log_softmax(1), (ta @ tb.T / heat).softmax(1), reduction="batchmean")
    if extra is not None:
        mine, target = F.normalize(extra(torch.cat([q, r])), dim=1), torch.cat([tq, tr])
        loss = loss + 2 * (1 - (mine * target).sum(1)).mean()
    return loss


def mixed(device):
    """Half the numbers' length, for speed. bfloat16 because RepViT's numbers grow too large for float16."""
    return torch.autocast(device, torch.bfloat16, enabled=device == "cuda")


def fingerprints(model, photos, device):
    model.eval()
    with torch.inference_mode(), mixed(device):
        return torch.cat([model(normal(tensor(photos[i:i + 256], device))).float() for i in range(0, len(photos), 256)])


def look_alikes(gallery, learn, count=24):
    """For every building, the training buildings whose satellite photos look most like it to the network."""
    alike = gallery @ gallery.T
    alike.fill_diagonal_(-9)
    others = torch.ones(len(gallery), dtype=torch.bool, device=gallery.device)
    others[torch.as_tensor(learn, device=gallery.device)] = False
    alike[:, others] = -9
    return alike.topk(min(count, len(learn) - 1), 1).indices.tolist()


def choose(learn, near, places, alike):
    """Buildings for one batch. With `near`, they come in groups that are hard to tell apart."""
    if near is None:
        return random.sample(learn, places)
    chosen = {}                          # Keeps the order and allows no building twice.
    while len(chosen) < places:
        start = random.choice(learn)
        if start in chosen:
            continue
        group = [start] + [i for i in random.sample(near[start], len(near[start])) if i not in chosen][:alike - 1]
        chosen.update(dict.fromkeys(group[:places - len(chosen)]))
    return list(chosen)


def recall(queries, gallery, places):
    """Held-back drone photos against every satellite photo, trained buildings included."""
    scores = queries @ gallery.T
    if not torch.isfinite(scores).all():
        raise RuntimeError("The network gave numbers that aren't finite, so its score would be wrong")
    device = scores.device
    right = scores.gather(1, torch.as_tensor(places, device=device)[:, None])
    rank = (scores >= right).sum(1).float()
    return {k: v.item() for k, v in dict(first=(rank <= 1).float().mean(), top5=(rank <= 5).float().mean(),
                                         mean_inverse_rank=(1 / rank).mean()).items()}


def groups(model, rate):
    """Later layers learn faster than earlier ones, and the new layers fastest."""
    fresh = [p for n, p in model.named_parameters() if not n.startswith("backbone") and p.requires_grad]
    old = [p for n, p in model.named_parameters() if n.startswith("backbone") and p.requires_grad]
    return [dict(params=old, lr=rate, top=rate), dict(params=fresh, lr=rate * 5, top=rate * 5)]


def train(a):
    a.output.mkdir(parents=True)
    torch.manual_seed(a.seed), random.seed(a.seed), np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    names = json.loads((a.cache / "names.json").read_text())
    drone, satellite = (np.load(a.cache / f"{k}.npy", mmap_mode="r") for k in ("drone", "satellite"))
    drone_place, sat_place = (np.load(a.cache / f"{k}_place.npy") for k in ("drone", "satellite"))
    if not np.array_equal(sat_place, np.arange(len(names))):
        raise ValueError("Expected one satellite photo per building")
    satellite = np.array(satellite)
    order = random.Random(1652).sample(range(len(names)), len(names))
    held, learn = sorted(order[:a.held_back]), sorted(order[a.held_back:])
    views = [np.flatnonzero(drone_place == i) for i in range(len(names))]
    check = np.concatenate([views[i][::3] for i in held])
    check_photos, check_places = np.array(drone[check]), drone_place[check]

    guide = None
    if a.teacher:
        saved = torch.load(a.teacher, map_location="cpu", weights_only=True)
        guide = Matcher(saved["model"], size=saved.get("size", 224)).to(device).eval().requires_grad_(False)
        guide.load_state_dict(saved["state"], strict=False)
    model = Matcher(a.model, pretrained=True, teacher_width=512 if guide else 0, size=a.teacher_size).to(device)
    if a.save_memory:
        model.backbone.set_grad_checkpointing()
    if model.patches:  # keep the general knowledge in the early layers
        model.backbone.requires_grad_(False)
        for block in model.backbone.blocks[-a.open_blocks:]:
            block.requires_grad_(True)
        model.backbone.norm.requires_grad_(True)
    optimiser = torch.optim.AdamW(groups(model, a.rate), weight_decay=.05)
    average = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.998),
                                                  use_buffers=True)
    steps = len(learn) * 54 // (a.places * a.views)
    total, step, best, history, near = steps * a.epochs, 0, -1., [], None
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k != "run"}
    (a.output / "settings.json").write_text(json.dumps(settings | dict(
        steps_per_epoch=steps, held_back=[names[i] for i in held]), indent=1))
    for epoch in range(1, a.epochs + 1):
        model.train()
        started, losses = time.time(), []
        for _ in range(steps):
            chosen = np.repeat(choose(learn, near, a.places, a.alike), a.views)
            picks = np.array([random.choice(views[i]) for i in chosen])
            d, s = tensor(drone[picks], device), tensor(satellite[chosen], device)
            if a.nadir_turn:
                d = warp(d, math.radians(a.nadir_turn), (.7, 1.1), .1)
            s = warp(s, math.pi, (.6, 1.1), .12)
            x = normal(torch.cat([erase(recolour(d)), erase(recolour(s))]))
            place = torch.from_numpy(chosen).to(device)
            ramp = min(1, (step + 1) / (steps * .5)) * .5 * (1 + math.cos(math.pi * step / total))
            for g in optimiser.param_groups:
                g["lr"] = g["top"] * ramp
            with mixed(device):
                y = model(x)
                t = guide(x) if guide else None
            q, r = y.float().chunk(2)
            loss = info_nce(q, r, place, model.scale)
            if guide:
                loss = loss + a.copy * copy_teacher(q, r, *t.float().chunk(2), model.to_teacher)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimiser.step()
            average.update_parameters(model)
            losses.append(loss.detach())
            step += 1
            if step % 100 == 0:
                print(f"step {step}/{total}, loss {loss.item():.3f}, {time.time() - started:.0f} s", flush=True)
        gallery = fingerprints(average.module, satellite, device)
        score = recall(fingerprints(average.module, check_photos, device), gallery, check_places)
        if a.alike:
            near = look_alikes(gallery, learn)
        row = dict(epoch=epoch, loss=torch.stack(losses).mean().item(), **score, seconds=round(time.time() - started, 1))
        history.append(row)
        print(json.dumps(row), flush=True)
        (a.output / "history.json").write_text(json.dumps(history, indent=1))
        if not math.isfinite(row["loss"]):
            raise RuntimeError("Training became unstable")
        if score["mean_inverse_rank"] > best:
            best = score["mean_inverse_rank"]
            state = {k: v.cpu() for k, v in average.module.state_dict().items() if not k.startswith("to_teacher")}
            torch.save(dict(model=a.model, size=a.teacher_size, state=state, epoch=epoch, held_back_score=score), a.output / "best.pt")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    c = sub.add_parser("cache", help="prepare the photos once")
    c.add_argument("--data", type=Path, default=Path("data/university1652/train"))
    c.add_argument("--cache", type=Path, required=True)
    c.add_argument("--workers", type=int, default=8)
    c.set_defaults(run=lambda a: build_cache(a.data, a.cache, a.workers))
    t = sub.add_parser("train", help="train a network")
    t.add_argument("--cache", type=Path, required=True)
    t.add_argument("--output", type=Path, required=True, help="new folder")
    t.add_argument("--model", choices=MODELS, required=True)
    t.add_argument("--teacher", type=Path)
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--places", type=int, default=64, help="buildings in a batch")
    t.add_argument("--views", type=int, default=1, help="drone photos of each building in a batch")
    t.add_argument("--rate", type=float, default=5e-4)
    t.add_argument("--copy", type=float, default=1., help="weight on copying the teacher")
    t.add_argument("--open-blocks", type=int, default=4, help="teacher layers that may change")
    t.add_argument("--teacher-size", type=int, default=224, help="picture width when training the teacher, a multiple of 14")
    t.add_argument("--alike", type=int, default=0, help="from the second pass on, fill batches with groups of this many buildings that look alike")
    t.add_argument("--nadir-turn", type=float, default=15., help="largest random turn of drone photos, degrees")
    t.add_argument("--save-memory", action="store_true",
                   help="work some layers out twice instead of storing them; use it when the graphics card is full")
    t.add_argument("--held-back", type=int, default=70)
    t.add_argument("--seed", type=int, default=7)
    t.set_defaults(run=train)
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
