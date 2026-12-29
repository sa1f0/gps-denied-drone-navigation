"""Train and export an experimental compact paired retrieval model on the PC."""

import argparse
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from localnav.retrieval import digest


MEAN = (.485, .456, .406)
STD = (.229, .224, .225)
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.jfif'}


def write_json(path, value):
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def images(path):
    return sorted(item for item in path.iterdir() if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS)


def inventory(root):
    sites = {}
    for directory in sorted((root / 'drone').iterdir()):
        reference = root / 'satellite' / directory.name
        if directory.is_dir() and reference.is_dir():
            queries, references = images(directory), images(reference)
            if queries and references:
                sites[directory.name] = (queries, references[0])
    if len(sites) < 24:
        raise ValueError('The experiment needs at least 24 separate paired site IDs.')
    return sites


class Pairs(Dataset):
    def __init__(self, sites, identifiers, count, transform, reference_transform, training):
        self.sites, self.identifiers = sites, identifiers
        self.count, self.transform, self.reference_transform = count, transform, reference_transform
        self.training = training

    def __len__(self):
        return len(self.identifiers) * self.count

    def __getitem__(self, index):
        site, sample = divmod(index, self.count)
        queries, reference = self.sites[self.identifiers[site]]
        if self.training:
            query = random.choice(queries)
        else:
            query = queries[min(len(queries)-1, (2*sample+1)*len(queries)//(2*self.count))]
        with Image.open(query) as image:
            query_tensor = self.transform(image.convert('RGB'))
        with Image.open(reference) as image:
            reference_tensor = self.reference_transform(image.convert('RGB'))
        return query_tensor, reference_tensor, site


class CompactEncoder(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        network = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        self.backbone = network.features
        self.drone = nn.Linear(576, 512, bias=False)
        self.reference = nn.Linear(576, 512, bias=False)
        self.reference.load_state_dict(self.drone.state_dict())

    def forward(self, image, reference=False):
        pooled = self.backbone(image).mean(dim=(2, 3))
        return F.normalize((self.reference if reference else self.drone)(pooled), dim=1)


class ExportBranch(nn.Module):
    def __init__(self, encoder, reference):
        super().__init__()
        self.encoder, self.reference = encoder, reference

    def forward(self, image):
        return self.encoder(image, reference=self.reference)


def contrastive_loss(q, r, sites):
    scores = q.float() @ r.float().T / .07
    positive = sites[:, None] == sites[None, :]
    matched = scores.masked_fill(~positive, -torch.inf)
    # Several aerial views may share a site within a batch. All are positives.
    return sum((scores.logsumexp(dim) - matched.logsumexp(dim)).mean() for dim in (0, 1)) / 2


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    queries, gallery = [], {}
    truth = []
    for q, r, sites in loader:
        queries.append(model(q.to(device)).cpu())
        results = model(r.to(device), reference=True).cpu()
        for site, embedding in zip(sites.tolist(), results):
            gallery.setdefault(site, embedding)
        truth.extend(sites.tolist())
    order = sorted(gallery)
    scores = torch.cat(queries) @ torch.stack([gallery[site] for site in order]).T
    ranks = torch.tensor(order)[scores.argsort(descending=True)]
    correct = ranks == torch.tensor(truth)[:, None]
    site_recall = correct[:, 0].float().reshape(len(order), -1).mean(dim=1)
    return {'queries': len(truth), 'sites': len(gallery),
            'recall_at_1': site_recall.mean().item(),
            'recall_at_3': correct[:, :3].any(dim=1).float().mean().item(),
            'recall_at_5': correct[:, :5].any(dim=1).float().mean().item()}


def run(args, progress):
    sites = inventory(args.data)
    order = sorted(sites)
    random.Random(args.seed).shuffle(order)
    held_out_count = max(4, round(.12 * len(order)))
    test_ids = sorted(order[:held_out_count])
    val_ids = sorted(order[held_out_count:2*held_out_count])
    train_ids = sorted(order[2*held_out_count:])
    split = dict(seed=args.seed, training=train_ids, validation=val_ids, test=test_ids,
                 scope='Site-ID separation in the repository training dataset. Adjacent or overlapping imagery between site IDs was not independently checked.')
    write_json(args.output / 'split.json', split)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cpu':
        raise RuntimeError('Use a CUDA-enabled PC for this experiment.')
    evaluation_transform = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor(),
                                               transforms.Normalize(MEAN, STD)])
    augmentation = transforms.Compose([
        transforms.RandomResizedCrop((256, 256), scale=(.8, 1.), ratio=(.9, 1.1)),
        transforms.RandomHorizontalFlip(), transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=.2, contrast=.2, saturation=.2),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    datasets = [Pairs(sites, train_ids, args.views, augmentation, evaluation_transform, True),
                Pairs(sites, val_ids, 4, evaluation_transform, evaluation_transform, False),
                Pairs(sites, test_ids, 4, evaluation_transform, evaluation_transform, False)]
    training, validation, test = [DataLoader(dataset, batch_size=args.batch_size, shuffle=index == 0,
                    num_workers=args.workers, pin_memory=True,
                    persistent_workers=(index != 2 and args.workers > 0))
                    for index, dataset in enumerate(datasets)]
    progress.update(status='initializing', device=torch.cuda.get_device_name(), training_sites=len(train_ids),
                    validation_sites=len(val_ids), test_sites=len(test_ids), training_pairs_per_epoch=len(training.dataset))
    write_json(args.output / 'status.json', progress)
    model = CompactEncoder(pretrained=True).to(device)
    optimizer = torch.optim.AdamW([{'params': model.backbone.parameters(), 'lr': .00025},
                                   {'params': list(model.drone.parameters()) + list(model.reference.parameters()), 'lr': .001}],
                                  weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    checkpoint = args.output / 'best.pt'
    score, best_epoch = -1., 0
    for epoch in range(1, args.epochs + 1):
        progress.update(status='training', epoch=epoch, batch=0, batches=len(training))
        write_json(args.output / 'status.json', progress)
        started = perf_counter()
        model.train()
        losses = []
        for batch, (query, reference, group) in enumerate(training, start=1):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                q = model(query.to(device, non_blocking=True))
                r = model(reference.to(device, non_blocking=True), reference=True)
            loss = contrastive_loss(q, r, group.to(device, non_blocking=True))
            if not torch.isfinite(loss):
                raise RuntimeError('Training encountered a non-finite loss.')
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            if batch % 10 == 0:
                progress.update(batch=batch, batch_loss=losses[-1])
                write_json(args.output / 'status.json', progress)
        scheduler.step()
        metrics = evaluate(model, validation, device)
        entry = dict(epoch=epoch, loss=sum(losses)/len(losses), validation=metrics, seconds=perf_counter()-started)
        progress['history'].append(entry)
        if metrics['recall_at_1'] > score:
            score, best_epoch = metrics['recall_at_1'], epoch
            torch.save(model.state_dict(), checkpoint)
        progress.update(best_epoch=best_epoch, best_recall_at_1=score)
        write_json(args.output / 'status.json', progress)
        print(json.dumps(entry), flush=True)
    progress['status'] = 'validating and exporting'
    write_json(args.output / 'status.json', progress)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    progress['independent_site_test'] = evaluate(model, test, device)
    model = model.cpu().eval()
    destination = args.output / 'onnx'
    destination.mkdir()
    for name, reference in [('drone', False), ('sat', True)]:
        torch.onnx.export(ExportBranch(model, reference), (torch.zeros(1, 3, 256, 256),),
                          str(destination / f'{name}.onnx'), input_names=['image'], output_names=['embedding'],
                          opset_version=17, dynamo=False)
    write_json(destination / 'export.json', {
        'architecture': 'MobileNetV3-Small with paired 512-dimensional output heads',
        'checkpoint_sha256': digest(checkpoint), 'drone_sha256': digest(destination / 'drone.onnx'),
        'sat_sha256': digest(destination / 'sat.onnx'), 'preprocess': 'RGB PIL bilinear 256x256 ImageNet mean/std',
        'quantized': False, 'status': 'experimental offline comparison; not deployed'})
    progress['status'] = 'trained; external audit pending'
    write_json(args.output / 'status.json', progress)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('train'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--views', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=48)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=4219)
    args = parser.parse_args()
    if min(args.epochs, args.views, args.batch_size) < 1 or args.workers < 0:
        parser.error('Epoch, views and batch size must be positive. Worker count may be zero.')
    args.output.mkdir(parents=True, exist_ok=False)
    progress = dict(run='Compact retrieval candidate', status='starting', epochs=args.epochs, history=[])
    write_json(args.output / 'status.json', progress)
    try:
        run(args, progress)
    except (Exception, KeyboardInterrupt) as error:
        progress.update(status='stopped', error=str(error))
        write_json(args.output / 'status.json', progress)
        raise


if __name__ == '__main__':
    main()
