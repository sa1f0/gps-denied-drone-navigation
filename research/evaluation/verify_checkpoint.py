"""Verify the repository's compatible ResNet-18 cross-view checkpoint."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

_MODEL_SPEC = importlib.util.spec_from_file_location(
    "pseudo_siamese", Path(__file__).resolve().parents[1] / "training/pseudo_siamese.py"
)
if _MODEL_SPEC is None or _MODEL_SPEC.loader is None:
    raise ImportError("Unable to load the repository's pseudo-Siamese model module.")
_MODEL_MODULE = importlib.util.module_from_spec(_MODEL_SPEC)
_MODEL_SPEC.loader.exec_module(_MODEL_MODULE)
CrossViewGeoLocalizer = _MODEL_MODULE.CrossViewGeoLocalizer


def images(root: Path) -> list[tuple[Path, str]]:
    return [(path, path.parent.name) for path in sorted(root.glob("*/*"))
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}]


def embed(model, entries, satellite, device, transform):
    values, labels = [], []
    with torch.no_grad():
        for path, label in entries:
            tensor = transform(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
            values.append(model.sat_net(tensor) if satellite else model.drone_net(tensor))
            labels.append(label)
    return F.normalize(torch.cat(values), dim=1).cpu().numpy(), np.array(labels)


def evaluate(root: Path, checkpoint: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if "classifier.weight" in state or state["drone_net.conv1.weight"].shape[0] != 64:
        raise ValueError("Checkpoint is not the ResNet-18 triplet model expected by this verifier.")
    model = CrossViewGeoLocalizer(embedding_dim=512).to(device)
    model.load_state_dict(state)
    model.eval()
    transform = transforms.Compose([
        transforms.Resize((256, 256)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    gallery = images(root / "gallery_satellite")
    queries = images(root / "query_drone")
    if not gallery or not queries:
        raise FileNotFoundError(f"Expected gallery_satellite and query_drone images under {root}")
    gallery_vectors, gallery_labels = embed(model, gallery, True, device, transform)
    query_vectors, query_labels = embed(model, queries, False, device, transform)
    similarities = query_vectors @ gallery_vectors.T
    order = np.argsort(-similarities, axis=1)
    print(f"device={device} checkpoint={checkpoint.name} gallery={len(gallery)} queries={len(queries)}")
    for k in (1, 5, 10):
        hits = sum(label in gallery_labels[order[i, :k]] for i, label in enumerate(query_labels))
        print(f"Recall@{k}={hits / len(query_labels) * 100:.2f}%")


def verify_onnx(model_path: Path, sample_path: Path | None = None) -> None:
    import onnx
    import onnxruntime as ort

    graph = onnx.load(str(model_path))
    graph_input = graph.graph.input[0].type.tensor_type.shape.dim
    graph_output = graph.graph.output[0].type.tensor_type.shape.dim
    input_shape = [dim.dim_value for dim in graph_input]
    output_shape = [dim.dim_value for dim in graph_output]
    if input_shape != [1, 3, 256, 256] or output_shape != [1, 512]:
        raise ValueError(f"Unexpected ONNX contract: input={input_shape}, output={output_shape}")
    if sample_path is None:
        sample_path = next(Path("test/query_drone").glob("*/*"), None)
    if sample_path is None:
        raise FileNotFoundError("No sample image found; pass --sample explicitly.")
    transform = transforms.Compose([
        transforms.Resize((256, 256)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tensor = transform(Image.open(sample_path).convert("RGB")).unsqueeze(0).numpy()
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    output = session.run(["geometry_vector"], {"drone_image": tensor})[0]
    norm = float(np.linalg.norm(output))
    if output.shape != (1, 512) or not np.isfinite(output).all() or not np.isclose(norm, 1.0, atol=1e-3):
        raise ValueError(f"Invalid ONNX output shape/values/norm: {output.shape}, {norm}")
    print(f"ONNX PASS: input={input_shape} output={output_shape} norm={norm:.6f} sample={sample_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("test"))
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/geo_model_best.pth"))
    parser.add_argument("--onnx", type=Path, help="Validate the exported ResNet-50 drone ONNX artifact.")
    parser.add_argument("--sample", type=Path, help="Sample image for ONNX smoke testing.")
    args = parser.parse_args()
    if args.onnx:
        verify_onnx(args.onnx, args.sample)
    else:
        evaluate(args.root, args.checkpoint)
