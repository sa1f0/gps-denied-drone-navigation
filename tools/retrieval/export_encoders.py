"""Export both branches of the existing ResNet-50 checkpoint without retraining."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import torch.nn.functional as F
from torchvision.models import resnet50
from localnav.retrieval import digest


class Branch(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = resnet50(weights=None)
        self.net.fc = torch.nn.Linear(2048, 512)

    def forward(self, x):
        return F.normalize(self.net(x), p=2, dim=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path("weights/geo_model_classification_best.pth"))
    p.add_argument("--output", type=Path, default=Path("weights/onnx"))
    args = p.parse_args()
    torch.set_num_threads(2)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for branch in ("drone", "sat"):
        model = Branch().eval()
        prefix = branch + "_net."
        model.net.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
        destination = args.output / (branch + ".onnx")
        torch.onnx.export(model, torch.zeros(1, 3, 256, 256), destination,
                          input_names=["image"], output_names=["embedding"],
                          opset_version=17, dynamo=False)
        print(destination, flush=True)
    (args.output / "export.json").write_text(json.dumps({"checkpoint_sha256": digest(args.checkpoint),
        "drone_sha256": digest(args.output / "drone.onnx"), "sat_sha256": digest(args.output / "sat.onnx"),
        "preprocess": "RGB PIL bilinear 256x256 ImageNet mean/std", "quantized": False}, indent=2))


if __name__ == "__main__":
    main()
