"""Run the real encoder on a saved image; no camera or flight-controller access.

This measures execution only. It does not establish localization accuracy or
the throughput/latency of a complete navigation pipeline.
"""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np
from localnav.retrieval import Encoder, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=Path('weights/onnx/drone.onnx'))
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--runs', type=int, default=10)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if not 1 <= a.runs <= 100 or not 1 <= a.threads <= 4:
        p.error('Use 1..100 runs and 1..4 threads')
    if a.output.exists():
        p.error('Choose a new output filename to preserve earlier measurements')
    image = cv2.imread(str(a.image))
    if image is None:
        p.error('Cannot read the input image')
    encoder = Encoder(a.model, threads=a.threads)
    encoder(image)  # Warm-up is excluded from the timing summary.
    elapsed = []
    for _ in range(a.runs):
        start = time.perf_counter()
        embedding = encoder(image)
        elapsed.append((time.perf_counter() - start) * 1000)
    report = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        model_sha256=digest(a.model), image_sha256=digest(a.image),
        threads=a.threads, runs=a.runs, latency_ms=elapsed,
        median_ms=float(np.median(elapsed)), p95_ms=float(np.percentile(elapsed, 95)),
        embedding_shape=list(embedding.shape), embedding_norm=float(np.linalg.norm(embedding)),
        versions={n: importlib.metadata.version(n) for n in ('onnxruntime', 'mavsdk', 'faiss-cpu')},
        scope='Saved-image encoder execution only; no camera, navigation accuracy, VIO or flight-controller test',
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
