"""Measure paired-encoder Recall@K on labeled independent HK views."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2
import faiss
import numpy as np
from localnav.retrieval import Encoder, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("output/retrieval_hk.json"))
    args = p.parse_args()
    sat = Encoder("weights/onnx/sat.onnx")
    drone = Encoder("weights/onnx/drone.onnx")
    images = lambda path: sorted(x for x in path.glob("*/*") if x.suffix.lower() in (".png", ".jpg", ".jpeg"))
    gallery = images(Path("data/hong_kong/images/satelite"))
    queries = images(Path("data/hong_kong/images/drone perspective"))
    if not gallery or not queries:
        raise FileNotFoundError("Labeled HK images unavailable")
    index = faiss.IndexFlatIP(512)
    index.add(np.concatenate([sat(cv2.imread(str(path))) for path in gallery]))
    hits = {str(k): 0 for k in (1, 5, 10)}
    rows, latencies = [], []
    for path in queries:
        start = time.perf_counter()
        embedding = drone(cv2.imread(str(path)))
        latencies.append((time.perf_counter()-start)*1000)
        scores, ids = index.search(embedding, min(10, len(gallery)))
        predictions = [gallery[i].parent.name for i in ids[0]]
        label = path.parent.name
        for k in hits:
            hits[k] += label in predictions[:int(k)]
        rows.append({"query": str(path), "label": label, "predictions": predictions,
                     "scores": scores[0].tolist()})
    report = {"gallery_images": len(gallery), "gallery_labels": len(set(x.parent.name for x in gallery)),
              "queries": len(queries), "recall": {k: v/len(queries) for k,v in hits.items()},
              "encoder_ms_p50": float(np.median(latencies)), "encoder_ms_p95": float(np.percentile(latencies,95)),
              "device": "Windows host CPU; not a Raspberry Pi benchmark", "quantized": False,
              "drone_sha256": digest("weights/onnx/drone.onnx"), "sat_sha256": digest("weights/onnx/sat.onnx"), "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k,v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
