"""Known synthetic camera views: test scale, signed NED coordinates, retrieval and rejection.

These are rendered from the indexed texture; they are integration checks, not
independent agricultural validation. Ground truth never enters the localizer.
"""
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np
from localnav.registration import Registrar
from localnav.retrieval import Retriever


def render(image, geometry, north, east, altitude, yaw, camera):
    h, w = camera["height"], camera["width"]
    gsd = 2*altitude*np.tan(np.deg2rad(camera["hfov_deg"])/2)/w
    u, v = np.meshgrid(np.arange(w)-(w-1)/2, np.arange(h)-(h-1)/2)
    n = north + (-v*np.cos(yaw)-u*np.sin(yaw))*gsd
    e = east + (-v*np.sin(yaw)+u*np.cos(yaw))*gsd
    map_u = (e/geometry["width_m"]+.5)*geometry["width_px"]-.5
    map_v = (.5-n/geometry["height_m"])*geometry["height_px"]-.5
    return cv2.remap(image, map_u.astype(np.float32), map_v.astype(np.float32), cv2.INTER_LINEAR)


def main():
    root = Path.cwd()
    spec = json.loads(Path("config/map.json").read_text())
    camera = json.loads(Path("config/cameras.json").read_text())["pi_cam3"]
    # Synthetic view camera height equals provided altitude; disable physical lever here.
    camera["lever_frd_m"] = [0., 0., 0.]
    retrieval = Retriever("data/faiss_index", "weights/onnx/drone.onnx")
    registration = Registrar(spec, retrieval.metadata["tiles"], root)
    image = cv2.imread(spec["image"])
    results = []
    for n, e in ((0,0), (2,2), (-2,2), (2,-2), (-2,-2)):
        for altitude in (3.,5.,7.):
            for yaw in (0., .25):
                frame = render(image, spec["geometry"], n,e,altitude,yaw,camera)
                start = time.perf_counter()
                candidates = retrieval.search(frame, 5)
                fix = registration.localize(frame, candidates, altitude,camera)
                latency = (time.perf_counter()-start)*1000
                results.append({"truth_ne": [n,e], "altitude": altitude, "yaw": yaw,
                    "fix_ne": [fix.north,fix.east] if fix else None,
                    "error_m": float(np.hypot(fix.north-n,fix.east-e)) if fix else None,
                    "inliers": fix.inliers if fix else 0, "latency_ms": latency,
                    "candidate_ids": [tile["id"] for tile,_ in candidates]})
    uniform = registration.localize(np.full((480,640,3),128,np.uint8), retrieval.search(np.full((480,640,3),128,np.uint8)),5.,camera)
    report = {"label": "same-texture synthetic integration; not field efficacy",
              "frames":len(results), "accepted":sum(r["fix_ne"] is not None for r in results),
              "uniform_rejected": uniform is None, "rows":results}
    Path("output").mkdir(exist_ok=True)
    Path("output/local_map_benchmark.json").write_text(json.dumps(report,indent=2))
    valid = [r["error_m"] for r in results if r["error_m"] is not None]
    print({"accepted":report["accepted"], "frames":report["frames"], "error_p95":float(np.percentile(valid,95)) if valid else None,
           "latency_p95_ms":float(np.percentile([r["latency_ms"] for r in results],95)), "uniform_rejected":uniform is None})


if __name__ == "__main__":
    main()
