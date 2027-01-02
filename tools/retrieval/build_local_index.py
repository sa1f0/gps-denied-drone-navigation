"""Generate overlapping map tiles and persist the correctly paired FAISS index."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cv2
import faiss
import numpy as np
from localnav.retrieval import BALANCE_FROM, Encoder, balance, balanced, digest
from localnav.tiling import axis_starts,metric_tile_size
from localnav.geometry import MapGeometry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--map", type=Path, default=Path("config/map.json"))
    p.add_argument("--encoders", type=Path, default=Path("weights/onnx"))
    p.add_argument("--output", type=Path, default=Path("data/faiss_index"))
    p.add_argument("--tile-fraction", type=float, default=.6)
    p.add_argument("--tile-pixels", type=int, default=768)
    p.add_argument("--tile-width-m",type=float)
    p.add_argument("--tile-height-m",type=float)
    p.add_argument("--overlap",type=float,default=.5)
    p.add_argument("--balance", action="store_true", help=f"for maps of {BALANCE_FROM} pieces or more: adapt the search to this map")
    args = p.parse_args()
    if not .3 <= args.tile_fraction <= 1 or args.tile_pixels < 256:
        p.error("tile fraction must be .3..1 and tile pixels >=256")
    spec = json.loads(args.map.read_text())
    image = cv2.imread(spec["image"])
    if image is None:
        raise FileNotFoundError(spec["image"])
    h, w = image.shape[:2]
    if (w,h) != (spec["geometry"]["width_px"],spec["geometry"]["height_px"]):
        p.error("Map geometry does not match its image dimensions")
    if not 0<=args.overlap<1:
        p.error("Overlap must be in [0,1)")
    if args.tile_width_m is not None:
        tw,th = metric_tile_size(spec["geometry"],args.tile_width_m,args.tile_height_m or args.tile_width_m)
        xs,ys = axis_starts(w,tw,args.overlap),axis_starts(h,th,args.overlap)
    else:
        if args.tile_height_m is not None:
            p.error("--tile-height-m requires --tile-width-m")
        tw, th = int(w*args.tile_fraction), int(h*args.tile_fraction)
        xs,ys = np.linspace(0,w-tw,3).astype(int),np.linspace(0,h-th,3).astype(int)
    geometry = MapGeometry(**spec["geometry"])
    args.output.mkdir(parents=True, exist_ok=True)
    encoder = Encoder(args.encoders / "sat.onnx")
    tiles, embeddings = [], []
    (args.output / "tiles").mkdir(exist_ok=True)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            tile_id = f"n{iy}_e{ix}"
            path = args.output / "tiles" / (tile_id + ".png")
            tile = cv2.resize(image[y:y+th, x:x+tw], (args.tile_pixels, args.tile_pixels))
            cv2.imwrite(str(path), tile)
            sx, sy = tw/args.tile_pixels, th/args.tile_pixels
            tiles.append({"id": tile_id, "image": path.as_posix(),
                          "pixel_transform": [float(x+(sx-1)/2),float(y+(sy-1)/2),sx,sy],
                          "north_east_bounds_m":[*geometry.pixel_to_ne(x-.5,y-.5),
                                                 *geometry.pixel_to_ne(x+tw-.5,y+th-.5)]})
            embeddings.append(encoder(tile)[0])
    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
    if args.balance:
        if len(embeddings) < BALANCE_FROM:
            raise SystemExit(f"--balance needs at least {BALANCE_FROM} map pieces, this map has {len(embeddings)}")
        centre, matrix = balance(embeddings)
        np.savez(args.output / "balance.npz", centre=centre, matrix=matrix)
        embeddings = balanced(embeddings, centre, matrix)
    index = faiss.IndexFlatIP(512)
    index.add(embeddings)
    faiss.write_index(index, str(args.output / "satellite.faiss"))
    metadata = {"tiles": tiles, "balanced": args.balance, "map_sha256": digest(spec["image"]),
                "drone_sha256": digest(args.encoders / "drone.onnx"),
                "sat_sha256": digest(args.encoders / "sat.onnx"),
                "export": json.loads((args.encoders / "export.json").read_text()),
                "metric": "cosine via L2-normalized IndexFlatIP"}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Persisted {index.ntotal} tiles, 512 dimensions")


if __name__ == "__main__":
    main()
