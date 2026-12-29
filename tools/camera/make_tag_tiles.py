"""Make 3D-printable AprilTag tiles (STL) for camera calibration and for marking a path."""
import argparse
from datetime import datetime
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from localnav.ground_targets import path_layout, save_layout
from localnav.tag_tiles import save_stl, tile_mm, tile_picture, tile_solids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=9)
    parser.add_argument("--tag-mm", type=float, default=100., help="Black square size. The tile is 1.25 times wider")
    parser.add_argument("--spacing-m", type=float, default=1., help="Distance between tiles along the path")
    parser.add_argument("--side-m", type=float, default=.25, help="Distance of each tile centre from the tape")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 2 <= args.count <= 100 or not 40 <= args.tag_mm <= 300:
        parser.error("Use 2 to 100 tiles and a tag of 40 to 300 mm.")
    folder = args.output or Path("output") / f"tag_tiles_{datetime.now():%Y%m%d_%H%M%S}"
    one, two = folder / "one_nozzle", folder / "two_colour"
    one.mkdir(parents=True)
    two.mkdir()
    for identity in range(args.count):
        parts = tile_solids(identity, args.tag_mm)
        save_stl(parts["tile"], one / f"tile_{identity}.stl")
        save_stl(parts["white"], two / f"tile_{identity}_white.stl")
        save_stl(parts["black"], two / f"tile_{identity}_black.stl")
    pictures = [np.pad(tile_picture(i, args.tag_mm, 2), 12, constant_values=150) for i in range(args.count)]
    columns = int(np.ceil(np.sqrt(args.count)))
    pictures += [np.full_like(pictures[0], 150)] * (-args.count % columns)
    cv2.imwrite(str(folder / "preview.png"), np.vstack([np.hstack(pictures[i:i + columns])
                                                          for i in range(0, len(pictures), columns)]))
    save_layout(path_layout((args.count - 1) * args.spacing_m, args.spacing_m, args.side_m, args.tag_mm / 1000),
                folder / "layout.json")
    print(f"Saved {args.count} tiles, {tile_mm(args.tag_mm):g} mm wide, in {folder.resolve()}")


if __name__ == "__main__":
    main()
