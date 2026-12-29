"""Prepare a surveyed north-up field map, optionally rectifying a single flat-ground image."""
import argparse
import csv
import json
import math
from pathlib import Path
from PIL import Image


def rectify_flat_image(image, controls_path, width_m, height_m, pixels_per_meter):
    import cv2
    import numpy as np

    with controls_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = ("u_px", "v_px", "north_m", "east_m")
        if not set(columns) <= set(reader.fieldnames or ()):
            raise ValueError("Control CSV needs u_px,v_px,north_m,east_m headers.")
        controls = np.asarray([[float(row[key]) for key in columns] for row in reader], dtype=float)
    if len(controls) < 4 or not np.isfinite(controls).all():
        raise ValueError("Supply at least four finite surveyed controls across the photograph.")
    source = controls[:, :2]
    if np.any(source < 0) or np.any(source >= np.asarray(image.size)):
        raise ValueError("A control's pixel coordinate falls outside the photograph.")
    north, east = controls[:, 2:].T
    if np.any(np.abs(north) > height_m / 2) or np.any(np.abs(east) > width_m / 2):
        raise ValueError("Control coordinates must fit the map extent measured from its centre.")
    width = round(width_m * pixels_per_meter)
    height = round(height_m * pixels_per_meter)
    if not 64 <= min(width, height) or max(width, height) > 8192:
        raise ValueError("The rectified image dimensions must be between 64 and 8192 pixels.")
    destination = np.column_stack(((east / width_m + .5) * width - .5,
                                   (.5 - north / height_m) * height - .5))
    if (cv2.contourArea(cv2.convexHull(source.astype(np.float32))) < .04 * image.width * image.height
            or cv2.contourArea(cv2.convexHull(destination.astype(np.float32))) < .04 * width * height):
        raise ValueError("Spread surveyed controls across the image and the measured map area.")
    matrix, mask = cv2.findHomography(source, destination, cv2.USAC_MAGSAC, 3, maxIters=5000)
    if matrix is None or mask is None or not np.isfinite(matrix).all() or mask.sum() < 4:
        raise ValueError("Could not fit a flat-ground transform to the controls.")
    keep = mask.ravel().astype(bool)
    projected = cv2.perspectiveTransform(source[:, None, :], matrix).reshape(-1, 2)
    errors = np.linalg.norm((projected - destination) * [width_m / width, height_m / height], axis=1)
    if not np.isfinite(errors).all() or keep.mean() < .65:
        raise ValueError("The surveyed controls disagree. Check the map axes and pixel locations.")
    result = cv2.warpPerspective(np.asarray(image), matrix, (width, height))
    return Image.fromarray(result), {
        "controls_file": controls_path.name, "controls_used": int(keep.sum()), "controls_provided": len(controls),
        "fit_residual_median_m": float(np.median(errors[keep])),
    }


def prepare_map(image_file, output, *, width_m=None, height_m=None, gsd_m=None, controls=None,
                pixels_per_meter=80., origin=None):
    with Image.open(image_file) as source:
        image = source.convert("RGB")
    width_px, height_px = image.size
    if gsd_m is not None:
        if controls is not None:
            raise ValueError("Surveyed controls require a measured width and height.")
        width_m, height_m = width_px * gsd_m, height_px * gsd_m
    physical = (width_m, height_m, pixels_per_meter)
    if any(value is None or not math.isfinite(value) or value <= 0 for value in physical):
        raise ValueError("Enter positive measured map dimensions.")
    geographic_origin = None
    if origin is not None:
        latitude, longitude, altitude = origin
        if not (all(math.isfinite(value) for value in origin) and
                -90 <= latitude <= 90 and -180 <= longitude <= 180):
            raise ValueError("Invalid map-centre latitude, longitude or altitude.")
        geographic_origin = {"latitude_deg": latitude, "longitude_deg": longitude, "altitude_m": altitude}
    registration = None
    if controls:
        image, registration = rectify_flat_image(image, Path(controls), width_m, height_m, pixels_per_meter)
        width_px, height_px = image.size
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    image_path = output / "orthomosaic.png"
    image.save(image_path)
    spec = {
        "geometry": {"width_px": width_px, "height_px": height_px, "width_m": width_m,
                     "height_m": height_m, "origin": "center"},
        "image": image_path.as_posix(), "provenance": str(image_file), "simulation_scale_only": False,
        "ground_elevation_m": 0, "north_up_confirmed": True, "ekf_origin": geographic_origin,
    }
    if registration:
        spec["control_fit"] = registration
    map_path = output / "map.json"
    map_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return map_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path)
    scale = p.add_mutually_exclusive_group(required=True)
    scale.add_argument("--gsd-m",type=float,help="Surveyed map meters per pixel")
    scale.add_argument("--width-m",type=float,help="Surveyed east-west map extent")
    p.add_argument("--height-m",type=float)
    orientation = p.add_mutually_exclusive_group(required=True)
    orientation.add_argument("--north-up", action="store_true",
                             help="Confirm an existing orthophoto has east right and north up")
    orientation.add_argument("--controls", type=Path, help="Surveyed ties for a single flat-ground photo")
    p.add_argument("--pixels-per-meter", type=float, default=80., help="Output resolution for --controls")
    p.add_argument("--latitude",type=float,help="Map-center latitude, not image corner")
    p.add_argument("--longitude",type=float)
    p.add_argument("--altitude-msl",type=float,help="Map plane height above mean sea level")
    p.add_argument("--output",type=Path,default=Path("maps/field"))
    args = p.parse_args()
    origin = (args.latitude, args.longitude, args.altitude_msl)
    if all(value is None for value in origin):
        origin = None
    elif any(value is None for value in origin):
        p.error("Supply all of --latitude, --longitude, --altitude-msl or none.")
    try:
        result = prepare_map(args.image, args.output, width_m=args.width_m, height_m=args.height_m,
                             gsd_m=args.gsd_m, controls=args.controls, pixels_per_meter=args.pixels_per_meter,
                             origin=origin)
    except (OSError, TypeError, ValueError) as error:
        p.error(str(error))
    print(f"Prepared field map at {result}")


if __name__ == "__main__":
    main()
