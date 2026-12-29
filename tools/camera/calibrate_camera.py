"""Pinhole checkerboard calibration at the actual capture size and fixed focus."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images",type=Path)
    p.add_argument("--columns",type=int,required=True,help="Internal corner columns")
    p.add_argument("--rows",type=int,required=True,help="Internal corner rows")
    p.add_argument("--square-m",type=float,required=True)
    p.add_argument("--output",type=Path,default=Path("calibration/camera.json"))
    args = p.parse_args()
    if min(args.columns,args.rows)<3 or args.square_m<=0:
        p.error("At least 3 x 3 internal corners and positive square size required")
    points = np.zeros((args.columns*args.rows,3),np.float32)
    points[:,:2] = np.mgrid[:args.columns,:args.rows].T.reshape(-1,2)*args.square_m
    objects,corners,accepted,shape = [],[],[],None
    for path in sorted(args.images.iterdir()):
        if path.suffix.lower() not in (".png",".jpg",".jpeg"):
            continue
        image = cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        size = (image.shape[1],image.shape[0])
        if shape is not None and size!=shape:
            p.error("All calibration frames must use the same capture mode")
        shape = size
        ok,found = cv2.findChessboardCornersSB(image,(args.columns,args.rows),cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            objects.append(points.copy())
            corners.append(found)
            accepted.append(path.name)
    if len(accepted)<10:
        p.error(f"Only {len(accepted)} usable views; capture at least 10 diverse, sharp target poses across the image")
    rms,K,D,rotations,translations = cv2.calibrateCamera(objects,corners,shape,None,None)
    errors = []
    for obj,observed,rotation,translation in zip(objects,corners,rotations,translations):
        projected,_ = cv2.projectPoints(obj,rotation,translation,K,D)
        errors.append(float(np.sqrt(np.mean(np.sum(np.square(projected-observed),axis=2)))))
    result = {"model":"pinhole","image_size":list(shape),"camera_matrix":K.tolist(),
        "distortion":D.ravel().tolist(),"rms_reprojection_px":float(rms),
        "per_view_rmse_px":dict(zip(accepted,errors)),"checkerboard_square_m":args.square_m,
        "validation":"Inspect reprojection residuals/coverage and rectified images; not an automatic flight approval"}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2))
    print(f"{len(accepted)} views, calibration RMS {rms:.3f} px; saved {args.output}")


if __name__ == "__main__":
    main()
