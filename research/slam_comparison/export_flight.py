"""Write the passes of a recorded flight as 640 x 360 grey photos without lens distortion, for any SLAM program."""
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from localnav.dataset import camera_arm_timestamp


def main(session, truth, camera, output):
    session, truth, output = Path(session), Path(truth), Path(output)
    began = json.loads((session / "session.json").read_text(encoding="utf-8-sig"))["host_start_monotonic_ns"]
    lens = json.loads(Path(camera).read_text(encoding="utf-8"))
    matrix, distortion = np.array(lens["camera_matrix"]), np.array(lens["distortion"])
    frames, maps = [], None
    for line in (session / "frames.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            frame = json.loads(line)
        except ValueError:          # The last line can be cut off when the recorder is stopped.
            continue
        frames.append(((camera_arm_timestamp(frame) - began) / 1e9, frame["image"]))
    for positions in sorted(truth.glob("*/positions.csv")):
        with positions.open(encoding="utf-8") as file:
            times = [float(row["seconds"]) for row in csv.DictReader(file)]
        folder, rows = output / positions.parent.name, []
        (folder / "rgb").mkdir(parents=True)
        for seconds, name in frames:
            if times[0] <= seconds <= times[-1]:
                image = cv2.imread(str(session / name), cv2.IMREAD_GRAYSCALE)
                if maps is None:
                    maps = cv2.initUndistortRectifyMap(matrix, distortion, None, matrix, image.shape[::-1], cv2.CV_16SC2)
                image = cv2.resize(cv2.remap(image, *maps, cv2.INTER_LINEAR), (640, 360), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(folder / f"rgb/{seconds:.6f}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 97])
                rows.append(f"{seconds:.6f} rgb/{seconds:.6f}.jpg\n")
        (folder / "rgb.txt").write_text("".join(rows), newline="\n")
        print(folder, len(rows), "photos")


if __name__ == "__main__":
    main(*sys.argv[1:])
