"""Apply a camera profile to the simulated fixed-nadir sensor."""
import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=["pi_cam3", "oak_d"])
    args = p.parse_args()
    profile = json.loads(Path("config/cameras.json").read_text())[args.profile]
    path = Path("models/local_iris/model.sdf")
    tree = ET.parse(path)
    camera = tree.find(".//camera")
    camera.find("horizontal_fov").text = str(math.radians(profile["hfov_deg"]))
    camera.find("image/width").text = str(profile["width"])
    camera.find("image/height").text = str(profile["height"])
    tree.find(".//sensor/update_rate").text = str(profile["fps"])
    tree.write(path, encoding="unicode", xml_declaration=True)
    print("Configured", args.profile)


if __name__ == "__main__":
    main()
