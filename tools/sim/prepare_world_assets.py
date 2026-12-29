"""Resolve the shared folder's texture path for the current Gazebo host."""
from pathlib import Path
import xml.etree.ElementTree as ET


def main():
    root = Path(__file__).resolve().parents[2]
    path = root / "models/ground_textured/model.sdf"
    tree = ET.parse(path)
    tree.find(".//albedo_map").text = (root / "models/ground_textured/textures/ground.png").as_posix()
    tree.write(path,encoding="unicode",xml_declaration=True)


if __name__ == "__main__":
    main()
