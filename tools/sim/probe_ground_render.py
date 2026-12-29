"""Inspect the real Gazebo texture from a fixed 5 m nadir test camera."""
import copy
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["GZ_PARTITION"] = "localnav_calibration"
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import cv2
from localnav.camera import Camera


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--primitive",action="store_true")
    args = p.parse_args()
    tree = ET.parse("worlds/local_test_zone.sdf")
    world = tree.find("world")
    if args.primitive:
        for include in list(world.findall("include")):
            if include.find("uri").text == "model://ground_textured":
                world.remove(include)
        ground = copy.deepcopy(ET.parse("models/ground_textured/model.sdf").find("model"))
        visual = ground.find(".//visual")
        geometry = visual.find("geometry")
        geometry.clear()
        plane = ET.SubElement(geometry,"plane")
        ET.SubElement(plane,"normal").text = "0 0 1"
        ET.SubElement(plane,"size").text = "20 20"
        material = ET.SubElement(visual,"material")
        ET.SubElement(material,"ambient").text = "0.2 0.2 0.2 1"
        ET.SubElement(material,"diffuse").text = "1 1 1 1"
        pbr = ET.SubElement(material,"pbr")
        metal = ET.SubElement(pbr,"metal")
        ET.SubElement(metal,"albedo_map").text = str(Path("models/ground_textured/textures/ground.png").resolve())
        ET.SubElement(metal,"metalness").text = "0"
        ET.SubElement(metal,"roughness").text = "1"
        world.append(ground)
    for include in list(world.findall("include")):
        if include.find("uri").text == "model://local_iris":
            world.remove(include)
    model = ET.SubElement(world,"model",name="render_probe")
    ET.SubElement(model,"static").text = "true"
    ET.SubElement(model,"pose").text = "0 0 5 0 0 1.57079632679"
    link = copy.deepcopy(ET.parse("models/local_iris/model.sdf").find(".//link"))
    link.find("pose").attrib.clear()
    link.find("pose").text = "0 0 0 0 1.57079632679 0"
    model.append(link)
    tree.write("output/render_probe.sdf",encoding="unicode")
    with Path("output/render_probe.log").open("w") as log:
        child = subprocess.Popen(["gz","sim","-s","-r","output/render_probe.sdf"],
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    camera = Camera(json.loads(Path("config/cameras.json").read_text())["pi_cam3"])
    try:
        end = time.monotonic()+15
        frame = None
        while time.monotonic()<end:
            frame = camera.read_latest()
            if frame and frame.sequence>20:
                break
            time.sleep(.05)
        if not frame:
            raise RuntimeError("No camera frame")
        cv2.imwrite("output/ground_render_5m.png",frame.image)
        print({"stddev":float(frame.image.std()),"sequence":frame.sequence})
        if frame.image.std()<5:
            raise RuntimeError("Rendered ground texture is uniform or missing")
    finally:
        camera.close()
        os.killpg(child.pid,signal.SIGTERM)
        child.wait(timeout=10)


if __name__ == "__main__":
    main()
