"""Map an image once across a physically sized, collision-enabled Gazebo plane."""
import argparse
import json
from pathlib import Path
from PIL import Image


def generate(image, output, width_m=20., height_m=20., origin="center"):
    if min(width_m, height_m) <= 0 or origin not in ("center", "north_west"):
        raise ValueError("Invalid bounding box or origin")
    output.mkdir(parents=True, exist_ok=True)
    (output / "textures").mkdir(exist_ok=True)
    (output / "meshes").mkdir(exist_ok=True)
    im = Image.open(image).convert("RGB")
    im.save(output / "textures" / "ground.png")
    w, h = im.size
    # ENU world: X=east, Y=north, Z=up. UV v=1 corresponds to the image top.
    vertices = f"{-width_m/2} {-height_m/2} 0 {width_m/2} {-height_m/2} 0 {width_m/2} {height_m/2} 0 {-width_m/2} {height_m/2} 0"
    dae = f'''<?xml version="1.0"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
 <asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>
 <library_images><image id="ground-image"><init_from>../textures/ground.png</init_from></image></library_images>
 <library_effects><effect id="ground-effect"><profile_COMMON>
  <newparam sid="ground-surface"><surface type="2D"><init_from>ground-image</init_from></surface></newparam>
  <newparam sid="ground-sampler"><sampler2D><source>ground-surface</source></sampler2D></newparam>
  <technique sid="common"><lambert><diffuse><texture texture="ground-sampler" texcoord="UVSET0"/></diffuse></lambert></technique>
 </profile_COMMON></effect></library_effects>
 <library_materials><material id="ground-material"><instance_effect url="#ground-effect"/></material></library_materials>
 <library_geometries><geometry id="ground"><mesh>
  <source id="positions"><float_array id="positions-array" count="12">{vertices}</float_array><technique_common><accessor source="#positions-array" count="4" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
  <source id="uv"><float_array id="uv-array" count="8">0 0 1 0 1 1 0 1</float_array><technique_common><accessor source="#uv-array" count="4" stride="2"><param name="S" type="float"/><param name="T" type="float"/></accessor></technique_common></source>
  <vertices id="vertices"><input semantic="POSITION" source="#positions"/></vertices>
  <triangles count="2" material="ground"><input semantic="VERTEX" source="#vertices" offset="0"/><input semantic="TEXCOORD" source="#uv" offset="1" set="0"/><p>0 0 1 1 2 2 0 0 2 2 3 3</p></triangles>
 </mesh></geometry></library_geometries>
 <library_visual_scenes><visual_scene id="Scene"><node id="plane"><instance_geometry url="#ground"><bind_material><technique_common><instance_material symbol="ground" target="#ground-material"><bind_vertex_input semantic="UVSET0" input_semantic="TEXCOORD" input_set="0"/></instance_material></technique_common></bind_material></instance_geometry></node></visual_scene></library_visual_scenes><scene><instance_visual_scene url="#Scene"/></scene>
</COLLADA>'''
    (output / "meshes" / "ground.dae").write_text(dae, encoding="utf-8")
    # NW-origin geometry is shifted so the top-left corner is world (0,0).
    east, north = (0., 0.) if origin == "center" else (width_m/2, -height_m/2)
    albedo = (output / "textures" / "ground.png").resolve().as_posix()
    sdf = f'''<?xml version="1.0"?>
<sdf version="1.9"><model name="ground_textured"><static>true</static><pose>{east} {north} 0 0 0 0</pose><link name="ground">
 <collision name="collision"><pose>0 0 -0.05 0 0 0</pose><geometry><box><size>{width_m} {height_m} 0.1</size></box></geometry><surface><friction><ode><mu>1</mu><mu2>1</mu2></ode></friction></surface></collision>
 <visual name="ortho"><geometry><plane><normal>0 0 1</normal><size>{width_m} {height_m}</size></plane></geometry><cast_shadows>false</cast_shadows><material><ambient>0.2 0.2 0.2 1</ambient><diffuse>1 1 1 1</diffuse><pbr><metal><albedo_map>{albedo}</albedo_map><metalness>0</metalness><roughness>1</roughness></metal></pbr></material></visual>
</link></model></sdf>'''
    (output / "model.sdf").write_text(sdf, encoding="utf-8")
    (output / "model.config").write_text('<model><name>ground_textured</name><version>1.0</version><sdf version="1.9">model.sdf</sdf></model>')
    spec = {"geometry": {"width_px": w, "height_px": h, "width_m": width_m,
                         "height_m": height_m, "origin": origin},
            "image": "models/ground_textured/textures/ground.png", "ground_elevation_m": 0.,
            "provenance": str(image), "simulation_scale_only": True,
            "ekf_origin": {"latitude_deg": -35.363262, "longitude_deg": 149.165237, "altitude_m": 584.}}
    return spec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--width-m", type=float, default=20.)
    p.add_argument("--height-m", type=float, default=20.)
    p.add_argument("--origin", choices=["center", "north_west"], default="center")
    p.add_argument("--output", type=Path, default=Path("models/ground_textured"))
    p.add_argument("--map", type=Path, default=Path("config/map.json"))
    args = p.parse_args()
    spec = generate(args.image, args.output, args.width_m, args.height_m, args.origin)
    args.map.parent.mkdir(parents=True, exist_ok=True)
    args.map.write_text(json.dumps(spec, indent=2))
    print(f"Ground: {args.width_m} x {args.height_m} m, {spec['geometry']['width_px']} pixels wide")


if __name__ == "__main__":
    main()
