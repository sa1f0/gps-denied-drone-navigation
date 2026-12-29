"""Build a portable source/assets archive; never package Windows Python binaries."""
import hashlib
import json
from pathlib import Path
import zipfile


def main():
    root = Path(__file__).resolve().parents[2]
    output = root/"output/deployment"
    output.mkdir(parents=True,exist_ok=True)
    files = []
    for directory in ("localnav","config","bin","deploy","weights/onnx","data/faiss_index","models","worlds","scripts","docs","tests"):
        files.extend(path for path in (root/directory).rglob("*") if path.is_file() and
                     "__pycache__" not in path.parts and path.name!="companion.json")
    tools = ("field/prepare_field_map.py","retrieval/build_local_index.py","camera/capture_camera.py","camera/calibrate_camera.py",
             "sim/generate_ground_texture.py","sim/prepare_world_assets.py",
             "sim/configure_camera.py","sim/vm_launch.py","sim/vm_stop.py","sim/cleanup_mavsdk.py","sim/vm_truth_recorder.py",
             "sim/summarize_sitl.py","sim/plot_sitl.py")
    files.extend(root/"tools"/name for name in tools)
    files.extend(root/name for name in ("README.md","pyproject.toml"))
    # Field maps may contain site data. Package them only when they exist locally.
    if (root/"maps").exists():
        files.extend(path for path in (root/"maps").rglob("*") if path.is_file())
    manifest = {path.relative_to(root).as_posix():hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(set(files))}
    archive = output/"localnav_companion.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for path in sorted(set(files)):
            z.write(path,"localnav/"+path.relative_to(root).as_posix())
        z.writestr("localnav/deploy/manifest.json",json.dumps(manifest,indent=2))
    print(archive)
    print(f"{len(manifest)} files, {archive.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
