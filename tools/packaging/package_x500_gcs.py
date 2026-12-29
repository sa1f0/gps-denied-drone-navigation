"""Build the portable Windows Ground Station and its Pi/VM payloads."""

import argparse
from html import escape
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.field.build_lab_review import build as build_reviewer

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "output/x500_gcs_build"
NAME = "X500 Ground Station"
COMMON = (
    "localnav/__init__.py", "localnav/mavlink.py", "localnav/x500_preflight.py", "localnav/x500_guided.py",
    "localnav/guided_bench.py", "localnav/guided_camera.py", "localnav/companion.py", "localnav/yaw_capture.py",
    "localnav/dataset.py", "localnav/dataset_camera.py",
)
PI = (*COMMON, "tools/station/x500_gcs_agent.py", "tools/pi/lab_assistant.py", "tools/pi/record_flight_dataset.py",
      "tools/pi/check_camera_sharpness.py", "tools/pi/capture_pi_dataset.py", "localnav/dataset_preview.py")
SIM = (
    *COMMON, "localnav/camera.py", "scripts/run_x500_sitl.py", "scripts/x500_sitl_report.py",
    "scripts/x500_sim_visuals.py", "scripts/x500_camera_hover.py", "tools/sim/vm_bridge.py",
    "worlds/x500_mode_lab.sdf", "models/local_iris/model.sdf", "models/local_iris/model.config",
    "config/cameras.json",
)
REPLAY_LABELS = {"campus_line": "GUIDED out and back", "campus_square": "GUIDED 2 × 2 m square",
                 "campus_takeoff": "GUIDED takeoff and land", "guided_bench": "GUIDED props-off bench check"}


def files_zip(target, names, *, tools_package=False):
    with ZipFile(target, "w", ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(ROOT / name, name)
        if tools_package:
            archive.writestr("tools/__init__.py", "")


def prepare(assets, replays):
    assets.mkdir(parents=True, exist_ok=True)
    files_zip(assets / "PI_TOOLS.zip", PI, tools_package=True)
    files_zip(BUILD / "SITL_WORKSPACE.zip", SIM)
    shutil.copyfile(ROOT / "docs/hardware/x500_gcs_start.html", assets / "START_HERE.html")
    shutil.copyfile(ROOT / "docs/hardware/open_field_plan.md", assets / "X500_OPEN_FIELD_PLAN.md")
    build_reviewer(assets / "REVIEW_RECORDING.html")
    (assets / "SHARED_PROJECT.txt").write_text(str(ROOT) + "\n", encoding="utf-8")
    verified = assets / "VERIFIED_SITL"
    verified.mkdir(exist_ok=True)
    cards = []
    for source in replays:
        for name in ("replay.html", "result.json", "in_flight_views.jpg", "trajectory.csv"):
            item = source / name
            if item.is_file():
                target = verified / source.name
                target.mkdir(exist_ok=True)
                shutil.copyfile(item, target / name)
        if (source / "views").is_dir():
            shutil.copytree(source / "views", verified / source.name / "views", dirs_exist_ok=True)
        result_file = source / "result.json"
        if not result_file.is_file():
            continue
        info = json.loads(result_file.read_text(encoding="utf-8"))
        name = escape(source.name, quote=True)
        title = escape(REPLAY_LABELS.get(source.name, source.name))
        passed = "Passed" if info.get("passed") else "Needs review"
        replay = f'<p><a href="{name}/replay.html">Watch both cameras</a></p>' if (source / "replay.html").is_file() else ""
        image = (f'<img src="{name}/in_flight_views.jpg" alt="Ground and downward Gazebo camera views">'
                 if (source / "in_flight_views.jpg").is_file() else "")
        extra = ""
        if tilt := (info.get("gazebo_views") or {}).get("peak_abs_roll_or_pitch_in_air_deg"):
            extra = f" · {tilt:.1f}° maximum sampled absolute roll or pitch while airborne"
        elif source.name == "guided_bench" and info.get("passed"):
            extra = " · Normal arm, motor output, and disarm observed in built-in Quad X SITL"
        cards.append(f'<section><h2>{title}</h2><p>{passed}{extra}</p>{image}{replay}'
                     f'<a href="{name}/result.json">Result JSON</a></section>')
    (verified / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        '<title>Verified X500 SITL runs</title><style>body{margin:auto;max-width:900px;padding:20px;'
        'font:16px system-ui;color:#1a3748;background:#edf3f7}section{background:white;border-radius:8px;'
        'padding:12px 16px;margin-bottom:12px}img{width:100%;display:block;border-radius:4px}h2{font-size:1.15rem}'
        'a{color:#075a80}</style><h1>Verified X500 SITL runs</h1>' + "".join(cards) + '</html>', encoding="utf-8")


def run(target, replays):
    prepare(BUILD / "assets", replays)
    assets = BUILD / "assets"
    # The Windows replay uses HTML reports and ONNX Runtime inference.
    command = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--windowed", "--onedir",
               "--exclude-module", "matplotlib", "--exclude-module", "torch",
               "--exclude-module", "onnx", "--name", NAME, "--paths", str(ROOT), "--paths", str(ROOT / "tools/station"),
               "--specpath", str(BUILD), "--distpath", str(BUILD / "dist"),
               "--workpath", str(BUILD / "work")]
    for path in sorted(assets.iterdir()):
        command += ["--add-data", f"{path}:{path.name if path.is_dir() else '.'}"]
    subprocess.run([*command, str(ROOT / "tools/station/x500_ground_station.py")], check=True, cwd=ROOT)
    app = BUILD / "dist" / NAME
    shutil.copyfile(BUILD / "SITL_WORKSPACE.zip", app / "SITL_WORKSPACE.zip")
    shutil.copyfile(assets / "START_HERE.html", app / "START_HERE.html")
    shutil.copyfile(assets / "X500_OPEN_FIELD_PLAN.md", app / "X500_OPEN_FIELD_PLAN.md")
    partial = target.with_suffix(".partial.zip")
    with ZipFile(partial, "w", ZIP_DEFLATED, compresslevel=4) as archive:
        for file in sorted(app.rglob("*")):
            if file.is_file():
                archive.write(file, (Path(NAME) / file.relative_to(app)).as_posix())
    with ZipFile(partial) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Portable archive did not pass its integrity check.")
    partial.replace(target)
    print(f"{target.resolve()} · {target.stat().st_size:,} bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path,
                        default=Path.home() / "Desktop/X500_GROUND_STATION_Windows_x64.zip")
    parser.add_argument("--replay", type=Path, action="append", default=[])
    args = parser.parse_args()
    run(args.target, args.replay)
