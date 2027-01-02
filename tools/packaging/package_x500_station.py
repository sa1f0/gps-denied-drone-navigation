"""Build the X500 Station Windows app and the Pi files it installs over SSH.

Run with a python.org Python that has PySide6-Essentials, paramiko, opencv-python-headless,
numpy and pyinstaller. Anaconda's Python can't load the current Qt.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "output/x500_station_build"
NAME = "X500 Station"
PAGES = "https://github.com/sa1f0/gps-denied-drone-navigation/blob/main/docs"
PI = ("localnav/__init__.py", "localnav/mavlink.py", "localnav/x500_preflight.py", "localnav/x500_guided.py",
      "localnav/guided_camera.py", "localnav/companion.py", "localnav/dataset.py", "localnav/dataset_camera.py", "localnav/live_camera.py",
      "localnav/geometry.py", "localnav/field_replay.py", "localnav/field_registration.py", "localnav/feature_matching.py",
      "localnav/retrieval.py", "localnav/tiling.py", "localnav/flow_odometry.py", "localnav/ground_motion.py", "localnav/flow_inputs.py", "localnav/height_filter.py",
      "localnav/flow_pipeline.py", "localnav/flow_runtime.py", "localnav/flow_hold.py", "localnav/flow_mission.py",
      "localnav/flow_station.py", "localnav/flight_modes.py", "localnav/moving_things.py", "localnav/fast_math.py",
      "localnav/registration.py", "localnav/registration_verified.py", "localnav/slam_map.py", "localnav/slam_tracker.py", "localnav/slam_runtime.py", "localnav/station_map.py",
      "localnav/lens_calibration.py", "localnav/crosshair.py", "localnav/crosshair_search.py", "localnav/quick_check.py", "localnav/takeoff_debug.py", "localnav/guided_bench.py", "localnav/pixhawk_setup.py", "localnav/gimbal.py", "tools/pixhawk/stick_takeover.lua", "localnav/flight_report.py", "tools/station/flow_station_agent.py")


def payload():
    BUILD.mkdir(parents=True, exist_ok=True)
    path = BUILD / "STATION_PI.zip"
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        for name in PI:
            # A fixed date keeps the file identical when the code is, so the Pi reuses its copy.
            archive.writestr(ZipInfo(name, (2026, 1, 1, 0, 0, 0)), (ROOT / name).read_bytes())
    return path


def icon():
    from PIL import Image, ImageDraw
    image = Image.new("RGBA", (256, 256))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((8, 8, 248, 248), 54, fill="#141920", outline="#338ced", width=8)
    for x, y in ((74, 74), (182, 74), (74, 182), (182, 182)):
        draw.line((128, 128, x, y), fill="#e9eef3", width=14)
        draw.ellipse((x - 30, y - 30, x + 30, y + 30), outline="#338ced", width=11)
    draw.ellipse((104, 104, 152, 152), fill="#e7863b")
    path = BUILD / "station.ico"
    image.save(path, sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload-only", action="store_true", help="Only rebuild the Pi files, for running from source")
    parser.add_argument("--dist", default="dist", help="Folder for the app inside output/x500_station_build. Use another one while the app is open")
    args = parser.parse_args()
    package = payload()
    if args.payload_only:
        return print(package)
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--windowed", "--onedir", "--name", NAME,
        "--icon", str(icon()), "--paths", str(ROOT / "tools/station"), "--paths", str(ROOT), "--add-data", f"{package};.",
        "--add-data", f"{BUILD / 'station.ico'};.", "--exclude-module", "matplotlib", "--exclude-module", "tkinter",
        "--specpath", str(BUILD), "--distpath", str(BUILD / args.dist), "--workpath", str(BUILD / "work"),
        str(ROOT / "tools/station/x500_station.py")], check=True, cwd=ROOT)
    target = BUILD / args.dist / NAME
    guide = (ROOT / "docs/hardware/x500_station.md").read_text(encoding="utf-8")
    (target / "GUIDE.md").write_text(guide.replace("](../images/", f"]({PAGES}/images/".replace("/blob/", "/raw/")).replace("](../", f"]({PAGES}/")
                                    .replace("](tag_tiles.md)", f"]({PAGES}/hardware/tag_tiles.md)").replace("](stick_takeover.md)", f"]({PAGES}/hardware/stick_takeover.md)")
                                    .replace("](bench_test.md)", f"]({PAGES}/hardware/bench_test.md)"), encoding="utf-8")
    print(target / f"{NAME}.exe")
    laptop = BUILD / f"{NAME} for laptop"
    print(shutil.make_archive(str(laptop), "zip", BUILD / args.dist, NAME))


if __name__ == "__main__":
    main()
