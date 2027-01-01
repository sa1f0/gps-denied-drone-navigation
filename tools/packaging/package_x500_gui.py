"""Package the Windows X500 GUI, Pi diagnostic payload and SITL evidence."""

import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.field.build_lab_review import build as build_reviewer

ROOT = Path(__file__).resolve().parents[2]
FIELD_KIT = ROOT / "output/archive/lab_2026-11-11_12/X500_LAB_KIT"
SCENARIOS = {
    "auto_loiter": "AUTO takeoff → LOITER",
    "guided_takeoff": "GUIDED takeoff → LAND",
    "guided_square": "GUIDED 2 × 2 m square",
    "guided_loiter": "GUIDED move → LOITER",
}


def write_results(folder, sources):
    reports = []
    performance_source = None
    for source in sources:
        report = json.loads(source.read_text(encoding="utf-8"))
        reports.append(report)
        if (source.parent / "performance.html").is_file():
            performance_source = source
        paths = source.parent / "SITL_FLIGHT_PATHS.png"
        if paths.is_file():
            shutil.copyfile(paths, folder / paths.name)
        for case in report["cases"]:
            if "camera_observation" in case:
                shutil.copyfile(source.parent / case["case"] / case["camera_observation"],
                                folder / "GAZEBO_LOITER_CAMERA.png")

    if performance_source is None:
        raise ValueError("Include a current simulation report with performance.html")
    performance = folder / "PERFORMANCE"
    performance.mkdir()
    for filename in ("performance.html", "summary.json"):
        shutil.copyfile(performance_source.parent / filename, performance / filename)
    for name in (*SCENARIOS, "camera_hold"):
        source_folder = performance_source.parent / name
        if not source_folder.is_dir():
            continue
        target_folder = performance / name
        target_folder.mkdir()
        for filename in ("result.json", "trajectory.csv", "loiter_camera.png", "preview.png"):
            if (source_folder / filename).is_file():
                shutil.copyfile(source_folder / filename, target_folder / filename)

    rows = []
    for report in reports:
        for case in report["cases"]:
            if case["case"] == "camera_hold":
                continue
            waypoints = case["waypoints"]
            waypoint = f'{max(p["horizontal_error_m"] for p in waypoints):.2f} m' if waypoints else "—"
            loiter = case.get("loiter")
            hold = f'{loiter["max_drift_m"]:.2f} m' if loiter else "—"
            height = case.get("takeoff", {}).get("height_m")
            achieved = f"{height:.2f} m" if height is not None else "—"
            outcome = "Yes" if case.get("landed_disarmed") else "Review"
            rows.append(f'| {report["engine"]} | {SCENARIOS[case["case"]]} | '
                        f'{case["target_altitude_m"]:.2f} m | {achieved} | {waypoint} | {hold} | {outcome} |')
    evidence = []
    if (folder / "GAZEBO_LOITER_CAMERA.png").exists():
        evidence += [
            "In Gazebo the GPS waypoint lies over a fixed mark at north 2 m, east 2 m. "
            "The saved nadir frame supports image centering review. "
            "[Saved Gazebo camera frame](GAZEBO_LOITER_CAMERA.png)",
            "",
        ]
    if (folder / "SITL_FLIGHT_PATHS.png").exists():
        evidence += ["[Gazebo flight paths and height traces](SITL_FLIGHT_PATHS.png)", ""]
    report_text = "\n".join([
        "# X500 SITL mode results · 12 November 2026",
        "",
        "The tests use ArduCopter 4.7.2 (fb773567), matching the Pixhawk DataFlash log, "
        "and reproduce its Quad X and primary EKF source settings. The simulator supplies GPS. "
        "Both dynamics models represent a generic quad.",
        "",
        "| Physics | Scenario | Target height | Takeoff truth | Max waypoint error | 6 s Loiter drift | Landed and disarmed |",
        "|---|---|---:|---:|---:|---:|---|",
        *rows,
        "",
        "Height and horizontal distances are relative to the simulated launch position and use "
        "simulator truth. Loiter drift is the maximum displacement from the start of the six-second hold.",
        "",
        "[Performance report, camera-only trials and raw traces](PERFORMANCE/performance.html)",
        "",
        *evidence,
        "[ArduPilot Guided commands](https://ardupilot.org/dev/docs/copter-commands-in-guided-mode.html) · "
        "[ArduPilot Loiter](https://ardupilot.org/copter/docs/loiter-mode.html)",
        "",
    ])
    (folder / "SITL_RESULTS.md").write_text(report_text, encoding="utf-8")
    (folder / "SITL_RESULTS.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")


def package(target, results):
    with TemporaryDirectory() as directory:
        folder = Path(directory)
        for filename in ("PRINT_CALIBRATION_BOARD.html", "RUN_LOG.txt"):
            shutil.copyfile(FIELD_KIT / filename, folder / filename)
        shutil.copyfile(ROOT / "docs/hardware/x500_gui_start.html", folder / "START_HERE.html")
        shutil.copyfile(ROOT / "tools/station/x500_lab_gui.ps1", folder / "X500_LAB_GUI.ps1")
        build_reviewer(folder / "REVIEW_RECORDING.html")
        (folder / "SITL_PROJECT.txt").write_text(str(ROOT) + "\n", encoding="utf-8")
        (folder / "OPEN_X500_GUI.cmd").write_bytes(
            b'@echo off\r\nstart "" powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -STA -WindowStyle Hidden '
            b'-File "%~dp0X500_LAB_GUI.ps1"\r\n'
        )
        copy = (FIELD_KIT / "COPY_RESULTS_TO_LAPTOP.cmd").read_bytes()
        original = rb"^output/(datasets|lab_focus)/[0-9]{8}_[0-9]{6}_[0-9]{6}$"
        extended = rb"^output/(datasets|lab_focus|lab_camera|preflight|guided)/[0-9]{8}_[0-9]{6}_[0-9]{6}$"
        extended += rb"|^output/hardware/[0-9]{8}T[0-9]{6}_[0-9]{6}Z_(doctor|barometer)$"
        if copy.count(original) != 1:
            raise ValueError("Session selector in the field kit changed")
        (folder / "COPY_RESULTS_TO_LAPTOP.cmd").write_bytes(copy.replace(original, extended))
        with ZipFile(folder / "PI_TOOLS.zip", "w", ZIP_DEFLATED) as payload:
            payload.write(ROOT / "tools/pi/lab_assistant.py", "tools/x500_gui_menu.py")
            payload.write(ROOT / "localnav/x500_preflight.py", "localnav/x500_preflight.py")
            payload.write(ROOT / "localnav/x500_guided.py", "localnav/x500_guided.py")
            payload.write(ROOT / "localnav/guided_camera.py", "localnav/guided_camera.py")
        write_results(folder, results)

        temporary = target.with_suffix(".partial.zip")
        with ZipFile(temporary, "w", ZIP_DEFLATED) as archive:
            for file in sorted(folder.rglob("*")):
                if file.is_file():
                    archive.write(file, f"X500_LAB_GUI/{file.relative_to(folder).as_posix()}")
        with ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise RuntimeError("Could not verify the lab GUI ZIP")
        temporary.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+", help="SITL summary.json files, newest report last")
    parser.add_argument("--target", type=Path, default=Path.home() / "Desktop/X500_LAB_GUI_CAMPUS_CAMERA.zip")
    args = parser.parse_args()
    package(args.target, args.results)
    print(f"{args.target.resolve()} · {args.target.stat().st_size:,} bytes")
