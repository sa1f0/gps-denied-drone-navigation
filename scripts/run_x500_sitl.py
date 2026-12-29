"""Run ArduCopter SITL flight checks and a separate image-only camera simulation."""

import argparse
import asyncio
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from localnav.mavlink import Link, position_target
from localnav.x500_preflight import (
    FIRMWARE, FIRMWARE_COMMIT, X500_EKF, firmware_commit, firmware_version,
    observation_ready, observe, read_parameters, snapshot,
)
from x500_sitl_report import write_report
from localnav.x500_guided import Flight, FIELDS, route_offsets, stable_preflight
from localnav.guided_bench import pulse

CASES = ("auto_loiter", "guided_takeoff", "guided_square", "guided_loiter")
GUIDED_CASES = ("campus_takeoff", "campus_square", "campus_line", "guided_bench")
CAMERA_CASE = "camera_hold"
MODE_NAMES = {3: "AUTO", 4: "GUIDED", 5: "LOITER", 9: "LAND"}
LATITUDE, LONGITUDE, ASL, YAW = -35.363262, 149.165237, 584, 0
UDP_PORT = 14557
SIMULATED_RC_PORT = 15557
SITL_PARAMS = {
    **X500_EKF, "GPS1_TYPE": 1, "GPS2_TYPE": 0, "VISO_TYPE": 0,
    "ARMING_SKIPCHK": 0, "AUTO_OPTIONS": 0, "WP_SPD": 1,
    "WP_SPD_UP": 1, "WP_SPD_DN": 0.7, "FS_THR_ENABLE": 1,
}


def firmware_binary(directory):
    cache = ROOT / "output" / "x500_sitl" / "cache" / f"arducopter-{FIRMWARE}"
    if not cache.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache.parent) as download:
            package = Path(download) / "arducopter"
            urlretrieve(f"https://firmware.ardupilot.org/Copter/stable-{FIRMWARE}/sitl/arducopter", package)
            package.replace(cache)
    binary = directory / "arducopter"
    shutil.copyfile(cache, binary)
    binary.chmod(0o700)
    return binary


def stop_child(child):
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def stock_parameters(name):
    path = ROOT / "output" / "x500_sitl" / "cache" / name
    if not path.is_file():
        urlretrieve(f"https://raw.githubusercontent.com/ArduPilot/ardupilot/Copter-{FIRMWARE}"
                    f"/Tools/autotest/default_params/{name}", path)
    return path


def start_simulator(binary, directory, logs, stack, engine):
    defaults = directory / "x500-simulation.parm"
    parameters = SITL_PARAMS.copy()
    default_files = [stock_parameters("copter.parm")]
    model, instance = "x", "-I3"
    if engine == "gazebo":
        plugin_root = Path.home() / "ardupilot_gazebo"
        if not (plugin_root / "build" / "libArduPilotPlugin.so").exists() or not shutil.which("gz"):
            raise RuntimeError("Use the existing VM with Gazebo and ardupilot_gazebo installed")
        default_files.append(stock_parameters("gazebo-iris.parm"))
        parameters.update(PLND_ENABLED=0, RNGFND1_TYPE=0)
        os.environ["GZ_PARTITION"] = f"x500_lab_{os.getpid()}_{directory.name}"
        gazebo_env = {
            **os.environ, "LIBGL_ALWAYS_SOFTWARE": "1",
            "GZ_SIM_RESOURCE_PATH": f"{ROOT / 'models'}:{plugin_root / 'models'}:{plugin_root / 'worlds'}",
            "GZ_SIM_SYSTEM_PLUGIN_PATH": str(plugin_root / "build"),
        }
        gazebo_log = stack.enter_context((logs / "gazebo.log").open("w", encoding="utf-8"))
        gazebo = subprocess.Popen(["gz", "sim", "-r", "-s", "-v2", str(ROOT / "worlds/x500_mode_lab.sdf")],
                                  cwd=directory, env=gazebo_env, stdout=gazebo_log,
                                  stderr=subprocess.STDOUT, start_new_session=True)
        stack.callback(stop_child, gazebo)
        # Wait for the world to advertise its sensors before JSON SITL starts
        # the lockstep exchange with the physics plugin.
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            if gazebo.poll() is not None:
                raise RuntimeError("Gazebo exited during startup. See gazebo.log")
            try:
                topics = subprocess.run(["gz", "topic", "-l"], env=gazebo_env,
                                        capture_output=True, text=True, timeout=4, check=True).stdout
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                topics = ""
            if {"/localnav/camera", "/localnav/observer"}.issubset(topics.splitlines()):
                break
            time.sleep(0.4)
        else:
            raise RuntimeError("Gazebo did not advertise the nadir camera. See gazebo.log")
        model, instance = "JSON", "-I0"
    defaults.write_text("".join(f"{name} {value}\n" for name, value in parameters.items()), encoding="ascii")
    default_files.append(defaults)
    logfile = stack.enter_context((logs / "arducopter.log").open("w", encoding="utf-8"))
    child = subprocess.Popen(
        [str(binary), "--model", model, "--speedup", "1", instance,
         "--rc-in-port", str(SIMULATED_RC_PORT),
         f"--serial0=udpclient:127.0.0.1:{UDP_PORT}",
         f"--home={LATITUDE},{LONGITUDE},{ASL},{YAW}", "--defaults", ",".join(map(str, default_files))],
        cwd=directory, stdout=logfile, stderr=subprocess.STDOUT, start_new_session=True,
    )
    stack.callback(stop_child, child)
    return child


def truth_position(sample):
    return sample["lat_int"] / 1e7, sample["lon_int"] / 1e7, sample["alt"]


def truth_offset(position, origin):
    latitude, longitude, alt = position
    lat0, lon0, alt0 = origin
    north = math.radians(latitude - lat0) * 6378137
    east = math.radians(longitude - lon0) * 6378137 * math.cos(math.radians(lat0))
    return north, east, alt - alt0


def takeoff_metrics(result, trajectory):
    requested = result.get("takeoff_command_elapsed_s")
    if requested is None:
        return None
    with trajectory.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in csv.DictReader(stream) if float(row["elapsed_s"]) >= requested]
    takeoff = [row for row in rows if row["phase"] in ("takeoff request", "AUTO", "takeoff height")
               and row["height_m"]]
    liftoff = next((float(row["elapsed_s"]) - requested for row in takeoff
                    if float(row["height_m"]) >= 0.20), None)
    height_error = [abs(float(row["height_m"]) - float(row["relative_altitude_m"]))
                    for row in takeoff if row["relative_altitude_m"]]
    throttle = [float(row["fc_throttle_pct"]) for row in takeoff if row["fc_throttle_pct"]]
    settled = result.get("takeoff")
    return {"liftoff_delay_s": liftoff, "settled_delay_s": settled["elapsed_s"] - requested if settled else None,
            "max_estimate_disagreement_m": max(height_error, default=None),
            "max_hud_throttle_pct": max(throttle, default=None),
            "peak_takeoff_height_m": max((float(row["height_m"]) for row in takeoff), default=None)}


async def upload_takeoff_mission(link, altitude):
    from mavsdk.mission_raw import MissionItem

    # ArduCopter stores item zero as home. The remaining items exercise AUTO.
    commands = [(16, 0), (22, altitude), (17, altitude)]
    items = [MissionItem(
        seq=index, frame=6, command=command, current=int(index == 0), autocontinue=1,
        param1=0.0, param2=0.0, param3=0.0, param4=0.0,
        x=round(LATITUDE * 1e7), y=round(LONGITUDE * 1e7), z=height, mission_type=0,
    ) for index, (command, height) in enumerate(commands)]
    await asyncio.wait_for(link.system.mission_raw.upload_mission(items), 15)


async def run_case(case, altitude, binary, workspace, folder, engine, distance=2.0):
    folder.mkdir()
    directory = workspace / case
    directory.mkdir()
    result = {"case": case, "passed": False, "target_altitude_m": altitude,
              "mode_transitions": [], "waypoints": [], "landed_disarmed": False}
    started = time.monotonic()
    origin = None
    link = Link(server_port=50057)
    armed = False
    radio_task = None
    throttle_pwm = 1000
    visuals = None
    video_task = None

    with ExitStack() as stack:
        output = stack.enter_context((folder / "trajectory.csv").open("w", newline="", encoding="utf-8"))
        columns = ["elapsed_s", "phase", "mode", "armed", "north_m", "east_m", "height_m",
                   "ekf_north_m", "ekf_east_m", "relative_altitude_m", "rc_throttle_pwm_us", "fc_throttle_pct"]
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        try:
            child = start_simulator(binary, directory, folder, stack, engine)
            camera = None
            if engine == "gazebo":
                from x500_sim_visuals import GazeboViews
                visuals = GazeboViews(folder, link)
                camera = visuals.down if case == "guided_loiter" else None
                video_task = asyncio.create_task(visuals.record())

            async def simulate_radio():
                # ArduPilot's SITL RC input socket. This never sends MAVLink RC overrides.
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as radio:
                    while True:
                        frame = struct.pack("<16H", 1500, 1500, throttle_pwm, 1500, *([1000] * 12))
                        radio.sendto(frame, ("127.0.0.1", SIMULATED_RC_PORT))
                        await asyncio.sleep(0.05)

            radio_task = asyncio.create_task(simulate_radio())

            def capture(phase):
                if child.poll() is not None:
                    raise RuntimeError(f"ArduCopter exited ({child.returncode}). See arducopter.log")
                heartbeat = link.fresh("HEARTBEAT", 2.5) or {}
                truth = link.fresh("SIM_STATE", 0.7)
                position = link.fresh("LOCAL_POSITION_NED", 0.7)
                altitude_msg = link.fresh("GLOBAL_POSITION_INT", 0.7)
                radio = link.fresh("RC_CHANNELS", 0.7) or {}
                hud = link.fresh("VFR_HUD", 0.7) or {}
                offsets = truth_offset(truth_position(truth), origin) if truth and origin else None
                mode = heartbeat.get("custom_mode")
                row = {
                    "elapsed_s": round(time.monotonic() - started, 3), "phase": phase,
                    "mode": mode, "armed": bool(heartbeat["base_mode"] & 128) if heartbeat else None,
                    "north_m": offsets[0] if offsets else None, "east_m": offsets[1] if offsets else None,
                    "height_m": offsets[2] if offsets else None,
                    "ekf_north_m": position["x"] if position else None,
                    "ekf_east_m": position["y"] if position else None,
                    "relative_altitude_m": altitude_msg["relative_alt"] / 1000 if altitude_msg else None,
                    "rc_throttle_pwm_us": radio.get("chan3_raw"), "fc_throttle_pct": hud.get("throttle"),
                }
                writer.writerow(row)
                return row

            async def wait(phase, condition, timeout, stable=0):
                deadline = time.monotonic() + timeout
                since = None
                while time.monotonic() < deadline:
                    row = capture(phase)
                    if condition(row):
                        since = since if since is not None else time.monotonic()
                        if time.monotonic() - since >= stable:
                            return row
                    else:
                        since = None
                    await asyncio.sleep(0.10)
                raise RuntimeError(f"Timed out waiting for {phase}. Last sample {row}")

            async def mode(number):
                await link.command(176, [1, number, 0, 0, 0, 0, 0])
                await wait(MODE_NAMES[number], lambda r: r["mode"] == number, 8)
                result["mode_transitions"].append(MODE_NAMES[number])
                print(f"{case}: {MODE_NAMES[number]} confirmed", flush=True)

            print(f"Starting {case} at {altitude:.2f} m", flush=True)
            try:
                await link.connect(f"udpin://127.0.0.1:{UDP_PORT}", request_streams=False)
            except asyncio.TimeoutError as error:
                raise RuntimeError("SITL MAVLink connection timed out. See arducopter.log") from error
            await observe(link, streams=((1, 2), (24, 4), (29, 5), (30, 8), (32, 10), (33, 10), (36, 12),
                                         (65, 5), (74, 5), (108, 10), (193, 5), (242, 1), (245, 4)))
            await wait("firmware", lambda _: "AUTOPILOT_VERSION" in link.latest, 5)
            version_fields = link.latest["AUTOPILOT_VERSION"][1]
            result["firmware"] = firmware_version(version_fields)
            result["firmware_commit"] = firmware_commit(version_fields)
            if (result["firmware"], result["firmware_commit"]) != (FIRMWARE, FIRMWARE_COMMIT):
                raise RuntimeError(f"Unexpected SITL firmware {result['firmware']} ({result['firmware_commit']})")
            parameters = await read_parameters(link, (*X500_EKF, "GPS1_TYPE", "GPS_HDOP_GOOD", "ARMING_SKIPCHK"))
            expected = {**X500_EKF, "GPS1_TYPE": 1, "ARMING_SKIPCHK": 0}
            result["parameters"] = parameters
            if any(parameters[key] != value for key, value in expected.items()):
                raise RuntimeError(f"Simulator parameter readback differs from expected: {parameters}")
            def ready(_):
                result["preflight"] = snapshot(link, parameters)
                return observation_ready(result["preflight"]) and link.fresh("SIM_STATE", 0.7) is not None

            await wait("GPS and EKF readiness", ready, 65, stable=3)
            origin = truth_position(link.fresh("SIM_STATE", 0.7))
            position = link.fresh("LOCAL_POSITION_NED", 0.7)
            start_n, start_e, target_d = position["x"], position["y"], position["z"] - altitude

            if case == "auto_loiter":
                await upload_takeoff_mission(link, altitude)
            await mode(4)
            if case in GUIDED_CASES:
                baseline = await stable_preflight(link, parameters)
                result["ground_reference"] = baseline
                if case == "guided_bench":
                    result.update(normal_arm_confirmed=False, motor_command_accepted=False, disarm_confirmed=False)
                    await pulse(link, parameters, 1, result)
                    result["landed_disarmed"] = result["disarm_confirmed"]
                    if not result.get("observed_peak_outputs_us"):
                        raise RuntimeError("Motor test acknowledged without motor output telemetry")
                else:
                    result["legs"] = []
                    raw = stack.enter_context((folder / "flight_telemetry.csv").open("w", newline="", encoding="utf-8"))
                    flight_writer = csv.DictWriter(raw, fieldnames=FIELDS)
                    flight_writer.writeheader()
                    flight = Flight(link, parameters, flight_writer, result)
                    result["takeoff_command_elapsed_s"] = capture("takeoff request")["elapsed_s"]
                    yaw, down = await flight.arm_and_takeoff(altitude, baseline)
                    result["takeoff"] = await wait("takeoff height", lambda r: r["height_m"] is not None
                                                   and abs(r["height_m"] - altitude) <= 0.35, 8)
                    pattern = case.removeprefix("campus_")
                    start = (0.0, 0.0)
                    if pattern != "takeoff":
                        for number, end in enumerate(route_offsets(pattern, distance, yaw), 1):
                            await flight.fly_leg(number, start, end, yaw, down, altitude)
                            point = capture(f"verified endpoint {number}")
                            if point["north_m"] is None:
                                raise RuntimeError("SITL ground truth missing after leg")
                            point["target_ne_m"] = end
                            point["horizontal_error_m"] = math.dist((point["north_m"], point["east_m"]), end)
                            result["waypoints"].append(point)
                            if point["horizontal_error_m"] > 0.65:
                                raise RuntimeError("Ground-truth endpoint outside the simulator tolerance")
                            start = end
                    await flight.land()
                    result["landed_disarmed"] = result.get("landed_and_disarmed", False)
                result["passed"] = True
                return result
            await link.command(400, [1, 0, 0, 0, 0, 0, 0])
            armed = True
            await wait("armed", lambda r: r["armed"] is True, 8)
            result["takeoff_command_elapsed_s"] = capture("takeoff request")["elapsed_s"]
            if case == "auto_loiter":
                await link.command(300)
                await wait("AUTO", lambda r: r["mode"] == 3, 8)
                result["mode_transitions"].append("AUTO")
                print(f"{case}: AUTO confirmed", flush=True)
            else:
                await link.command(22, [0, 0, 0, 0, 0, 0, altitude])
            takeoff_mode = 3 if case == "auto_loiter" else 4
            takeoff = await wait("takeoff height",
                lambda r: r["mode"] == takeoff_mode and r["armed"] is True
                and r["height_m"] is not None and abs(r["height_m"] - altitude) <= 0.35
                and r["relative_altitude_m"] is not None and abs(r["relative_altitude_m"] - altitude) <= 0.35,
                35, stable=1.5)
            result["takeoff"] = takeoff
            print(f"{case}: takeoff reached {takeoff['height_m']:.2f} m simulator truth", flush=True)

            if case in ("guided_square", "guided_loiter"):
                points = ((2, 0), (2, 2), (0, 2), (0, 0)) if case == "guided_square" else ((2, 2),)
                for north, east in points:
                    await link.send("SET_POSITION_TARGET_LOCAL_NED",
                                    position_target(start_n + north, start_e + east, target_d))
                    point = await wait(
                        f"waypoint {north},{east}",
                        lambda r: r["mode"] == 4 and r["height_m"] is not None
                        and math.hypot(r["north_m"] - north, r["east_m"] - east) <= 0.45
                        and abs(r["height_m"] - altitude) <= 0.35,
                        30, stable=1.5,
                    )
                    point["target_ne_m"] = [north, east]
                    point["horizontal_error_m"] = math.hypot(point["north_m"] - north, point["east_m"] - east)
                    result["waypoints"].append(point)
                    print(f"{case}: reached ({north}, {east}) m, error {point['horizontal_error_m']:.2f} m",
                          flush=True)

            if case in ("auto_loiter", "guided_loiter"):
                throttle_pwm = 1500
                await wait("simulated neutral throttle",
                           lambda _: (link.fresh("RC_CHANNELS") or {}).get("chan3_raw") == 1500, 5)
                await mode(5)
                initial = await wait("Loiter entry", lambda r: r["height_m"] is not None, 5)
                drift, height_error, waypoint_error = [], [], []

                def loiter_sample(row):
                    if row["mode"] != 5 or row["height_m"] is None or row["armed"] is not True:
                        raise RuntimeError("Lost LOITER, arm state, or simulator truth during hold")
                    drift.append(math.hypot(row["north_m"] - initial["north_m"],
                                            row["east_m"] - initial["east_m"]))
                    height_error.append(abs(row["height_m"] - altitude))
                    if result["waypoints"]:
                        target_n, target_e = result["waypoints"][-1]["target_ne_m"]
                        waypoint_error.append(math.hypot(row["north_m"] - target_n, row["east_m"] - target_e))
                    return True

                await wait("six-second Loiter", loiter_sample, 9, stable=6)
                result["loiter"] = {"seconds": 6, "samples": len(drift), "max_drift_m": max(drift),
                                    "max_altitude_error_m": max(height_error),
                                    "max_target_error_m": max(waypoint_error, default=None)}
                if max(drift) > 0.45 or max(height_error) > 0.35:
                    raise RuntimeError(f"Loiter exceeded the simulated hold bounds: {result['loiter']}")
                print(f"{case}: held LOITER, drift {max(drift):.2f} m", flush=True)
                if camera:
                    from cv2 import imwrite
                    await wait("Gazebo camera frame", lambda _: camera.read_latest() is not None, 5)
                    image = camera.read_latest().image
                    if not imwrite(str(folder / "loiter_camera.png"), image):
                        raise RuntimeError("Could not save the Gazebo observation frame")
                    result["camera_observation"] = "loiter_camera.png"
            result["passed"] = True
        except Exception as error:
            result["error"] = str(error) or type(error).__name__
            print(f"{case}: {result['error']}", flush=True)
        finally:
            if armed or (link.fresh("HEARTBEAT", 2.5) or {}).get("base_mode", 0) & 128:
                try:
                    await link.command(21)
                    await wait("landing and disarm", lambda r: r["armed"] is False
                               and r["height_m"] is not None and abs(r["height_m"]) < 0.20, 40)
                    result["landed_disarmed"] = True
                    result["mode_transitions"].append("LAND")
                except Exception as error:
                    result["landing_error"] = str(error) or type(error).__name__
                    result["passed"] = False
            if radio_task:
                radio_task.cancel()
                await asyncio.gather(radio_task, return_exceptions=True)
            if visuals:
                video_task.cancel()
                await asyncio.gather(video_task, return_exceptions=True)
                result["gazebo_views"] = visuals.close()
                if case in GUIDED_CASES and case != "guided_bench":
                    visual_result = result["gazebo_views"] or {}
                    tilt = visual_result.get("peak_abs_roll_or_pitch_in_air_deg")
                    if tilt is None or tilt > 35:
                        result["passed"] = False
                        result.setdefault("error", f"Missing or out-of-bounds simulator attitude: {tilt}")
            link.close()
            if case in GUIDED_CASES:
                (folder / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                     encoding="utf-8")
    result["takeoff_metrics"] = takeoff_metrics(result, folder / "trajectory.csv")
    (folder / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*CASES, *GUIDED_CASES, CAMERA_CASE, "all"), default="all")
    parser.add_argument("--altitude", type=float, default=2.0)
    parser.add_argument("--engine", choices=("native", "gazebo"), default="native")
    parser.add_argument("--distance", type=float, default=2.0)
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    args = parser.parse_args()
    if (sys.platform != "linux" or not 1.5 <= args.altitude <= 5 or not 1 <= args.distance <= 8
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,70}", args.run_id)):
        parser.error("Use the Ubuntu VM, a 1.5–5 m height, a 1–8 m line distance and a simple run ID")
    import fcntl
    output = ROOT / "output" / "x500_sitl" / args.run_id
    output.mkdir(parents=True)
    cases = CASES if args.case == "all" else tuple(case for case in (*CASES, *GUIDED_CASES) if args.case == case)
    os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
    with (Path("/tmp") / "x500-sitl-test.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("An X500 SITL test is already running in this VM")
        results = []
        if args.case in (CAMERA_CASE, "all"):
            camera_folder = output / CAMERA_CASE
            try:
                from x500_camera_hover import run_camera_hold

                camera = run_camera_hold(camera_folder, args.altitude)
            except Exception as error:
                camera = {"case": CAMERA_CASE, "passed": False, "target_altitude_m": args.altitude,
                          "error": str(error) or type(error).__name__}
                print(f"{CAMERA_CASE}: {camera['error']}", flush=True)
            camera_folder.mkdir(exist_ok=True)
            (camera_folder / "result.json").write_text(json.dumps(camera, indent=2) + "\n", encoding="utf-8")
            results.append(camera)
        if cases:
            with TemporaryDirectory(prefix="x500-sitl-") as tmp:
                workspace = Path(tmp)
                binary = firmware_binary(workspace)
                results[0:0] = [await run_case(case, args.altitude, binary, workspace, output / case, args.engine, args.distance)
                                for case in cases]
    passed = all(case["passed"] for case in results)
    engine_name = "Gazebo Harmonic Iris" if args.engine == "gazebo" else "ArduCopter SITL built-in Quad X"
    report = {"passed": passed, "engine": engine_name if cases else "Virtual camera",
              "cases": results, "scope": "GPS-based flight sequencing and a separate image-only camera experiment."}
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_report(output, report)
    print(f"{'PASS' if passed else 'CHECK'}: {output / 'summary.json'}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
