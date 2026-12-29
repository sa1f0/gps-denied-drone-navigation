"""Non-interactive Pi worker for the X500 Ground Station SSH channel."""

import argparse
import asyncio
import fcntl
import importlib.util
import json
import math
from pathlib import Path
import secrets
import shutil
import sys
import time

# The bundle uses its own code with the Pi project's runtime and output directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from localnav.mavlink import Link
from localnav.x500_preflight import check, observe, snapshot

PORT_DIRECTORY = Path("/dev/serial/by-id")
PREFIX = "@X500 "


def emit(kind, **fields):
    print(PREFIX + json.dumps({"kind": kind, **fields}, ensure_ascii=True, allow_nan=False), flush=True)


def degrees(angle):
    return round(math.degrees(angle), 1) if isinstance(angle, (float, int)) and math.isfinite(angle) else None


async def telemetry(link):
    previous = None
    rate = None
    while True:
        now = time.monotonic()
        heartbeat_stamp, _ = link.latest.get("HEARTBEAT", (0, {}))
        hb_age = max(0, now - heartbeat_stamp)
        attitude = link.fresh("ATTITUDE", 1.5) or {}
        gps = link.fresh("GPS_RAW_INT", 3) or {}
        local = link.fresh("LOCAL_POSITION_NED", 1.5) or {}
        state = snapshot(link, {})
        status = link.fresh("SYS_STATUS", 3) or {}
        pressure = (link.fresh("SCALED_PRESSURE", 2) or {}).get("press_abs")
        vbat = status.get("voltage_battery", 65535)
        # Estimate the heartbeat period from distinct timestamps, without counting UI poll ticks.
        if heartbeat_stamp and heartbeat_stamp != previous:
            rate = 1 / (heartbeat_stamp - previous) if previous and heartbeat_stamp > previous else None
            previous = heartbeat_stamp
        temp_file = Path("/sys/class/thermal/thermal_zone0/temp")
        try:
            temperature = round(float(temp_file.read_text()) / 1000, 1)
        except (OSError, ValueError):
            temperature = None
        vx, vy = local.get("vx"), local.get("vy")
        ground_speed = math.hypot(vx, vy) if all(isinstance(v, (float, int)) and math.isfinite(v) for v in (vx, vy)) else None
        emit("telemetry", heartbeat_age_s=round(hb_age, 2) if heartbeat_stamp else None,
             heartbeat_hz=round(rate, 2) if rate else None, mode=state["mode"], armed=state["armed"],
             gps_fix=gps.get("fix_type"), sats=gps.get("satellites_visible"), ekf_ok=state["checks"]["ekf_position_healthy"],
             prearm=state["checks"]["normal_prearm_health_bit"], hdop=state["gps_hdop"], altitude=state["relative_altitude_m"],
             range=state["downward_slant_range_m"], speed=ground_speed, pressure=pressure if
             isinstance(pressure, (int, float)) and math.isfinite(pressure) else None,
             roll=degrees(attitude.get("roll")), pitch=degrees(attitude.get("pitch")),
             yaw=degrees(attitude.get("yaw")), battery_v=vbat / 1000 if 0 < vbat < 65535 else None,
             temp_c=temperature, free_mb=round(shutil.disk_usage(".").free / 1e6))
        await asyncio.sleep(0.5)


async def read_control(timeout=None):
    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def ready():
        if not future.done():
            future.set_result(sys.stdin.readline().strip())

    loop.add_reader(sys.stdin.fileno(), ready)
    try:
        return await asyncio.wait_for(future, timeout)
    except asyncio.TimeoutError:
        return ""
    finally:
        loop.remove_reader(sys.stdin.fileno())


async def confirm(action, **details):
    token = secrets.token_hex(8)
    emit("confirm", action=action, token=token, **details)
    approval = await read_control(timeout=45)
    return approval == f"GO {token}"


async def monitor(address):
    link = Link()
    stop = asyncio.create_task(read_control())
    connect = asyncio.create_task(link.connect(address, request_streams=False))
    watch = asyncio.create_task(telemetry(link))
    try:
        done, _ = await asyncio.wait((connect, stop), return_when=asyncio.FIRST_COMPLETED)
        if stop not in done:
            await connect
            request = asyncio.create_task(observe(link, ((1, 2), (24, 2), (29, 2), (30, 6), (32, 4),
                                                         (33, 5), (132, 4), (193, 4))))
            try:
                await stop
            finally:
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)
    finally:
        for task in (connect, stop, watch):
            task.cancel()
        await asyncio.gather(connect, stop, watch, return_exceptions=True)
        link.close()
    return True


def valid_device(name):
    return name in {entry.name for entry in PORT_DIRECTORY.glob("*") if entry.exists()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("inventory", "monitor", "preflight", "gps-locked", "gps-unlocked",
        "bench", "square", "line", "flow-square", "photo", "clip", "camera-record", "combined-record", "fc-record",
        "barometer", "focus-test"))
    parser.add_argument("--device", default="")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--height", type=float, default=2)
    parser.add_argument("--distance", type=float, default=2)
    parser.add_argument("--motor", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--seconds", type=int, default=45)
    parser.add_argument("--focus", type=float)
    parser.add_argument("--exposure-us", type=int)
    parser.add_argument("--analogue-gain", type=float, default=1.)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--include-disarmed", action="store_true")
    args = parser.parse_args()
    if args.action == "inventory":
        emit("inventory", devices=sorted(entry.name for entry in PORT_DIRECTORY.glob("*") if entry.exists()),
             rpicam=bool(shutil.which("rpicam-vid")), mavsdk=bool(importlib.util.find_spec("mavsdk")))
        return 0
    if (not 1200 <= args.baud <= 2000000 or not 5 <= args.seconds <= 900 or not 1.5 <= args.height <= 5
            or not 1 <= args.distance <= 8 or (args.focus is not None and
                                               (args.focus < 0 or not math.isfinite(args.focus)))):
        parser.error("Review the selected rate, flight settings, focus and duration.")
    address = None
    if args.action not in ("photo", "clip", "camera-record", "focus-test"):
        if not valid_device(args.device):
            parser.error("Select a connected /dev/serial/by-id Pixhawk USB device.")
        address = f"serial://{PORT_DIRECTORY / args.device}:{args.baud}"
    if args.action in ("flow-square", "camera-record", "combined-record", "clip") and args.focus is None:
        parser.error("Enter a measured fixed focus for this recording.")
    if args.exposure_us is not None:
        if args.action not in ("camera-record", "combined-record"):
            parser.error("Manual exposure applies to Camera + FC or Camera only.")
        from localnav.dataset_camera import manual_exposure_controls
        try:
            manual_exposure_controls(args.exposure_us, args.analogue_gain, 20)
        except ValueError as error:
            parser.error(str(error))
    if args.action == "flow-square" and args.video:
        parser.error("The yaw square uses the camera for timestamped JPEGs.")
    if args.include_disarmed and args.action != "combined-record":
        parser.error("Including disarmed frames applies to Camera + FC recording.")

    async def action():
        if args.action == "monitor":
            return await monitor(address)
        if args.action in ("preflight", "gps-locked", "gps-unlocked"):
            condition = {"preflight": "any", "gps-locked": "locked", "gps-unlocked": "unlocked"}[args.action]
            return await check(address, min(args.seconds, 180), args.height, condition, status=telemetry)
        if args.action == "bench":
            from localnav.guided_bench import run_bench
            return await run_bench(address, args.motor, lambda: confirm("bench", motor=args.motor), telemetry)
        from localnav.x500_guided import run_mission
        pattern = "square" if args.action == "flow-square" else args.action
        return await run_mission(address, pattern, args.height, args.distance, args.video, args.focus,
                                 record_flow=args.action == "flow-square",
                                 confirm=lambda: confirm(args.action, height=args.height,
                                                         distance=2.0 if pattern == "square" else args.distance,
                                                         video=args.video), status=telemetry)

    # A separate client or second window must never open the same serial link during a job.
    lock = (Path.home() / ".cache/x500-fc.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as stream:
        if address:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.error("Another Ground Station job is already using the Pixhawk.")
        choices = {"photo": "1", "clip": "2", "barometer": "4", "focus-test": "6",
                   "fc-record": "7", "combined-record": "8", "camera-record": "9"}
        if args.action in choices:
            from tools.pi import lab_assistant
            lab_assistant.ROOT = Path.cwd()
            return lab_assistant.run_action(choices[args.action], focus=args.focus, seconds=args.seconds,
                                            selected_address=address, include_disarmed=args.include_disarmed,
                                            exposure_us=args.exposure_us, analogue_gain=args.analogue_gain)
        return 0 if asyncio.run(action()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
