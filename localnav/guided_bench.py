"""Normal GUIDED arming and an FC-timed motor pulse for a props-off X500."""

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from .mavlink import Link
from .x500_guided import ARMED, GUIDED, MissionStopped, STREAMS, flight_heartbeat, preflight, require_guided, stable_preflight
from .x500_preflight import observe, read_parameters

PULSE_PERCENT = 8
PULSE_SECONDS = 0.8
ARMED_SECONDS = 4.                     # The firmware holds the motors still for the first two.


def confirmed_ground(link):
    return (link.fresh("EXTENDED_SYS_STATE", 1.5) or {}).get("landed_state") == 1


async def one_pulse(link, motor, result):
    """Turn one motor briefly and watch until the Pixhawk reports disarmed again."""
    start_status = len(link.status_text)
    issued = time.monotonic()
    await link.command(209, [motor, 0, PULSE_PERCENT, PULSE_SECONDS, 1, 0, 0], timeout=4)
    result["motor_command_accepted"] = True
    peaks = {}
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:
        sample = link.fresh("SERVO_OUTPUT_RAW", 0.35) or {}
        for name, value in sample.items():
            if name.startswith("servo") and name.endswith("_raw") and value:
                peaks[name] = max(peaks.get(name, 0), value)
        stamp, heartbeat = link.latest.get("HEARTBEAT", (0, {}))
        if stamp > issued + PULSE_SECONDS and not heartbeat.get("base_mode", 0) & ARMED:
            result["disarm_confirmed"] = True
            break
        await asyncio.sleep(0.05)
    result["observed_peak_outputs_us"] = peaks
    if any("Motor Test: cancelled" in (message or "") for message in link.status_text[start_status:]):
        raise MissionStopped("The flight controller cancelled the motor test.")
    if not result["disarm_confirmed"]:
        raise MissionStopped("Timed motor test ran without a confirmed disarm.")


async def pulse(link, params, motor, result):
    """ArduCopter motor-test timeout owns the pulse end, even if the Pi vanishes."""
    preflight(link, params)
    prearm = link.latest.get("HEARTBEAT", (0, {}))[0]
    arm_attempted = False
    try:
        arm_attempted = True
        await link.command(400, [1, 0, 0, 0, 0, 0, 0], timeout=4)
        motor_delay_end = time.monotonic() + 2.2
        deadline = time.monotonic() + 7
        while time.monotonic() < deadline:
            stamp, heartbeat = link.latest.get("HEARTBEAT", (0, {}))
            if stamp > prearm and heartbeat.get("custom_mode") != GUIDED:
                raise MissionStopped("GUIDED was deselected. No motor pulse was requested.")
            if stamp > prearm and heartbeat.get("base_mode", 0) & ARMED and confirmed_ground(link):
                flight_heartbeat(link)
                break
            await asyncio.sleep(0.1)
        else:
            raise MissionStopped("Armed and on-ground states were not confirmed together.")
        result["normal_arm_confirmed"] = True
        # ArduCopter keeps the motor interlock inhibited for two seconds after a normal arm.
        while time.monotonic() < motor_delay_end:
            require_guided(link, armed=True)
            if not confirmed_ground(link):
                raise MissionStopped("On-ground confirmation was lost before the pulse.")
            await asyncio.sleep(0.1)
        require_guided(link, armed=True)
        if not confirmed_ground(link):
            raise MissionStopped("On-ground confirmation was lost before the pulse.")
        await one_pulse(link, motor, result)
    finally:
        if arm_attempted:
            await make_safe(link, result)


async def make_safe(link, result):
    """Disarm if the Pixhawk hasn't already done so by itself. In the air it refuses this command."""
    for _ in range(3):
        if result["disarm_confirmed"]:
            return
        try:
            disarm_request = time.monotonic()
            await link.command(400, [0, 0, 0, 0, 0, 0, 0], timeout=3)
            for _ in range(20):
                stamp, heartbeat = link.latest.get("HEARTBEAT", (0, {}))
                if stamp > disarm_request and not heartbeat.get("base_mode", 0) & ARMED:
                    result["disarm_confirmed"] = True
                    break
                await asyncio.sleep(0.1)
        except (RuntimeError, asyncio.TimeoutError) as error:
            result["disarm_request_error"] = str(error) or type(error).__name__


async def spin_one(link, motor, result):
    """Turn one motor of a disarmed drone. This needs no GPS: the Pixhawk's own motor test checks the radio and the ground."""
    heartbeat = flight_heartbeat(link)
    if heartbeat.get("base_mode", 0) & ARMED or not confirmed_ground(link):
        raise MissionStopped("The Pixhawk must be disarmed and report that it is on the ground.")
    try:
        await one_pulse(link, motor, result)
    finally:
        await make_safe(link, result)


async def arm_briefly(link, params, result):
    """Arm normally in Guided on the ground, let the motors idle for a moment and disarm.

    Don't follow a normal arming with a motor test, as pulse() does: ArduCopter 4.7 then stops the motors but still
    counts itself as armed (AP_Arming::armed), so every later arming does nothing until it restarts.
    If the Pi vanishes, DISARM_DELAY disarms the Pixhawk.
    """
    preflight(link, params)
    outputs = lambda: {k: v for k, v in (link.fresh("SERVO_OUTPUT_RAW", 1.) or {}).items() if k.startswith("servo") and k.endswith("_raw") and v}
    rest, peaks = outputs(), {}
    try:
        issued = time.monotonic()
        await link.command(400, [1, 0, 0, 0, 0, 0, 0], timeout=4)
        while not (link.latest["HEARTBEAT"][0] > issued and link.latest["HEARTBEAT"][1].get("base_mode", 0) & ARMED):
            if time.monotonic() - issued > 7:
                raise MissionStopped("The Pixhawk accepted the command but didn't arm. Restart it and try again.")
            await asyncio.sleep(0.05)
        result["normal_arm_confirmed"] = True
        end = time.monotonic() + ARMED_SECONDS
        while time.monotonic() < end:
            require_guided(link, armed=True)
            if not confirmed_ground(link):
                raise MissionStopped("The Pixhawk no longer reports that it is on the ground.")
            for name, value in outputs().items():
                peaks[name] = max(peaks.get(name, 0), value)
            await asyncio.sleep(0.05)
    finally:
        result["motors_idled"] = sum(value - rest.get(name, value) >= 20 for name, value in peaks.items())
        await make_safe(link, result)


async def run_bench(address, motor, confirm, status):
    folder = Path("output/preflight") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    link = Link()
    watch = asyncio.create_task(status(link))
    result = {"utc": datetime.now(timezone.utc).isoformat(), "test": "guided_motor_bench",
              "motor_test_order": motor, "percent": PULSE_PERCENT, "duration_s": PULSE_SECONDS,
              "normal_arm_confirmed": False, "motor_command_accepted": False, "disarm_confirmed": False}
    try:
        print("Opening the Pixhawk connection for the props-off check.", flush=True)
        await link.connect(address, request_streams=False)
        await observe(link, (*STREAMS, (36, 12)))
        params = await read_parameters(link, ("AHRS_EKF_TYPE", "EK3_ENABLE", "EK3_SRC1_POSXY",
                                              "GPS_HDOP_GOOD", "ARMING_SKIPCHK", "FS_THR_ENABLE"))
        if params["ARMING_SKIPCHK"] != 0 or not (params["FS_THR_ENABLE"] or 0) > 0:
            raise MissionStopped("Normal arming checks and the RC failsafe must be enabled.")
        result["ground_reference"] = await stable_preflight(link, params)
        await link.command(401, timeout=3)
        if not await confirm():
            raise MissionStopped("Bench motor test cancelled.")
        await pulse(link, params, motor, result)
    except (Exception, asyncio.CancelledError) as error:
        result["error"] = str(error) or type(error).__name__
    finally:
        watch.cancel()
        await asyncio.gather(watch, return_exceptions=True)
        result["status_text"] = link.status_text
        link.close()
        path = folder / "preflight.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Normal arm {result['normal_arm_confirmed']} · motor request {result['motor_command_accepted']} "
              f"· disarmed {result['disarm_confirmed']}", flush=True)
        if "error" in result:
            print(result["error"], flush=True)
        if result["normal_arm_confirmed"] and not result["disarm_confirmed"]:
            print("Disarm unconfirmed. Check the transmitter and Pixhawk immediately.", flush=True)
        print(f"Report saved to {path}", flush=True)
    return not result.get("error") and result["motor_command_accepted"] and result["disarm_confirmed"]
