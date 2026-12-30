"""Observe Pixhawk readiness and compare configuration to the X500 flight log."""

import argparse
import asyncio
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import median
import time

from .mavlink import Link


FIRMWARE = "4.7.2"
FIRMWARE_COMMIT = "fb773567"
# Values observed in DataFlash log 16 on 10 November, not a parameter upload.
X500_EKF = {
    "FRAME_CLASS": 1,
    "FRAME_TYPE": 1,
    "AHRS_EKF_TYPE": 3,
    "EK3_ENABLE": 1,
    "EK3_SRC1_POSXY": 3,
    "EK3_SRC1_VELXY": 3,
    "EK3_SRC1_POSZ": 1,
    "EK3_SRC1_VELZ": 3,
    "EK3_SRC1_YAW": 1,
}
X500_BASELINE = {
    **X500_EKF,
    "GPS1_TYPE": 9,
    "GPS2_TYPE": 0,
    "VISO_TYPE": 0,
    "ARMING_SKIPCHK": 0,
    "GPS_HDOP_GOOD": 140,
    "AUTO_OPTIONS": 0,
    "FS_GCS_ENABLE": 0,
    "FS_THR_ENABLE": 1,
    "BATT_MONITOR": 0,
    "RNGFND1_TYPE": 16,
}
MODES = {0: "STABILIZE", 2: "ALTHOLD", 3: "AUTO", 4: "GUIDED", 5: "LOITER",
         6: "RTL", 7: "CIRCLE", 9: "LAND", 16: "POSHOLD", 17: "BRAKE", 20: "GUIDED_NOGPS", 21: "SMART_RTL"}
PREARM = 1 << 28
EKF_REQUIRED = 1 | 2 | 4 | 16 | 32  # Attitude, velocity, and absolute position.
EKF_BLOCKED = 128 | 1024 | 32768  # Constant position, uninitialized, GPS glitch.
OBSERVATION_STREAMS = ((1, 2), (24, 2), (29, 5), (30, 10), (32, 10), (33, 5), (65, 5),
                       (74, 5), (132, 5), (193, 5), (241, 4), (242, 1))
BENCH_FLOAT_PARAMETERS = ("PILOT_SPD_UP", "PILOT_TKO_ALT_M", "WP_SPD_UP", "MOT_THST_HOVER")
BAROMETER_BIT = 1 << 3
RC_RECEIVER_BIT = 1 << 16
BENCH_LIMITS = {"altitude_span_m": 0.25, "horizontal_offset_m": 0.40, "throttle_span_us": 35}
RUN_PREARM_CHECKS = 401


def firmware_version(fields):
    value = fields.get("flight_sw_version")
    if value is None:
        return None
    return ".".join(str((int(value) >> shift) & 255) for shift in (24, 16, 8))


def firmware_commit(fields):
    raw = fields.get("flight_custom_version")
    if isinstance(raw, list):
        return bytes(raw).decode("ascii", errors="replace").rstrip("\x00") or None
    return None


async def observe(link, streams=OBSERVATION_STREAMS):
    """Ask only for status messages and rates. Missing streams stay unavailable."""
    for message_id, hz in streams:
        try:
            await link.command(511, [message_id, 1e6 / hz, 0, 0, 0, 0, 0], timeout=2)
        except (RuntimeError, asyncio.TimeoutError):
            pass
    try:
        await link.command(512, [148, 0, 0, 0, 0, 0, 0], timeout=2)
    except (RuntimeError, asyncio.TimeoutError):
        pass


async def read_parameters(link, names, floats=False):
    getter = link.system.param.get_param_float if floats else link.system.param.get_param_int
    values = {}
    for name in names:
        try:
            value = await asyncio.wait_for(getter(name), 2)
            values[name] = value if math.isfinite(value) else None
        except Exception:
            values[name] = None
    return values


def snapshot(link, parameters):
    heartbeat = link.fresh("HEARTBEAT", 2.5)
    gps = link.fresh("GPS_RAW_INT", 2.5)
    ekf = link.fresh("EKF_STATUS_REPORT", 2)
    status = link.fresh("SYS_STATUS", 2.5)
    position = link.fresh("LOCAL_POSITION_NED", 1)
    global_position = link.fresh("GLOBAL_POSITION_INT", 1)
    home = link.fresh("HOME_POSITION", 2.5)
    distance = link.fresh("DISTANCE_SENSOR", 1)
    armed = bool(int(heartbeat["base_mode"]) & 128) if heartbeat else None
    mode_number = heartbeat.get("custom_mode") if heartbeat else None
    fix = gps.get("fix_type") if gps else None
    eph = gps.get("eph") if gps else None
    hdop = eph / 100 if eph is not None and 0 <= eph < 65535 else None
    threshold = parameters.get("GPS_HDOP_GOOD")
    hdop_ok = hdop <= threshold / 100 if hdop is not None and threshold else None
    flags = ekf.get("flags") if ekf else None
    healthy = status.get("onboard_control_sensors_health") if status else None
    checks = {
        "heartbeat": heartbeat is not None,
        "disarmed": armed is False,
        "ekf3_configured": parameters.get("AHRS_EKF_TYPE") == 3 and parameters.get("EK3_ENABLE") == 1,
        "primary_gps_xy_configured": parameters.get("EK3_SRC1_POSXY") == 3,
        "gps_3d_fix": fix is not None and 3 <= fix <= 8,
        "gps_hdop_within_limit": hdop_ok,
        "ekf_position_healthy": (
            (flags & EKF_BLOCKED) == 0 and (flags & EKF_REQUIRED) == EKF_REQUIRED
        ) if flags is not None else None,
        "normal_prearm_health_bit": bool(healthy & PREARM) if healthy is not None else None,
        "fresh_local_position": (position is not None and
                                 all(math.isfinite(position[k]) for k in ("x", "y", "z"))),
    }
    range_m = None
    if distance and distance.get("orientation") == 25 and distance.get("signal_quality") != 1:
        value = distance["current_distance"]
        if distance["min_distance"] <= value <= distance["max_distance"]:
            range_m = value / 100
    return {
        "checks": checks,
        "mode": MODES.get(mode_number, mode_number),
        "armed": armed,
        "system_status": heartbeat.get("system_status") if heartbeat else None,
        "gps_fix_type": fix,
        "satellites": gps.get("satellites_visible") if gps else None,
        "gps_hdop": hdop,
        "ekf_flags": flags,
        "relative_altitude_m": global_position["relative_alt"] / 1000 if global_position else None,
        "downward_slant_range_m": range_m,
        "fresh_home_message": home is not None,
    }


def observation_ready(state):
    return all(value is True for name, value in state["checks"].items()
               if name != "gps_hdop_within_limit") and state["checks"]["gps_hdop_within_limit"] is not False


def finite(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def sensor_health(status, bit):
    if status.get("onboard_control_sensors_present", 0) & bit:
        return bool(status.get("onboard_control_sensors_health", 0) & bit)
    return None


def bench_sample(link, started, state, throttle_channel):
    now = time.monotonic()
    row = {"elapsed_s": round(now - started, 3), "mode": state["mode"], "armed": state["armed"],
           "system_status": state["system_status"], "gps_fix_type": state["gps_fix_type"],
           "gps_hdop": state["gps_hdop"], "ekf_flags": state["ekf_flags"],
           "fc_prearm_health": state["checks"]["normal_prearm_health_bit"]}

    def stream(name, label):
        received, fields = link.latest.get(name, (0, {}))
        fresh = 0 <= now - received <= 1.25
        row[f"{label}_received_s"] = round(received - started, 4) if fresh else None
        return fields if fresh else {}

    pressure = stream("SCALED_PRESSURE", "pressure")
    value = finite(pressure.get("press_abs"))
    row["pressure_hpa"] = value if value is not None and 0 < value < 1500 else None
    position = stream("LOCAL_POSITION_NED", "local")
    for axis, label in (("x", "north_m"), ("y", "east_m"), ("z", "down_m"), ("vz", "down_speed_m_s")):
        row[label] = finite(position.get(axis))
    global_position = stream("GLOBAL_POSITION_INT", "relative_alt")
    value = finite(global_position.get("relative_alt"))
    row["relative_altitude_m"] = value / 1000 if value is not None else None
    radio = stream("RC_CHANNELS", "rc")
    pwm = finite(radio.get(f"chan{throttle_channel}_raw"))
    row["throttle_pwm_us"] = pwm if pwm is not None and 750 <= pwm <= 2250 and radio.get("chancount", 0) else None
    hud = stream("VFR_HUD", "hud")
    row["hud_throttle_pct"] = finite(hud.get("throttle"))
    vibration = stream("VIBRATION", "vibration")
    for axis in "xyz":
        row[f"vibration_{axis}"] = finite(vibration.get(f"vibration_{axis}"))
    for index in range(3):
        row[f"clip_{index}"] = finite(vibration.get(f"clipping_{index}"))
    status = stream("SYS_STATUS", "status")
    row["barometer_healthy"] = sensor_health(status, BAROMETER_BIT)
    row["rc_receiver_healthy"] = sensor_health(status, RC_RECEIVER_BIT)
    voltage = finite(status.get("voltage_battery"))
    row["battery_v"] = voltage / 1000 if voltage is not None and 0 < voltage < 65535 else None
    row["downward_range_m"] = state["downward_slant_range_m"]
    return row


def bench_summary(rows, seconds, parameters, channel):
    from .companion import relative_height

    def samples(source, *names):
        unique = {}
        for row in rows:
            stamp = row[f"{source}_received_s"]
            values = tuple(row[name] for name in names)
            if stamp is not None and stamp >= 0 and None not in values:
                unique[stamp] = values
        times = sorted(unique)
        covered = (len(times) >= 5 and times[-1] - times[0] >= 0.8 * seconds and
                   all(right - left <= 1.5 for left, right in zip(times, times[1:])))
        return [unique[stamp] for stamp in times], covered

    def span(values):
        return max(values) - min(values) if values else None

    pressure, pressure_covered = samples("pressure", "pressure_hpa")
    altitudes, altitude_covered = samples("relative_alt", "relative_altitude_m")
    positions, position_covered = samples("local", "north_m", "east_m", "down_m")
    pwm, pwm_covered = samples("rc", "throttle_pwm_us")
    hud, _ = samples("hud", "hud_throttle_pct")
    clips, clips_covered = samples("vibration", "clip_0", "clip_1", "clip_2")
    voltage, voltage_covered = samples("status", "battery_v")
    reference = median(value[0] for value in pressure[:5]) if pressure else None
    baro_span = span([relative_height(value[0], reference) for value in pressure])
    altitude_span = span([value[0] for value in altitudes])
    local_height_span = span([value[2] for value in positions])
    horizontal_offset = None
    if positions:
        north0 = median(value[0] for value in positions[:5])
        east0 = median(value[1] for value in positions[:5])
        horizontal_offset = max(math.hypot(north - north0, east - east0) for north, east, _ in positions)
    pwm_values = [value[0] for value in pwm]
    minimum, maximum, reversed_input = (parameters.get(f"RC{channel}_{key}") for key in ("MIN", "MAX", "REVERSED"))
    calibrated = (minimum is not None and maximum is not None and reversed_input in (0, 1)
                  and 750 <= minimum < maximum <= 2250 and maximum - minimum >= 300)
    low = maximum if reversed_input else minimum
    low_margin = max(35, (maximum - minimum) * 0.10) if calibrated else None
    pwm_span = span(pwm_values)
    throttle_at_low = (max(abs(value - low) for value in pwm_values) <= low_margin
                       if pwm_covered and calibrated else None)
    clip_delta = [right - left for left, right in zip(clips[0], clips[-1])] if clips_covered else None
    down_range = [row["downward_range_m"] for row in rows if row["downward_range_m"] is not None]
    healthy_baro = [row["barometer_healthy"] for row in rows if row["barometer_healthy"] is not None]
    healthy_rc = [row["rc_receiver_healthy"] for row in rows if row["rc_receiver_healthy"] is not None]
    checks = {
        "disarmed_and_heartbeat_throughout": all(row["armed"] is False for row in rows) if rows else None,
        "no_critical_fc_state": all(row["system_status"] not in (5, 6, 7, 8) for row in rows)
        if rows and all(row["system_status"] is not None for row in rows) else None,
        "normal_arming_checks_configured": parameters.get("ARMING_SKIPCHK") == 0
        if parameters.get("ARMING_SKIPCHK") is not None else None,
        "barometer_pressure_stream": pressure_covered or None,
        "fc_reports_barometer_healthy": all(healthy_baro) if healthy_baro else None,
        "relative_altitude_stationary": altitude_span <= BENCH_LIMITS["altitude_span_m"] if altitude_covered else None,
        "local_height_stationary": local_height_span <= BENCH_LIMITS["altitude_span_m"] if position_covered else None,
        "horizontal_position_stationary": horizontal_offset <= BENCH_LIMITS["horizontal_offset_m"] if position_covered else None,
        "throttle_near_calibrated_low": throttle_at_low,
        "throttle_input_stationary": pwm_span <= BENCH_LIMITS["throttle_span_us"] if pwm_covered else None,
        "fc_reports_receiver_healthy": all(healthy_rc) if healthy_rc else None,
        "no_new_imu_clipping": clip_delta == [0, 0, 0] if clip_delta is not None else None,
        "battery_voltage_observed": voltage_covered if parameters.get("BATT_MONITOR") else None,
    }
    return {"checks": checks, "thresholds_for_stationary_review": BENCH_LIMITS,
            "samples": {"pressure": len(pressure), "relative_altitude": len(altitudes), "local_position": len(positions),
                        "throttle_input": len(pwm), "battery": len(voltage), "vibration": len(clips)},
            "pressure_reference_hpa": reference, "barometer_equivalent_span_m": baro_span,
            "relative_altitude_span_m": altitude_span, "local_height_span_m": local_height_span,
            "horizontal_max_offset_m": horizontal_offset,
            "throttle_channel": channel, "throttle_calibrated_low_us": low if calibrated else None,
            "throttle_min_us": min(pwm_values, default=None), "throttle_max_us": max(pwm_values, default=None),
            "hud_throttle_max_pct": max((value[0] for value in hud), default=None),
            "downward_range_min_m": min(down_range, default=None), "downward_range_max_m": max(down_range, default=None),
            "battery_min_v": min((value[0] for value in voltage), default=None) if parameters.get("BATT_MONITOR") else None,
            "imu_clipping_delta": clip_delta}


def display(value, digits=2):
    return f"{value:.{digits}f}" if value is not None else "unavailable"


def print_report(result, path):
    print()
    if result.get("error"):
        print("Preflight error", result["error"])
    elif "checks" in result:
        print(f"Pixhawk firmware {result['firmware']} | mode {result['mode']} | armed {result['armed']}")
        if not result["firmware_matches_baseline"]:
            print(f"Nov 10 firmware {FIRMWARE} ({FIRMWARE_COMMIT}), live commit {result['firmware_commit']}")
        print(f"GPS fix type {result['gps_fix_type']} | satellites {result['satellites']} | HDOP {result['gps_hdop']}")
        print(f"Relative altitude {result['relative_altitude_m']} m | downward range {result['downward_slant_range_m']} m")
        print(f"Planned height {result['planned_altitude_m']:.2f} m")
        for check_name, value in result["checks"].items():
            label = {True: "OK", False: "CHECK", None: "UNAVAILABLE"}[value]
            print(f"  {label:<11} {check_name.replace('_', ' ')}")
        for name, comparison in result["parameter_comparison"].items():
            print(f"  {name} live {comparison['observed']}, Nov 10 {comparison['baseline']}")
    if "stationary" in result:
        bench = result["stationary"]
        print("\nStationary measurements")
        for name, value in bench["checks"].items():
            label = {True: "OK", False: "CHECK", None: "UNAVAILABLE"}[value]
            print(f"  {label:<11} {name.replace('_', ' ')}")
        print(f"Pressure {display(bench['pressure_reference_hpa'])} hPa | relative altitude span "
              f"{display(bench['relative_altitude_span_m'])} m | horizontal offset {display(bench['horizontal_max_offset_m'])} m")
        print(f"Throttle channel {bench['throttle_channel']} | low {bench['throttle_calibrated_low_us']} us | "
              f"observed {bench['throttle_min_us']} to {bench['throttle_max_us']} us")
        print(f"Minimum observed battery voltage {display(bench['battery_min_v'])} V | "
              f"barometer-equivalent height span {display(bench['barometer_equivalent_span_m'])} m")
        print("Read-only flight-controller observations. Use the incident flight's BIN to diagnose takeoff under load.")
    if "bench_prearm" in result:
        bench = result["bench_prearm"]
        print(f"Requested GPS condition {bench['gps_condition']} | observed {bench['condition_matched']} | "
              f"FC pre-arm health {result['checks']['normal_prearm_health_bit']}")
        print("On-demand FC check", bench["request"])
        for message in bench["messages"]:
            print(f"  {message}")
    if "receive_timing" in result:
        print("\nPixhawk to Pi receive timing")
        for name, timing in result["receive_timing"].items():
            print(f"  {name:<22} {display(timing['received_hz'], 1):>11} Hz  "
                  f"largest gap {display(timing['max_gap_ms'], 0)} ms  ({timing['messages']} messages)")
    print("Report saved to", path, flush=True)


def stream_timing(arrivals):
    gaps = [(right - left) / 1e9 for left, right in zip(arrivals, arrivals[1:])]
    return {"messages": len(arrivals), "received_hz": len(gaps) / sum(gaps) if sum(gaps) > 0 else None,
            "median_gap_ms": median(gaps) * 1000 if gaps else None,
            "max_gap_ms": max(gaps) * 1000 if gaps else None}


def gps_condition_matches(fix, condition):
    if fix is None or not 0 <= fix <= 8:
        return False
    if condition == "locked":
        return fix >= 3
    return condition == "unlocked" and fix < 3


async def check(address, seconds, altitude, gps_condition="any", *, status=None):
    names = ("HEARTBEAT", "GPS_RAW_INT", "ATTITUDE", "LOCAL_POSITION_NED", "GLOBAL_POSITION_INT",
             "RC_CHANNELS", "SCALED_PRESSURE", "EKF_STATUS_REPORT", "VFR_HUD")
    arrivals = {name: [] for name in names}
    recording = False

    def receive(name, fields, received_ns):
        if recording and name in arrivals:
            arrivals[name].append(received_ns)

    link = Link(message_callback=receive)
    watch = asyncio.create_task(status(link)) if status else None
    result = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "baseline": "X500 Pixhawk 6X, DataFlash log 16, 10 November 2026",
        "expected_firmware": FIRMWARE,
        "planned_altitude_m": altitude,
        "check_window_s": seconds,
        "observed_ready": False,
    }
    folder = Path("output/preflight") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    try:
        print("Connecting to Pixhawk for preflight observations", flush=True)
        await link.connect(address, request_streams=False)
        heartbeat = None
        for _ in range(45):
            heartbeat = link.fresh("HEARTBEAT", 3.0)
            if heartbeat is not None:
                break
            await asyncio.sleep(0.2)
        if heartbeat is None or heartbeat["base_mode"] & 128:
            raise RuntimeError("A fresh disarmed heartbeat is required for the stationary check.")
        await observe(link)
        result["parameters"] = await read_parameters(link, (*X500_BASELINE, "RCMAP_THROTTLE", "FS_THR_VALUE"))
        channel = result["parameters"].get("RCMAP_THROTTLE")
        if channel is not None and 1 <= channel <= 18:
            result["parameters"].update(await read_parameters(link, (f"RC{channel}_{field}"
                                                   for field in ("MIN", "MAX", "REVERSED"))))
        else:
            channel = None
        result["takeoff_parameters"] = await read_parameters(link, BENCH_FLOAT_PARAMETERS, floats=True)
        fields = (link.latest.get("AUTOPILOT_VERSION") or (0, {}))[1]
        result["firmware"] = firmware_version(fields)
        result["firmware_commit"] = firmware_commit(fields)
        result["firmware_matches_baseline"] = (
            result["firmware"], result["firmware_commit"]
        ) == (FIRMWARE, FIRMWARE_COMMIT)
        result["parameter_comparison"] = {
            key: {"observed": result["parameters"][key], "baseline": value}
            for key, value in X500_BASELINE.items() if result["parameters"][key] != value
        }
        print(f"Keep the X500 still and disarmed with the throttle low for {seconds:g} seconds.", flush=True)
        started = time.monotonic()
        recording = True
        deadline = started + seconds
        stable_since, rows = None, []
        if gps_condition != "any":
            result["bench_prearm"] = {"gps_condition": gps_condition, "condition_matched": False,
                                      "request": "Waiting for the selected GPS condition", "messages": []}
        while True:
            now = time.monotonic()
            state = snapshot(link, result["parameters"])
            result.update(state)
            rows.append(bench_sample(link, started, state, channel))
            if state["armed"]:
                result["error"] = "Stationary check stopped when an armed heartbeat was received."
                break
            bench = result.get("bench_prearm")
            if bench and not bench["condition_matched"] and state["armed"] is False and gps_condition_matches(
                state["gps_fix_type"], gps_condition
            ):
                bench["condition_matched"] = True
                bench["fix_at_request"] = state["gps_fix_type"]
                bench["mode_at_request"] = state["mode"]
                first_message = len(link.status_text)
                request_started = time.monotonic()
                try:
                    await link.command(RUN_PREARM_CHECKS, timeout=2)
                    bench["request"] = "Accepted"
                except asyncio.TimeoutError:
                    bench["request"] = "No acknowledgement"
                except RuntimeError as error:
                    bench["request"] = str(error)
            if observation_ready(state):
                stable_since = stable_since if stable_since is not None else now
            else:
                stable_since = None
            if now >= deadline:
                break
            await asyncio.sleep(0.25)
        recording = False
        result["receive_timing"] = {name: stream_timing(times) for name, times in arrivals.items()}
        result["gps_prearm_observed"] = (observation_ready(state) and stable_since is not None and
                                         now - stable_since >= 3)
        result["stationary"] = bench_summary(rows, seconds, result["parameters"], channel)
        if result.get("bench_prearm", {}).get("condition_matched"):
            result["bench_prearm"]["messages"] = [message for message in link.status_text[first_message:]
                                                   if isinstance(message, str)]
            result["bench_prearm"]["fresh_health_after_request"] = (
                link.latest.get("SYS_STATUS", (0, {}))[0] > request_started
                and state["checks"]["normal_prearm_health_bit"] is not None)
        result["observed_ready"] = (not result.get("error") and result["gps_prearm_observed"] and
                                    all(value is True for value in result["stationary"]["checks"].values()))
        if gps_condition != "any":
            result["observed_ready"] = (not result.get("error") and result["bench_prearm"]["condition_matched"]
                                        and result["bench_prearm"]["request"] == "Accepted"
                                        and gps_condition_matches(state["gps_fix_type"], gps_condition)
                                        and state["mode"] == result["bench_prearm"]["mode_at_request"]
                                        and result["bench_prearm"]["fresh_health_after_request"]
                                        and state["checks"]["normal_prearm_health_bit"] is True
                                        and result["parameters"].get("ARMING_SKIPCHK") == 0)
        with (folder / "telemetry.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    except Exception as error:
        result["error"] = str(error) or type(error).__name__
    finally:
        if watch:
            watch.cancel()
            await asyncio.gather(watch, return_exceptions=True)
        result["status_text"] = link.status_text
        link.close()
        path = folder / "preflight.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print_report(result, path)
    return result["observed_ready"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", required=True)
    parser.add_argument("--seconds", type=float, default=35)
    parser.add_argument("--planned-altitude", type=float, default=1.5)
    parser.add_argument("--gps-condition", choices=("any", "locked", "unlocked"), default="any")
    args = parser.parse_args()
    if not args.address.startswith("serial:///dev/serial/by-id/"):
        parser.error("Select the USB Pixhawk from the lab launcher")
    if not 3 <= args.seconds <= 180 or not 0.1 <= args.planned_altitude <= 10:
        parser.error("Use a 3–180 second observation window and a 0.1–10 m altitude reference")
    raise SystemExit(0 if asyncio.run(check(args.address, args.seconds, args.planned_altitude,
                                            args.gps_condition)) else 2)


if __name__ == "__main__":
    main()
