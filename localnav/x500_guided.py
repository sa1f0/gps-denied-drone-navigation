"""GPS-backed campus test routes. The pilot owns mode selection and takeover."""

import argparse
import asyncio
import csv
from datetime import datetime, timezone
from html import escape
import json
import math
from pathlib import Path
import signal
from statistics import median
from tempfile import TemporaryDirectory
import time

from .mavlink import Link, position_target
from .x500_preflight import MODES, RC_RECEIVER_BIT, observation_ready, observe, read_parameters, sensor_health, snapshot
from .guided_camera import GuidedCamera, load_ok, measure_link, write_hud

GUIDED, ALT_HOLD, LAND, ARMED = 4, 2, 9, 128
MIN_HEIGHT, MAX_HEIGHT, MAX_DISTANCE = 1.5, 5.0, 8.0
ARRIVAL_RADIUS = 0.45
STREAMS = ((1, 4), (24, 4), (29, 5), (30, 8), (32, 10), (33, 10), (65, 20), (193, 5), (242, 1), (245, 4))
INCIDENT_MESSAGES = {"HEARTBEAT", "SYS_STATUS", "STATUSTEXT", "COMMAND_ACK", "RC_CHANNELS",
                     "GPS_RAW_INT", "EKF_STATUS_REPORT", "EXTENDED_SYS_STATE", "AUTOPILOT_VERSION"}
FIELDS = ("seconds", "phase", "leg", "mode", "armed", "gps_fix", "hdop", "ekf_flags",
          "north_m", "east_m", "height_m", "cross_track_m", "target_distance_m", "satellites",
          "ground_speed_m_s", "climb_m_s", "roll_deg", "pitch_deg", "yaw_deg", "pressure_height_change_m")


class MissionStopped(RuntimeError):
    pass


class TelemetryPending(MissionStopped):
    """A short telemetry gap can recover without re-enabling a stopped route."""


def route_offsets(pattern, distance, yaw):
    points = ((2, 0), (2, 2), (0, 2), (0, 0)) if pattern == "square" else ((distance, 0), (0, 0))
    return [(n * math.cos(yaw) - e * math.sin(yaw), n * math.sin(yaw) + e * math.cos(yaw))
            for n, e in points]


def cross_track(point, start, end):
    dn, de = end[0] - start[0], end[1] - start[1]
    return abs(dn * (point[1] - start[1]) - de * (point[0] - start[0])) / math.hypot(dn, de)


def relative_height(message):
    return message["relative_alt"] / 1000 if message else None


def flight_heartbeat(link):
    heartbeat = link.fresh("HEARTBEAT", 3.0)
    if not heartbeat:
        raise TelemetryPending("Waiting for fresh Pixhawk heartbeat.")
    if heartbeat.get("autopilot") != 3 or heartbeat.get("type") != 2:
        raise MissionStopped("The selected FC did not identify itself as an ArduCopter quadrotor.")
    return heartbeat


def navigation(link, params):
    if any(link.fresh(message, maximum) is None for message, maximum in
           (("GPS_RAW_INT", 2.5), ("EKF_STATUS_REPORT", 2), ("LOCAL_POSITION_NED", 1.1), ("GLOBAL_POSITION_INT", 1.1))):
        raise TelemetryPending("Waiting for fresh GPS, EKF and position messages.")
    state = snapshot(link, params)
    gates = state["checks"]
    if not (gates["gps_3d_fix"] and gates["gps_hdop_within_limit"] is True
            and gates["ekf_position_healthy"] and gates["fresh_local_position"]):
        raise MissionStopped("GPS/EKF navigation checks failed. Pilot take over if airborne.")
    local = link.fresh("LOCAL_POSITION_NED", 1.1)
    height = relative_height(link.fresh("GLOBAL_POSITION_INT", 1.1))
    if (not local or not all(math.isfinite(local.get(key, math.nan)) for key in ("x", "y", "z", "vx", "vy", "vz"))
            or height is None):
        raise MissionStopped("Position or relative altitude is stale or invalid.")
    return local, height, state


def require_guided(link, *, armed):
    heartbeat = flight_heartbeat(link)
    if heartbeat.get("custom_mode") != GUIDED:
        mode = heartbeat.get("custom_mode")
        raise MissionStopped(f"GUIDED is no longer selected. Pixhawk reports {MODES.get(mode, mode)}.")
    if bool(heartbeat["base_mode"] & ARMED) != armed:
        raise MissionStopped("Unexpected arming state.")
    if heartbeat.get("system_status") in (5, 6, 7, 8):
        raise MissionStopped("Pixhawk reports a critical or emergency state.")
    return heartbeat


def preflight(link, params, pilot=None):
    require_guided(link, armed=False)
    local, height, state = navigation(link, params)
    landed = link.fresh("EXTENDED_SYS_STATE", 1.2) or {}
    radio = link.fresh("RC_CHANNELS", 1.2) or {}
    if not (observation_ready(state) and state["fresh_home_message"]):
        raise MissionStopped("Wait for Pixhawk pre-arm health and a fresh home position.")
    if landed.get("landed_state") != 1 or not radio.get("chancount"):
        raise MissionStopped("The Pixhawk must report on-ground and a live RC input.")
    if pilot:
        pilot.require_neutral()
    speed = math.hypot(local["vx"], local["vy"])
    if abs(height) > 0.5 or speed > 0.35:
        raise MissionStopped(f"On the ground, the Pixhawk reads a height of {height:.1f} m and a speed of {speed:.1f} m/s. Leave the "
                             "aircraft stationary at its home position. Changing air pressure can also cause this: wait and try again.")
    return local, height


async def stable_preflight(link, params, *, seconds=5, timeout=80, pilot=None):
    """Estimate a stationary launch reference and let valid telemetry warm up."""
    deadline = time.monotonic() + timeout
    window = []
    last_notice = -math.inf
    last_issue = "Collecting stationary samples."
    while time.monotonic() < deadline:
        now = time.monotonic()
        heartbeat = link.fresh("HEARTBEAT", 3)
        if heartbeat and heartbeat.get("base_mode", 0) & ARMED:
            raise MissionStopped("The vehicle armed outside this test. Use the transmitter.")
        try:
            local, height = preflight(link, params, pilot)
        except MissionStopped as error:
            window.clear()
            last_issue = str(error)
        else:
            pressure = (link.fresh("SCALED_PRESSURE", 1.5) or {}).get("press_abs")
            if not isinstance(pressure, (int, float)) or not math.isfinite(pressure) or pressure <= 0:
                pressure = None
            window.append((now, local["x"], local["y"], height, pressure))
            if window[-1][0] - window[0][0] >= seconds:
                _, north, east, heights, pressures = zip(*window)
                n0, e0, h0 = median(north), median(east), median(heights)
                spread = max(math.hypot(n - n0, e - e0) for n, e in zip(north, east))
                height_span = max(heights) - min(heights)
                pressures = [p for p in pressures if p is not None]
                if spread <= 0.40 and height_span <= 0.30:
                    return {"origin_ne_m": (n0, e0), "ground_height_m": h0, "xy_spread_m": spread,
                            "height_span_m": height_span, "pressure_hpa": median(pressures) if pressures else None,
                            "pressure_span_hpa": max(pressures) - min(pressures) if pressures else None,
                            "sample_count": len(window)}
                last_issue = f"Waiting for the estimator to settle. Position spread {spread:.2f} m, height span {height_span:.2f} m."
                window.pop(0)
            else:
                last_issue = "Collecting stationary samples."
        if now - last_notice >= 4:
            print(last_issue, flush=True)
            last_notice = now
        await asyncio.sleep(0.20)
    raise MissionStopped(f"Preflight did not stabilize. {last_issue}")


async def with_link_grace(readout, timeout=5):
    deadline = time.monotonic() + timeout
    announced = False
    while True:
        try:
            return readout()
        except TelemetryPending as issue:
            if time.monotonic() >= deadline:
                raise MissionStopped(f"Telemetry still unavailable. {issue} Pilot take over.") from issue
            if not announced:
                print(f"{issue} Mission output paused.", flush=True)
                announced = True
            await asyncio.sleep(0.12)


async def record_armed_video(camera, link, result, finish):
    startup = asyncio.create_task(camera.start())
    try:
        while not finish.is_set():
            hb = link.fresh("HEARTBEAT", 1.6) or {}
            if not hb.get("base_mode", 0) & ARMED:
                break
            if startup.done():
                startup.result()
                if camera.process.returncode is not None:
                    break
            await asyncio.sleep(.05)
    except Exception as error:
        result["camera_error"] = str(error) or type(error).__name__
    finally:
        startup.cancel()
        await asyncio.gather(startup, return_exceptions=True)
        result["camera_recording"] = await camera.close()


def incident_log(directory):
    stream = (directory / "events.jsonl").open("w", encoding="utf-8", buffering=1)

    def record(event, **fields):
        stream.write(json.dumps(dict(event=event, monotonic_ns=time.monotonic_ns(), unix_ns=time.time_ns(),
                                     **fields)) + "\n")

    def receive(name, fields, received_ns):
        if name in INCIDENT_MESSAGES:
            record("fc_message", message=name, fields=fields, received_monotonic_ns=received_ns)

    return stream, record, receive


STICK_MOVED = .15      # Of the stick's travel. In our flight logs a resting stick stays within .02.
STICK_CENTRED = .1
THROTTLE_CENTRED = .2   # Many throttle sticks have no spring, so allow a little more.
THROTTLE_STILL_MS = 700
# Modes in which a computer flies: Auto, Guided, Return, Circle, Land, Brake, Avoid, Guided without GPS, Smart return,
# Follow and Auto return. In all others the sticks already fly the drone. The Pixhawk script has the same list.
AUTOMATIC = frozenset((3, 4, 6, 7, 9, 17, 19, 20, 21, 23, 27))


class PilotTakeover:
    """Hand control to the pilot when any stick really moves, in GUIDED or while our own landing runs.

    Roll, pitch and yaw count from their centre. The Pixhawk only arms with the throttle fully down, so
    the pilot raises it to the middle during takeoff. Throttle counts once it has rested there. A move
    must show in two radio messages in a row, so one bad message can't end a flight.
    """
    states = 3, 4           # Pixhawk states in which it acts: standing by and active.

    def __init__(self, link, calibration, result, record):
        self.link, self.calibration, self.result, self.record = link, calibration, result, record
        self.requested = self.landing = self.supervising = False
        self.throttle_rest = self.throttle_still = None

    @classmethod
    async def configured(cls, link, result, record):
        mapping = await read_parameters(link, ("RCMAP_ROLL", "RCMAP_PITCH", "RCMAP_YAW", "RCMAP_THROTTLE"))
        channels = tuple(mapping.values())
        if any(not isinstance(ch, int) or not 1 <= ch <= 18 for ch in channels) or len(set(channels)) != 4:
            raise MissionStopped("Could not verify which channels the Pixhawk uses for the sticks.")
        limits = await read_parameters(link, tuple(f"RC{ch}_{part}" for ch in channels for part in ("MIN", "TRIM", "MAX", "REVERSED")))
        calibration = {}
        for axis, channel in zip(("roll", "pitch", "yaw", "throttle"), channels):
            low, mid, high = (limits[f"RC{channel}_{part}"] for part in ("MIN", "TRIM", "MAX"))
            if axis == "throttle" and None not in (low, high):
                mid = (low + high) // 2      # Its TRIM is usually the lowest position.
            if None in (low, mid, high) or not (750 <= low <= mid - 150 and mid + 150 <= high <= 2250):
                raise MissionStopped(f"Calibrate transmitter {axis} on the Pixhawk before running a route.")
            calibration[axis] = (channel, low, mid, high)
        result["rc_throttle_reversed"] = bool(limits[f"RC{channels[3]}_REVERSED"])
        result["rc_calibration"] = mapping | limits
        return cls(link, calibration, result, record)

    def radio(self):
        status = self.link.fresh("SYS_STATUS", .8) or {}
        rc = self.link.fresh("RC_CHANNELS", .25) or {}
        stamp = rc.get("time_boot_ms")
        if sensor_health(status, RC_RECEIVER_BIT) is not True or not isinstance(stamp, int):
            return None
        values = {}
        for axis, (channel, low, mid, high) in self.calibration.items():
            raw = rc.get(f"chan{channel}_raw")
            if rc.get("chancount", 0) < channel or not isinstance(raw, int) or not 750 <= raw <= 2250:
                return None
            values[axis] = (raw - mid) / (high - mid if raw >= mid else mid - low)
        return stamp, values

    def require_neutral(self, armed=False):
        radio = self.radio()
        if radio is None:
            raise MissionStopped("Waiting for calibrated, healthy RC stick telemetry.")
        if any(abs(value) > STICK_CENTRED for axis, value in radio[1].items() if axis != "throttle"):
            raise MissionStopped("Let go of the roll, pitch and yaw sticks before launch.")
        if not armed and self.up(radio[1].get("throttle", -1.)) > -.9:
            raise MissionStopped("Put the throttle stick all the way down before launch. The Pixhawk won't arm otherwise.")

    def up(self, throttle):
        return -throttle if self.result.get("rc_throttle_reversed") else throttle

    def moved(self, values, landing, stamp):
        """Which sticks the pilot has moved, with the direction of each."""
        found = {axis: value for axis, value in values.items() if axis != "throttle" and abs(value) >= STICK_MOVED}
        if "throttle" in values:
            now = values["throttle"]
            if self.throttle_rest is None:
                if abs(now) > THROTTLE_CENTRED or self.throttle_still is None or abs(now - self.throttle_still[1]) > .03:
                    self.throttle_still = stamp, now
                elif (stamp - self.throttle_still[0]) % 2**32 >= THROTTLE_STILL_MS:
                    self.throttle_rest = now
            else:
                change = now - self.throttle_rest
                # Pilots lower the throttle as the drone lands. Only pushing it up means "don't land".
                # Settling closer to the middle is not a takeover.
                if (self.up(change) if landing else abs(change)) >= STICK_MOVED and abs(now) > abs(self.throttle_rest):
                    found["throttle"] = change
        return found

    def steering(self, heartbeat):
        """True while this program is flying the drone, so taking over makes sense."""
        mode = heartbeat.get("custom_mode")
        if mode == LAND and self.landing:
            return (self.link.fresh("EXTENDED_SYS_STATE", 1.2) or {}).get("landed_state") != 1
        return mode == GUIDED

    async def intent(self):
        previous = None
        while True:
            heartbeat = self.link.fresh("HEARTBEAT", 1.5) or {}
            radio = self.radio() if self.steering(heartbeat) else None
            if radio is None or heartbeat.get("system_status") not in self.states:
                previous = None
            elif previous is None or radio[0] != previous[0]:
                stamp, values = radio
                now = self.moved(values, heartbeat.get("custom_mode") == LAND, stamp)
                if previous and 0 < (stamp - previous[0]) % 2**32 <= 200:
                    axes = [axis for axis, value in now.items() if value * previous[1].get(axis, 0.) > 0]
                    if axes:
                        self.requested = True
                        intent = {"axes": axes, "normalized_sticks": values, "fc_time_boot_ms": stamp}
                        self.record("pilot_stick_takeover", **intent)
                        return intent
                previous = stamp, now
            await asyncio.sleep(.025)

    async def handoff(self, intent):
        summary = self.result["pilot_takeover"] = intent | {"requested_mode": "ALT_HOLD", "confirmed": False}
        heartbeat = self.link.fresh("HEARTBEAT", 1.5) or {}
        flying = heartbeat.get("custom_mode")
        if (self.steering(heartbeat) and heartbeat.get("base_mode", 0) & ARMED
                and heartbeat.get("system_status") in self.states and self.radio() is not None):
            for summary["attempts"] in (1, 2, 3):       # A lost message must not leave the pilot without control.
                self.record("command_requested", command=176, target_mode=ALT_HOLD)
                try:
                    await self.link.command(176, [1, ALT_HOLD, 0, 0, 0, 0, 0], timeout=.6)
                except (RuntimeError, asyncio.TimeoutError) as error:
                    summary["command_error"] = str(error) or type(error).__name__
                else:
                    self.record("command_acknowledged", command=176)
                deadline = time.monotonic() + 1.5
                while time.monotonic() < deadline and "observed_mode" not in summary:
                    observed = (self.link.fresh("HEARTBEAT", 1.5) or {}).get("custom_mode")
                    if observed is not None and observed != flying:
                        summary["observed_mode"] = MODES.get(observed, observed)
                        summary["confirmed"] = observed == ALT_HOLD
                    await asyncio.sleep(.05)
                if "observed_mode" in summary:
                    break
        else:
            summary["command_skipped"] = "The FC was disarmed, changed mode, or reported unavailable or unhealthy control data."
        self.record("pilot_handoff_outcome", **summary)
        if summary["confirmed"]:
            raise MissionStopped("Pilot stick takeover confirmed. The pilot is flying in Alt Hold.")
        raise MissionStopped("Pilot stick takeover stopped the route. Confirm control with the transmitter's mode switch.")

    async def supervise(self, route):
        route_task = asyncio.create_task(route)
        intent_task = asyncio.create_task(self.intent())
        self.supervising = True
        try:
            done, _ = await asyncio.wait((route_task, intent_task), return_when=asyncio.FIRST_COMPLETED)
            if intent_task in done:
                route_task.cancel()
                await asyncio.gather(route_task, return_exceptions=True)
                await self.handoff(intent_task.result())
            return route_task.result()
        finally:
            self.supervising = False
            route_task.cancel()
            intent_task.cancel()
            await asyncio.gather(route_task, intent_task, return_exceptions=True)


class StickGuard(PilotTakeover):
    """The same takeover whenever no mission of ours is running: in every mode where a computer flies.

    The pilot may choose such a mode while still holding a stick over. So a stick counts only after it has been
    back in its middle since then. `busy()` says that a mission is watching the sticks itself.
    """
    states = 3, 4, 5        # Also after a failsafe, such as a return because of a low battery.
    SWITCHED_S = 1.2        # The mode in the last heartbeat may be this old after the pilot moved a switch.

    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.mode, self.centred, self.others, self.switched_at = None, set(), None, -math.inf

    def steering(self, heartbeat):
        mode = heartbeat.get("custom_mode")
        if mode != self.mode:
            if self.mode not in AUTOMATIC:
                self.centred, self.throttle_rest, self.throttle_still = set(), None, None
            self.mode = mode
        if mode not in AUTOMATIC or not heartbeat.get("base_mode", 0) & ARMED:
            return False
        return (self.link.fresh("EXTENDED_SYS_STATE", 1.2) or {}).get("landed_state") in (2, 3, 4)

    def radio(self):
        found = super().radio()
        rc, sticks = self.link.fresh("RC_CHANNELS", .25) or {}, {channel for channel, *_ in self.calibration.values()}
        others = [rc.get(f"chan{i}_raw") or 0 for i in range(1, 17) if i not in sticks]
        if self.others and any(abs(a - b) > 80 for a, b in zip(others, self.others)):
            self.switched_at = time.monotonic()
        self.others = others
        return found if time.monotonic() - self.switched_at > self.SWITCHED_S else None

    def moved(self, values, landing, stamp):
        self.centred |= {axis for axis, value in values.items() if abs(value) <= STICK_CENTRED}
        found = super().moved(values, landing, stamp)
        return {axis: value for axis, value in found.items() if axis == "throttle" or axis in self.centred or self.mode == GUIDED}

    async def watch(self, busy, tell):
        while True:
            looking = asyncio.create_task(self.intent())
            try:
                while not looking.done() and not busy():
                    await asyncio.wait((looking,), timeout=.1)
                if looking.done() and not busy():
                    try:
                        await self.handoff(looking.result())
                    except MissionStopped as outcome:
                        tell(str(outcome))
            finally:
                looking.cancel()
                await asyncio.gather(looking, return_exceptions=True)
            self.requested = False
            await asyncio.sleep(.1)


class Flight:
    def __init__(self, link, params, writer, result, *, pilot=None, record=None, on_armed=None):
        self.link, self.params = link, params
        self.writer, self.result = writer, result
        self.start_time = time.monotonic()
        self.origin = None
        self.track = []
        self.pressure_zero = None
        self.pilot, self.record, self.on_armed = pilot, record, on_armed

    def check_takeover(self):
        if self.pilot and self.pilot.requested:
            raise MissionStopped("Pilot stick input stopped the route.")

    async def command(self, number, params=None):
        self.check_takeover()
        if self.record:
            self.record("command_requested", command=number, phase=self.result["phase"], params=params)
        await self.link.command(number, params, timeout=4)
        if self.record:
            self.record("command_acknowledged", command=number, phase=self.result["phase"])

    def log(self, phase, heartbeat, local, height, state, leg=None, error=None, distance=None):
        attitude = self.link.fresh("ATTITUDE", 0.8) or {}
        roll, pitch, yaw = tuple(attitude.get(key) for key in ("roll", "pitch", "yaw"))
        pressure = (self.link.fresh("SCALED_PRESSURE", 1.5) or {}).get("press_abs")
        pressure_delta = (44330 * (1 - (pressure / self.pressure_zero) ** 0.190295)
                          if self.pressure_zero and isinstance(pressure, (int, float))
                          and math.isfinite(pressure) and pressure > 0 else None)
        n, e = (local["x"] - self.origin[0], local["y"] - self.origin[1]) if local else (None, None)
        self.writer.writerow(dict(seconds=round(time.monotonic() - self.start_time, 3), phase=phase, leg=leg,
            mode=heartbeat.get("custom_mode"), armed=bool(heartbeat["base_mode"] & ARMED),
            gps_fix=state["gps_fix_type"], hdop=state["gps_hdop"], ekf_flags=state["ekf_flags"],
            north_m=n, east_m=e, height_m=height, cross_track_m=error, target_distance_m=distance,
            satellites=state["satellites"], ground_speed_m_s=math.hypot(local["vx"], local["vy"]) if local else None,
            climb_m_s=-local["vz"] if local else None, roll_deg=math.degrees(roll) if roll is not None else None,
            pitch_deg=math.degrees(pitch) if pitch is not None else None,
            yaw_deg=math.degrees(yaw) % 360 if yaw is not None else None, pressure_height_change_m=pressure_delta))

    def sample(self, phase, leg=None, start=None, end=None):
        self.check_takeover()
        heartbeat = require_guided(self.link, armed=True)
        local, height, state = navigation(self.link, self.params)
        n, e = local["x"] - self.origin[0], local["y"] - self.origin[1]
        error = cross_track((n, e), start, end) if leg else None
        distance = math.hypot(n - end[0], e - end[1]) if leg else None
        self.log(phase, heartbeat, local, height, state, leg, error, distance)
        return n, e, height, local, error, distance

    async def arm_and_takeoff(self, height, reference=None):
        local, ground_height = preflight(self.link, self.params, self.pilot)
        yaw = (self.link.fresh("ATTITUDE", 0.8) or {}).get("yaw")
        if yaw is None or not math.isfinite(yaw):
            raise MissionStopped("Launch heading is unavailable.")
        self.origin = tuple(reference["origin_ne_m"]) if reference else (local["x"], local["y"])
        self.pressure_zero = reference.get("pressure_hpa") if reference else None
        if reference and abs(ground_height - reference["ground_height_m"]) > 0.30:
            raise MissionStopped("Relative altitude changed after recording the ground reference.")
        ground_height = reference["ground_height_m"] if reference else ground_height
        if math.dist(self.origin, (local["x"], local["y"])) > 0.45:
            raise MissionStopped("The aircraft moved after the ground reference was recorded.")
        self.log("pre-arm", flight_heartbeat(self.link), local, ground_height, snapshot(self.link, self.params))
        self.result.update(origin_ne_m=self.origin, heading_deg=math.degrees(yaw), phase="arming")
        await self.command(400, [1, 0, 0, 0, 0, 0, 0])
        deadline = time.monotonic() + 4
        while not (await with_link_grace(lambda: flight_heartbeat(self.link)))["base_mode"] & ARMED:
            if time.monotonic() >= deadline:
                raise MissionStopped("Arm acknowledgement was received, but no armed heartbeat followed.")
            require_guided(self.link, armed=False)
            await asyncio.sleep(0.1)
        require_guided(self.link, armed=True)
        navigation(self.link, self.params)
        if self.pilot:
            self.pilot.require_neutral(armed=True)
        if self.on_armed:
            self.on_armed()
        self.result["phase"] = "takeoff"
        started = time.monotonic()
        await self.command(22, [0, 0, 0, 0, 0, 0, height])
        settled = None
        while time.monotonic() - started <= 20:
            n, e, actual_height, position, _, _ = await with_link_grace(lambda: self.sample("takeoff"))
            elapsed = time.monotonic() - started
            if actual_height - ground_height >= 0.20:
                self.result.setdefault("liftoff_estimate_s", round(elapsed, 2))
            if elapsed > 7 and "liftoff_estimate_s" not in self.result:
                raise MissionStopped("The altitude estimate did not rise after takeoff. Pilot take over.")
            if math.hypot(n, e) > 1.5 or actual_height > height + 1.0:
                raise MissionStopped("Takeoff exceeded the drift or altitude limit. Pilot take over.")
            if abs(actual_height - height) <= 0.30 and abs(position["vz"]) < 0.35:
                settled = settled if settled is not None else time.monotonic()
                if time.monotonic() - settled >= 1:
                    self.result["takeoff_settled_s"] = round(elapsed, 2)
                    return yaw, position["z"] + actual_height - height
            else:
                settled = None
            await asyncio.sleep(0.2)
        raise MissionStopped("Takeoff did not settle at the requested height. Pilot take over.")

    async def fly_leg(self, number, start, end, yaw, down, goal_height):
        length = math.dist(start, end)
        speed = 0.45
        started = time.monotonic()
        progress_time = 0.0
        last_send = None
        settled = None
        errors, heights, gaps = [], [], []
        self.result["phase"] = f"leg {number}"
        while time.monotonic() - started <= length / speed + 12:
            n, e, height, position, error, distance = await with_link_grace(
                lambda: self.sample("route", number, start, end))
            self.track.append((n, e))
            errors.append(error)
            heights.append(abs(height - goal_height))
            if error > 1.0 or abs(height - goal_height) > 0.8:
                raise MissionStopped(f"Leg {number} exceeded the route tracking limit. Pilot take over.")
            now = time.monotonic()
            progress_time += min(0.24, now - last_send) if last_send is not None else 0.0
            fraction = min(1.0, (progress_time + 0.4) * speed / length)
            target = [start[i] + (end[i] - start[i]) * fraction for i in range(2)]
            # Prevent a lagging vehicle from receiving a distant target.
            if math.dist((n, e), target) > 1.2:
                raise MissionStopped(f"Leg {number} is falling behind. Pilot take over.")
            fields = position_target(target[0] + self.origin[0], target[1] + self.origin[1], down)
            fields["type_mask"] &= ~1024  # Include yaw.
            fields["yaw"] = yaw
            self.check_takeover()
            await asyncio.wait_for(self.link.send("SET_POSITION_TARGET_LOCAL_NED", fields), 0.8)
            if last_send is not None:
                gaps.append(now - last_send)
            last_send = now
            if fraction == 1 and distance <= ARRIVAL_RADIUS and math.hypot(position["vx"], position["vy"]) <= 0.35:
                settled = settled if settled is not None else now
                if now - settled >= 0.8:
                    ordered = sorted(errors)
                    self.result["legs"].append(dict(leg=number, from_ne_m=start, to_ne_m=end,
                        max_cross_track_m=max(errors), p95_cross_track_m=ordered[math.ceil(0.95 * len(ordered)) - 1],
                        max_height_error_m=max(heights), end_offset_m=distance,
                        max_setpoint_gap_ms=1000 * max(gaps, default=0)))
                    return
            else:
                settled = None
            await asyncio.sleep(0.2)
        raise MissionStopped(f"Leg {number} did not settle. Pilot take over.")

    async def land(self):
        require_guided(self.link, armed=True)
        navigation(self.link, self.params)
        self.result["phase"] = "landing"
        if self.pilot:
            self.pilot.landing = True
        await self.command(21)
        deadline = time.monotonic() + 35
        while time.monotonic() < deadline:
            heartbeat = await with_link_grace(lambda: flight_heartbeat(self.link))
            if heartbeat["custom_mode"] not in (GUIDED, LAND):
                raise MissionStopped("The pilot or autopilot took over during landing.")
            state = snapshot(self.link, self.params)
            self.log("landing", heartbeat, self.link.fresh("LOCAL_POSITION_NED", 0.8),
                     state["relative_altitude_m"], state)
            landed = (self.link.fresh("EXTENDED_SYS_STATE", 1.2) or {}).get("landed_state")
            if heartbeat["custom_mode"] == LAND and landed == 1 and not heartbeat["base_mode"] & ARMED:
                self.result["landed_and_disarmed"] = True
                return
            await asyncio.sleep(0.2)
        raise MissionStopped("Landing and disarm were not confirmed. Check the aircraft.")


def write_summary(folder, result, track):
    (folder / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    rows = "".join("<tr>" + "".join(f"<td>{value:.2f}</td>" for value in
        (leg["leg"], leg["max_cross_track_m"], leg["p95_cross_track_m"], leg["max_height_error_m"],
         leg["end_offset_m"], leg["max_setpoint_gap_ms"])) + "</tr>" for leg in result["legs"])
    plot = json.dumps({"track": track, "plan": [(0, 0)] + result.get("route_ne_m", [])}, allow_nan=False)
    offset = result.get("return_offset_m")
    return_text = f"{offset:.2f} m" if offset is not None else "Unavailable"
    csv_link = '<a href="trajectory.csv">Telemetry CSV</a> · ' if (folder / "trajectory.csv").exists() else ""
    (folder / "drift.html").write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>X500 flight review</title><style>body{{font:16px system-ui;max-width:850px;margin:28px auto;padding:0 16px;color:#183143}}
td,th{{padding:8px 10px;text-align:left;border-bottom:1px solid #dce5e8}}canvas{{max-width:100%;height:auto}}</style>
<h1>X500 {escape(result['pattern'])} flight review</h1>
<p>{escape(result.get('error', 'Completed and disarmed' if result['landed_and_disarmed'] else 'Incomplete'))}</p>
<p>Requested height {result['height_m']:.1f} m · Return offset {return_text}</p>
<p>Drift uses the Pixhawk EKF position estimate. The plot needs independent ground truth to establish actual flight accuracy.</p>
<canvas id="route" width="610" height="440" aria-label="Planned and estimated flight paths"></canvas>
<table><tr><th>Leg</th><th>Peak cross-track m</th><th>P95 m</th><th>Peak height error m</th>
<th>Endpoint offset m</th><th>Largest send gap ms</th></tr>{rows}</table>
<p>{'<a href="hud.html">Onboard video and HUD</a> · ' if (folder / "hud.html").exists() else ''}{csv_link}<a href="result.json">Run details</a></p>
<script>
const data={plot};const canvas=document.getElementById('route'),ctx=canvas.getContext('2d');
const points=data.plan.concat(data.track);
const ns=points.map(p=>p[0]),es=points.map(p=>p[1]),n0=Math.min(...ns),e0=Math.min(...es);
const scale=Math.min(490/Math.max(2,Math.max(...es)-e0),345/Math.max(2,Math.max(...ns)-n0));
const xy=([n,e])=>[60+(e-e0)*scale,380-(n-n0)*scale];
ctx.font='15px system-ui';ctx.fillStyle='#183143';
ctx.fillText('North ↑   East →',60,23);ctx.fillText((60/scale).toFixed(1)+' m',62,430);
ctx.fillRect(60,406,60,2);
for(const [pts,color,label,y] of [[data.plan,'#12638a','Planned route',25],[data.track,'#ae4700','Pixhawk estimate',47]]){{
ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=2;ctx.beginPath();
pts.forEach((p,i)=>i?ctx.lineTo(...xy(p)):ctx.moveTo(...xy(p)));ctx.stroke();ctx.fillText(label,405,y);}}
</script></html>""", encoding="utf-8")


async def run_mission(address, pattern, height, distance, record_camera=False, focus=None, *,
                      record_flow=False, confirm=None, status=None):
    if record_flow and (pattern != "square" or record_camera or focus is None
                        or not math.isfinite(focus) or focus < 0):
        raise ValueError("Yaw capture requires the square, a measured fixed focus, and exclusive camera access.")
    output = Path("output/guided") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    journal, record, receive_incident = incident_log(output)
    flow, streams = None, STREAMS
    if record_flow:
        from .yaw_capture import FLOW_STREAMS, FRAME_RATE, YawCapture
        streams = tuple((dict(STREAMS) | dict(FLOW_STREAMS)).items())
        flow = YawCapture(output, focus, streams=streams)

    def receive(name, fields, received_ns):
        receive_incident(name, fields, received_ns)
        if flow:
            flow.receive(name, fields, received_ns)

    link = Link(message_callback=receive)
    result = {"utc": datetime.now(timezone.utc).isoformat(), "pattern": pattern, "height_m": height,
              "distance_m": 2.0 if pattern == "square" else distance,
              "legs": [], "phase": "preflight", "landed_and_disarmed": False}
    flight = None
    camera = GuidedCamera(output, focus) if record_camera else None
    camera_task = None
    camera_finish = asyncio.Event()
    broadcast = asyncio.create_task(status(link)) if status else None
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    handlers = []
    for name in ("SIGHUP", "SIGTERM"):
        if hasattr(signal, name):
            signum = getattr(signal, name)
            try:
                loop.add_signal_handler(signum, task.cancel)
            except NotImplementedError:
                break
            handlers.append(signum)
    try:
        print("Opening the Pixhawk MAVLink connection and requesting status streams.", flush=True)
        await link.connect(address, request_streams=False)
        await observe(link, streams)
        params = await read_parameters(link, ("AHRS_EKF_TYPE", "EK3_ENABLE", "EK3_SRC1_POSXY",
                                              "GPS_HDOP_GOOD", "ARMING_SKIPCHK", "FS_THR_ENABLE",
                                              "GUID_OPTIONS", "FS_GCS_ENABLE", "FS_OPTIONS", "FS_EKF_ACTION",
                                              "BATT_FS_LOW_ACT", "BATT_FS_CRT_ACT"))
        result["parameters"] = params
        record("parameters", values=params)
        if params["ARMING_SKIPCHK"] != 0 or not (params["FS_THR_ENABLE"] or 0) > 0:
            raise MissionStopped("Normal arming checks and an enabled RC failsafe are required.")
        guided_options = params["GUID_OPTIONS"]
        if guided_options is None or guided_options & (16 | 32 | 64):
            raise MissionStopped("GUID_OPTIONS is unavailable or selects a position controller incompatible with streamed targets.")
        pilot = await PilotTakeover.configured(link, result, record)
        record("rc_calibration", values=result["rc_calibration"])
        print("Waiting for a stable preflight. Keep GUIDED selected and the aircraft stationary.", flush=True)
        ground_reference = await stable_preflight(link, params, pilot=pilot)
        result["ground_reference"] = ground_reference
        await link.command(401, timeout=3)
        print(f"{pattern}: {result['distance_m']:.1f} m, {height:.1f} m height. Keep the transmitter's Alt Hold switch ready.",
              flush=True)
        print("Run after a successful AltHold checkout, in a clear area with the pilot holding the transmitter.")

        def still_disarmed():
            preflight(link, params, pilot)

        if flow:
            print("Checking camera and IMU recording load before asking to arm. Keep the aircraft still.", flush=True)
            camera_off = await measure_link(link, still_disarmed)
            await flow.start()
            started = time.monotonic()
            first_count = flow.counts["frames_saved"]
            camera_on = await measure_link(link, still_disarmed)
            observed_fps = (flow.counts["frames_saved"] - first_count) / (time.monotonic() - started)
            result["camera_timing"] = {"camera_off": camera_off, "camera_on": camera_on, "saved_fps": observed_fps}
            flow.require_ready()
            if not load_ok(camera_off, camera_off) or not load_ok(camera_on, camera_off) or observed_fps < FRAME_RATE / 2:
                raise MissionStopped("Yaw capture load check failed before arming. Review capture timing and the USB link.")
            print(f"Yaw capture ready. Saving frames at {observed_fps:.1f} fps during the load check.", flush=True)

        approved = (await confirm() if confirm else
                    (await asyncio.to_thread(input, "Type TAKEOFF to arm and launch: ")).strip() == "TAKEOFF")
        if not approved:
            raise MissionStopped("Launch cancelled.")
        if flow:
            flow.require_ready()
        if camera:
            print("Checking link timing with the camera off and on. Flight video starts on ARMED.", flush=True)

            camera_off = await measure_link(link, still_disarmed)
            result["camera_timing"] = {"camera_off": camera_off}
            with TemporaryDirectory(prefix="camera-load-", dir=output) as probe_folder:
                probe = GuidedCamera(Path(probe_folder), focus)
                probe.log = output / "camera_load_check.log"
                try:
                    await probe.start()
                    camera_on = await measure_link(link, still_disarmed)
                    result["camera_timing"]["camera_on"] = camera_on
                    print(f"ATTITUDE receive rate off {camera_off['received_hz']} Hz | on {camera_on['received_hz']} Hz",
                          flush=True)
                    if probe.process.returncode is not None or not load_ok(camera_off, camera_off) or not load_ok(camera_on, camera_off):
                        raise MissionStopped("Camera or telemetry timing check failed before arming. Review the report.")
                finally:
                    await probe.close()

        def start_flight_camera():
            nonlocal camera_task
            if camera:
                camera_task = asyncio.create_task(record_armed_video(camera, link, result, camera_finish))
                record("armed_camera_start_requested")

        with (output / "trajectory.csv").open("w", newline="", encoding="utf-8", buffering=1) as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            flight = Flight(link, params, writer, result, pilot=pilot, record=record, on_armed=start_flight_camera)
            result["trajectory_start_monotonic_ns"] = round(flight.start_time * 1e9)

            async def fly_route():
                heading, down = await flight.arm_and_takeoff(height, ground_reference)
                route = route_offsets(pattern, distance, heading)
                result["route_ne_m"] = route
                start = (0.0, 0.0)
                for number, end in enumerate(route, 1):
                    await flight.fly_leg(number, start, end, heading, down, height)
                    print(f"Leg {number} complete.", flush=True)
                    start = end
                result["return_offset_m"] = result["legs"][-1]["end_offset_m"]
                await flight.land()

            await pilot.supervise(fly_route())
    except (Exception, asyncio.CancelledError) as error:
        result["error"] = str(error) or type(error).__name__
        record("route_stopped", phase=result["phase"], error=result["error"])
        print(result["error"], flush=True)
        if result["phase"] != "preflight":
            print("Mission commands stopped. Pilot verify the vehicle state and take control with RC.", flush=True)
            if not isinstance(error, asyncio.CancelledError):
                await asyncio.sleep(2)
    finally:
        camera_finish.set()
        if broadcast:
            broadcast.cancel()
            await asyncio.gather(broadcast, return_exceptions=True)
        result["status_text"] = link.status_text
        link.close()
        if link.reader:
            await asyncio.gather(link.reader, return_exceptions=True)
        for signum in handlers:
            loop.remove_signal_handler(signum)
        journal.close()
        if camera_task:
            try:
                await camera_task
                if result.get("camera_recording") and result["camera_recording"]["video_saved"]:
                    alignment = camera.started - flight.start_time if camera.started is not None and flight else None
                    write_hud(output, alignment)
            except (OSError, ValueError, asyncio.TimeoutError) as error:
                result["camera_error"] = str(error) or type(error).__name__
        if flow:
            try:
                result["flow_dataset"] = await flow.close()
            except OSError as error:
                result["flow_dataset_error"] = str(error)
        write_summary(output, result, flight.track if flight else [])
        print(f"Flight review: {output / 'drift.html'}", flush=True)
    if not result["landed_and_disarmed"]:
        return False
    if flow:
        capture = result.get("flow_dataset") or {}
        if not capture.get("completed") or not capture.get("in_air_frames_with_data"):
            print("The route landed and disarmed. Yaw capture needs review.", flush=True)
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", required=True)
    parser.add_argument("--pattern", choices=("square", "line"), required=True)
    parser.add_argument("--height", type=float, required=True)
    parser.add_argument("--distance", type=float, default=2.0)
    recording = parser.add_mutually_exclusive_group()
    recording.add_argument("--record-camera", action="store_true")
    recording.add_argument("--record-flow", action="store_true", help="Save a square's timestamped JPEGs, yaw and IMU telemetry.")
    parser.add_argument("--focus", type=float)
    args = parser.parse_args()
    if not args.address.startswith("serial:///dev/serial/by-id/"):
        parser.error("Select the USB Pixhawk from the launcher.")
    if not MIN_HEIGHT <= args.height <= MAX_HEIGHT or not 1 <= args.distance <= MAX_DISTANCE:
        parser.error("Use a height of 1.5–5 m and an out-and-back distance of 1–8 m.")
    if args.focus is not None and (not math.isfinite(args.focus) or args.focus < 0):
        parser.error("Use a finite, nonnegative lens position.")
    if args.record_flow and (args.pattern != "square" or args.focus is None):
        parser.error("--record-flow requires --pattern square and a measured fixed --focus.")
    raise SystemExit(0 if asyncio.run(run_mission(args.address, args.pattern, args.height, args.distance,
                                                args.record_camera, args.focus, record_flow=args.record_flow)) else 2)


if __name__ == "__main__":
    main()
