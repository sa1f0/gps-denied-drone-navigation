"""Check the whole drone on the ground in a few seconds. It only reads: nothing is armed, moved or changed.

`run_check` looks at everything at the same time and returns rows for the app. `HandsOn` follows the sticks, the
mode switch and the drone while the pilot moves them by hand, and ticks off what it has seen.
"""
import asyncio
from datetime import datetime
import json
import math
import re
import shutil
import subprocess
import time

from . import flight_modes
from .flow_runtime import QUALITY_MIN, VISION_PARAMETERS
from .x500_preflight import (EKF_BLOCKED, EKF_REQUIRED, FIRMWARE, FIRMWARE_COMMIT, MODES, RC_RECEIVER_BIT, RUN_PREARM_CHECKS, X500_EKF,
                             firmware_commit, firmware_version, sensor_health)

WATCH_S = 4.
# In these versions the throttle can jump between nothing and full when strong vibration switches the vibration
# protection on. Fixed in 4.7.3, ArduPilot pull request 34607. We saw it in simulation: scripts/run_vibration_sitl.py.
THROTTLE_FAULT, NEWER = ("4.7.0", "4.7.1", "4.7.2"), "4.7.3"
THROTTLE_WORDS = f"With strong vibration, this version's throttle can jump between nothing and full. ArduPilot fixed it in {NEWER}. Update before the next flight, then fly a short GPS hover first."
CELLS = 4                       # The X500 flies on a 4-cell battery.
SENSORS = (("Gyroscopes", 1), ("Accelerometers", 2), ("Compass", 4), ("Barometer", 8), ("GPS receiver", 32), ("Position filter", 1 << 21), ("Flight log", 1 << 24))
# These change by themselves from one start to the next, so they say nothing about the setup.
CHANGING = re.compile(r"STAT_.*|BARO\d?_GND_PRESS|BARO_GND_TEMP|BARO_ALT_OFFSET|INS_?\w*GYR\d?_?OFFS_\w|INS_GYR\d?OFFS_\w|INS\d?_(GYR|ACC)\d?_CALTEMP|"
                      r"MIS_TOTAL|FENCE_TOTAL|RALLY_TOTAL|MOT_THST_HOVER|COMPASS_DEC|SR\d_.*|MAV\d+_(RAW_SENS|EXT_STAT|RC_CHAN|RAW_CTRL|POSITION|EXTRA\d|PARAMS|ADSB)|STKT_VERSION")
AXES = (("Right stick, left and right", "ROLL"), ("Right stick, up and down", "PITCH"), ("Left stick, up and down", "THROTTLE"), ("Left stick, left and right", "YAW"))


def row(group, name, level, detail, fix=""):
    """Level is good, warn (fine for some flights), bad, or none (not measured)."""
    return dict(group=group, name=name, level=level, detail=detail, fix="" if level == "good" else fix)


def differences(good, now):
    """Settings that are not as they were in the saved good state: (name, then, now)."""
    names = sorted(n for n in {*good, *now} if not CHANGING.fullmatch(n))
    return [(n, good.get(n), now.get(n)) for n in names
            if good.get(n) is None or now.get(n) is None or not flight_modes.same(good[n], now[n])]


def good_file(output):
    return output / "pixhawk_settings" / "known_good.json"


def load_good(output):
    try:
        found = json.loads(good_file(output).read_text(encoding="utf-8"))
        return found if found.get("values") else None
    except (OSError, ValueError):
        return None


def save_good(output, values, firmware):
    """Remember every setting as good. An older file stays beside the new one."""
    path = good_file(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        path.replace(path.with_name(f"known_good_until_{datetime.now():%Y%m%d_%H%M%S_%f}.json"))
    path.write_text(json.dumps(dict(saved=f"{datetime.now():%Y-%m-%d %H:%M}", firmware=firmware, values=values), indent=1, sort_keys=True), encoding="utf-8")


def pi_rows(temperature, free_bytes, throttled):
    yield row("Pi", "Temperature", "none" if temperature is None else "good" if temperature < 70 else "warn" if temperature < 80 else "bad",
              "Not known" if temperature is None else f"{temperature:.0f} °C", "Let it cool. Above 80 °C the Pi slows down.")
    yield row("Pi", "Free space", "good" if free_bytes > 8e9 else "warn" if free_bytes > 3e9 else "bad", f"{free_bytes / 1e9:.0f} GB",
              "Copy recordings to the PC and delete them on the Pi. It needs 3 GB to record.")
    if throttled is None:
        yield row("Pi", "Power supply", "none", "Not known")
    else:
        yield row("Pi", "Power supply", "bad" if throttled & 1 else "warn" if throttled & (1 << 16) else "good",
                  "Voltage too low now" if throttled & 1 else "Was too low since the start" if throttled & (1 << 16) else "Steady",
                  "Use a supply that gives 5 V and 5 A to the Pi. Low voltage can restart it in flight.")


def camera_rows(camera):
    """`camera` is None when it is off, else dict(error, rate_hz, wanted_hz, points, sharpness, lens_position, calibrated)."""
    if camera is None:
        return [row("Camera", "Camera", "warn", "Off", "Start it on the Camera page. Flights on vision need it.")]
    if camera["error"]:
        return [row("Camera", "Camera", "bad", "Stopped", str(camera["error"]))]
    rate, wanted, points, lens = camera["rate_hz"], camera["wanted_hz"], camera["points"], camera["lens_position"]
    brightness = camera.get("brightness")
    # In the dark, the camera's noise looks like hundreds of good points.
    dark = brightness is not None and brightness < 25
    return [row("Camera", "Pictures", "good" if rate >= .85 * wanted else "warn" if rate >= 10 else "bad", f"{rate:.0f} of {wanted:.0f} per second",
                "A long shutter or a hot Pi slows the camera."),
            row("Camera", "Focus", "good" if lens is not None else "warn", "Fixed" if lens is not None else "Not fixed", "Focus once and lock it on the Camera page."),
            row("Camera", "Detail in the picture", "none" if points is None else "good" if points >= 200 and not dark else "warn",
                "Not known" if points is None else "Too dark" if dark else f"{points} points", "Give it more light, a longer shutter or more gain." if dark else "Aim for 200 points. On the ground the picture is often blurred, so lift the drone to flying height."),
            row("Camera", "Lens calibration", "good" if camera["calibrated"] else "warn", "In use" if camera["calibrated"] else "None",
                "Calibrate the lens on the Camera page before flying on vision.")]


def pixhawk_rows(link, seen):
    beat = link.fresh("HEARTBEAT", 2.5)
    if beat is None:
        yield row("Pixhawk", "Connection", "bad", "No heartbeat", "Check the USB cable, then look for the Pixhawk again on Setup.")
        return
    gap = seen["gap_s"]
    yield row("Pixhawk", "Connection", "good" if gap < .3 else "warn" if gap < 1 else "bad", f"Longest gap {1000 * gap:.0f} ms", "Check the USB cable and its plugs.")
    about = (link.latest.get("AUTOPILOT_VERSION") or (0, {}))[1]
    version, commit = firmware_version(about), firmware_commit(about)
    if version is None:
        yield row("Pixhawk", "Firmware", "none", "Not known", "Run the check again.")
    elif version in THROTTLE_FAULT:
        yield row("Pixhawk", "Firmware", "bad", version, THROTTLE_WORDS)
    elif version == FIRMWARE:
        same = not commit or commit.startswith(FIRMWARE_COMMIT)
        yield row("Pixhawk", "Firmware", "good" if same else "warn", version + ("" if same else ", another build"),
                  "" if same else "This isn't the official build our simulations used. Install the official one with QGroundControl.")
    else:
        yield row("Pixhawk", "Firmware", "warn", version, f"Our simulations used {FIRMWARE}, and the app only flies on vision with that version for now. Fly a short GPS hover before anything else.")
    status = link.fresh("SYS_STATUS", 3) or {}
    for name, bit in SENSORS:
        ok = sensor_health(status, bit)
        yield row("Sensors", name, {True: "good", False: "bad", None: "none"}[ok], {True: "Working", False: "Problem", None: "Not reported"}[ok],
                  "Check the memory card in the Pixhawk." if name == "Flight log" else "See the Pixhawk's own messages below.")
    distance = seen["range_m"]
    yield row("Sensors", "Height sensor", "good" if distance is not None else "warn", f"{distance:.2f} m" if distance is not None else "No reading",
              "On the ground it may be too close to measure. Lift the drone and look again.")
    failed = seen["prearm"]
    healthy = sensor_health(status, 1 << 28)
    if failed:
        for text in failed[:6]:
            yield row("Pixhawk's own checks", text, "bad", "")
    else:
        yield row("Pixhawk's own checks", "Ready to arm", {True: "good", False: "bad", None: "none"}[healthy],
                  {True: "Passed", False: "Not passed", None: "Not known"}[healthy], "It gave no reason. Look at Messages on the Logs page.")
    mode = MODES.get(beat["custom_mode"], beat["custom_mode"])
    yield row("Pixhawk", "Flight mode", "good", str(mode))


def still_rows(seen):
    if seen["samples"] < 10:
        yield row("At rest", "Movement", "none", "Not measured", "The Pixhawk sent too little. Run the check again.")
        return
    yield row("At rest", "Level", "good" if seen["tilt_deg"] < 5 else "warn", f"{seen['tilt_deg']:.1f}° from level", "Put the drone on flat ground. If it already is, calibrate the level in QGroundControl.")
    quiet = seen["turn_deg"] < 1.5
    yield row("At rest", "Angles steady", "good" if quiet else "bad", f"Moved {seen['turn_deg']:.1f}°", "Don't touch the drone during the check. If nobody did, calibrate the gyroscopes.")
    for name, value, limit in (("Height steady", seen["height_span_m"], .25), ("Position steady", seen["place_span_m"], .4)):
        yield row("At rest", name, "none" if value is None else "good" if value <= limit else "warn", "Not known" if value is None else f"Moved {100 * value:.0f} cm",
                  "Wait a minute for GPS and the barometer to settle, then check again.")


def flight_rows(link):
    gps, flags = link.fresh("GPS_RAW_INT", 2.5) or {}, (link.fresh("EKF_STATUS_REPORT", 2) or {}).get("flags")
    fix, sats, eph = gps.get("fix_type"), gps.get("satellites_visible"), gps.get("eph")
    hdop = eph / 100 if eph is not None and eph < 65535 else None
    ok = fix is not None and fix >= 3 and (sats or 0) >= 10 and hdop is not None and hdop <= 1.4
    yield row("GPS", "Reception", "none" if fix is None else "good" if ok else "warn" if fix >= 3 else "bad",
              "Not known" if fix is None else f"{sats} satellites, spread {hdop:.1f}" if hdop is not None else f"{sats} satellites",
              "Go outside with open sky and wait a minute or two.")
    ready = flags is not None and flags & EKF_REQUIRED == EKF_REQUIRED and not flags & EKF_BLOCKED
    yield row("GPS", "Position estimate", "none" if flags is None else "good" if ready else "bad", "Not known" if flags is None else "Ready" if ready else "Not ready",
              "It needs good GPS and a steady drone first.")


def radio_rows(link, values):
    status, rc = link.fresh("SYS_STATUS", 3) or {}, link.fresh("RC_CHANNELS", 1.5) or {}
    if not sensor_health(status, RC_RECEIVER_BIT) or not rc.get("chancount"):
        yield row("Transmitter", "Signal", "bad", "Not seen", "Switch the transmitter on.")
        return
    yield row("Transmitter", "Signal", "good", "Connected")
    uncalibrated, off = [], []
    for name, function in AXES:
        stick = stick_position(rc, values, function)
        if stick is None:
            uncalibrated.append(name)
        elif abs(stick - (-1 if function == "THROTTLE" else 0)) > .1:
            off.append(name)
    yield row("Transmitter", "Calibration", "bad" if uncalibrated else "good", "Missing" if uncalibrated else "Every stick", "Calibrate the radio in QGroundControl.")
    if not uncalibrated:
        yield row("Transmitter", "Sticks at rest", "good" if not off else "warn", "Yes" if not off else ", ".join(off),
                  "Let the sticks go and hold the throttle all the way down. If they are, set the trims to the middle.")
    wrong = flight_modes.switch_problem(values)
    slots = [flight_modes.BY_NUMBER.get(int(values[n])) for n in flight_modes.THREE if values.get(n) is not None]
    yield row("Transmitter", "Mode switch", "bad" if wrong else "good", ", ".join(m.title if m else "?" for m in slots) or "Not known", wrong or "")


def stick_position(rc, values, function):
    """-1 to 1 for a stick, or None without a sensible calibration."""
    channel = values.get(f"RCMAP_{function}")
    if channel is None:
        return None
    low, middle, high, back = (values.get(f"RC{int(channel)}_{part}") for part in ("MIN", "TRIM", "MAX", "REVERSED"))
    pwm = rc.get(f"chan{int(channel)}_raw") or 0
    if None in (low, high) or high - low < 300 or not 750 <= pwm <= 2250:
        return None
    if function == "THROTTLE" or middle is None or not low < middle < high:
        middle = (low + high) / 2
    value = (pwm - middle) / (high - middle if pwm > middle else middle - low)
    return max(-1.1, min(1.1, -value if back else value))


def setting_rows(values, camera_frd):
    if not values:
        yield row("Settings", "Read from the Pixhawk", "bad", "Nothing arrived", "Run the check again.")
        return
    wrong = [f"{n} is {show(values.get(n))}, needs {v}" for n, v in X500_EKF.items() if values.get(n) != v]
    yield row("Settings", "Frame and GPS", "bad" if wrong else "good", "Not right" if wrong else "Right", "; ".join(wrong))
    skipped = values.get("ARMING_SKIPCHK")
    yield row("Settings", "Checks before arming", "good" if skipped == 0 else "none" if skipped is None else "bad", "All on" if skipped == 0 else "Not known" if skipped is None else "Some are off",
              "Set ARMING_SKIPCHK to 0.")
    throttle, ekf = values.get("FS_THR_ENABLE"), values.get("FS_EKF_ACTION")
    yield row("Settings", "Lost transmitter", "good" if throttle else "bad", "Handled" if throttle else "Nothing happens", "Set FS_THR_ENABLE, for example to 1 for return to launch.")
    yield row("Settings", "Lost position", "good" if ekf else "bad", "Handled" if ekf else "Nothing happens", "Set FS_EKF_ACTION, for example to 1 for land.")
    empty = [name for name, keys in (("accelerometers", ("INS_ACCOFFS_X", "INS_ACCOFFS_Y", "INS_ACCOFFS_Z")), ("compass", ("COMPASS_OFS_X", "COMPASS_OFS_Y", "COMPASS_OFS_Z")))
             if all(not values.get(k) for k in keys)]
    yield row("Settings", "Sensor calibrations", "bad" if empty else "good", f"Missing: {', '.join(empty)}" if empty else "Done", "Calibrate them in QGroundControl.")
    wrong = [f"{n} is {show(values.get(n))}, needs {v}" for n, v in (*VISION_PARAMETERS.items(), ("VISO_QUAL_MIN", QUALITY_MIN)) if values.get(n) != v]
    wrong += [f"VISO_POS_{axis} is {show(values.get(f'VISO_POS_{axis}'))}, needs {place:g}" for axis, place in zip("XYZ", camera_frd)
              if values.get(f"VISO_POS_{axis}") is None or abs(values[f"VISO_POS_{axis}"] - place) > .005]
    yield row("Settings", "Flying on vision", "warn" if wrong else "good", "Not set up" if wrong else "Set up", "; ".join(wrong) + ". GPS missions don't need this.")
    script = values.get("STKT_VERSION")
    yield row("Settings", "Stick takeover on the Pixhawk", "good" if script else "warn", "Running" if script else "Not running",
              "Without it, the Pi still does the takeover while it is connected. See docs/hardware/stick_takeover.md.")


def show(value):
    return "missing" if value is None else f"{value:g}"


async def watch(link, seconds=WATCH_S):
    """Look at the drone for a few seconds and note how much moved."""
    angles, places, gap, distance = [], [], 0., None
    end, last = time.monotonic() + seconds, None
    while time.monotonic() < end:
        received, a = link.latest.get("ATTITUDE", (None, {}))
        if received is not None:
            gap = max(gap, time.monotonic() - received)
            if received != last and all(isinstance(a.get(k), (int, float)) for k in ("roll", "pitch", "yaw")):
                angles.append((a["roll"], a["pitch"], a["yaw"]))
            last = received
        place = link.fresh("LOCAL_POSITION_NED", 1)
        if place and all(isinstance(place.get(k), (int, float)) for k in "xyz"):
            places.append((place["x"], place["y"], place["z"]))
        distance = range_m(link) or distance
        await asyncio.sleep(.04)
    turn = tilt = 0.
    if angles:
        first = angles[0]
        turn = max(abs(math.remainder(v - f, 2 * math.pi)) for a in angles for v, f in zip(a, first))
        tilt = max(math.hypot(a[0], a[1]) for a in angles)
    return dict(gap_s=gap if last is not None else math.inf, samples=len(angles), turn_deg=math.degrees(turn), tilt_deg=math.degrees(tilt), range_m=distance,
                height_span_m=max(p[2] for p in places) - min(p[2] for p in places) if places else None,
                place_span_m=max(math.dist(p[:2], places[0][:2]) for p in places) if places else None)


def range_m(link):
    d = link.fresh("DISTANCE_SENSOR", 1)
    if d and d.get("orientation") == 25 and d.get("signal_quality") != 1 and d["min_distance"] <= d["current_distance"] <= d["max_distance"]:
        return d["current_distance"] / 100
    return None


async def prearm_messages(link):
    """Ask the Pixhawk to run its own checks now and collect what it complains about. This doesn't arm it."""
    before = len(link.status_text)
    try:
        await link.command(RUN_PREARM_CHECKS, [0.] * 7, timeout=2)
    except (RuntimeError, asyncio.TimeoutError):
        pass
    await asyncio.sleep(2)
    texts = [str(t) for t in link.status_text[before:] if t and "prearm" in str(t).lower()]
    return list(dict.fromkeys(re.sub(r"^PreArm:\s*", "", t) for t in texts))


async def ask_version(link):
    if "AUTOPILOT_VERSION" not in link.latest:
        try:
            await link.command(512, [148, 0, 0, 0, 0, 0, 0], timeout=2)
        except (RuntimeError, asyncio.TimeoutError):
            pass


def power_state():
    """The Pi's own record of low voltage, or None where that doesn't exist."""
    try:
        text = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout
        return int(text.strip().split("=")[1], 16)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


async def run_check(link, parameters, output, *, camera, camera_frd=(0., 0., 0.), temperature=None):
    """Everything at once. `link` may be None, then only the Pi and the camera are checked. `camera()` is asked at the end."""
    begun = time.monotonic()
    power = asyncio.to_thread(power_state)
    if link is None:
        throttled, _ = await asyncio.gather(power, asyncio.sleep(1.5))
        seen, values = None, {}
    else:
        async def settings():
            await ask_version(link)
            return await parameters.read_all()
        throttled, seen, prearm, values = await asyncio.gather(power, watch(link), prearm_messages(link), settings())
        seen["prearm"] = prearm
    rows = [*pi_rows(temperature() if temperature else None, shutil.disk_usage(output if output.exists() else ".").free, throttled), *camera_rows(camera())]
    changed, good = None, load_good(output)
    if link is None:
        rows.append(row("Pixhawk", "Connection", "bad", "Not connected", "Plug in its USB cable and connect it on Setup."))
    else:
        rows += [*pixhawk_rows(link, seen), *still_rows(seen), *flight_rows(link), *radio_rows(link, values), *setting_rows(values, camera_frd)]
        if values and good:
            changed = differences(good["values"], values)
            rows.append(row("Settings", "Same as your saved good state", "good" if not changed else "warn", "Yes" if not changed else f"{len(changed)} differ",
                            "Look at the list. If you meant these changes, save the new state as good after a good flight."))
        elif values:
            rows.append(row("Settings", "Same as your saved good state", "none", "Nothing saved yet", "After a good flight, press Save these settings as good."))
    counts = {level: sum(r["level"] == level for r in rows) for level in ("good", "warn", "bad", "none")}
    return dict(rows=rows, counts=counts, seconds=round(time.monotonic() - begun, 1), settings_read=len(values), changed=changed,
                good_saved=good and good.get("saved")), values


class HandsOn:
    """Ticks off each stick, switch position and movement once it has really been seen."""
    REACH, TILT, TURN, LIFT = .9, 15., 45., .4

    def __init__(self, values):
        self.values, self.done = values, {}
        self.ends = {function: [False, False] for _, function in AXES}
        self.slots, self.yaw, self.turned, self.low = set(), None, 0., None

    def update(self, link):
        """Returns rows of dict(name, ok, detail), and True once all are done."""
        rows = []

        def add(name, ok, detail):
            if ok:
                self.done.setdefault(name, detail)
            rows.append(dict(name=name, ok=name in self.done, detail=self.done.get(name, detail)))

        rc = link.fresh("RC_CHANNELS", 1.) or {}
        for name, function in AXES:
            stick, ends = stick_position(rc, self.values, function), self.ends[function]
            if stick is not None:
                ends[0] |= stick <= -self.REACH
                ends[1] |= stick >= self.REACH
            add(name, all(ends), "Both ends reached" if all(ends) else "No signal" if stick is None else f"{100 * stick:+.0f}%, move it to both ends")
        channel = self.values.get("FLTMODE_CH")
        slot = flight_modes.switch_position(rc.get(f"chan{int(channel)}_raw")) if channel else None
        if slot:
            self.slots.add(slot)
        add("Mode switch, all three positions", len(self.slots) >= 3, f"{min(3, len(self.slots))} of 3 seen")
        a = link.fresh("ATTITUDE", 1.) or {}
        roll, pitch, yaw = (math.degrees(a[k]) if isinstance(a.get(k), (int, float)) else None for k in ("roll", "pitch", "yaw"))
        known = None not in (roll, pitch, yaw)
        level = known and max(abs(roll), abs(pitch)) < 10
        add("Tilt it to the right", known and self.TILT < roll < 80, f"{roll:+.0f}° to the right" if known else "No angles")
        add("Tilt its nose down", known and -80 < pitch < -self.TILT, f"{-pitch:+.0f}° nose down" if known else "No angles")
        if level:
            if self.yaw is not None:
                self.turned += math.remainder(yaw - self.yaw, 360)
            self.yaw = yaw
        elif known:
            self.yaw = yaw
        add("Turn it to the right, kept level", self.turned > self.TURN, f"{self.turned:+.0f}° to the right")
        distance, place = range_m(link), link.fresh("LOCAL_POSITION_NED", 1) or link.fresh("GLOBAL_POSITION_INT", 1) or {}
        height = -place["z"] if isinstance(place.get("z"), (int, float)) else place["relative_alt"] / 1000 if "relative_alt" in place else None
        words, ok = "No height" if None in (distance, height) else "Keep it level", False
        if level and None not in (distance, height):
            if self.low is None or distance < self.low[0]:
                self.low = distance, height
            by_sensor, by_pressure = distance - self.low[0], height - self.low[1]
            ok = by_sensor >= self.LIFT and abs(by_sensor - by_pressure) <= .3
            words = f"Height sensor {by_sensor:.2f} m, Pixhawk {by_pressure:.2f} m"
        add("Lift it by half a metre", ok, words)
        return rows, all(r["ok"] for r in rows)
