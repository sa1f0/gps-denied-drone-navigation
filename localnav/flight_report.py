"""Sum up one recorded flight: path, vision against GPS, height sensor, battery and warnings.

It only reads the recording. GPS is the comparison here, and its own error is a metre or more over minutes, so
a small difference is good news and a large one needs a look, not a verdict.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np

from .dataset import downward_range_m

NEEDED = ('"HEARTBEAT"', '"LOCAL_POSITION_NED"', '"SYS_STATUS"', '"STATUSTEXT"', '"DISTANCE_SENSOR"', '"GPS_RAW_INT"')
SERIOUS = 4                  # STATUSTEXT severity 4 is a warning, lower numbers are worse.


def rows(path):
    if path.is_file():
        with path.open(encoding="utf-8") as file:
            for line in file:
                # Most lines are attitude and IMU. Skipping them unread makes long flights quick.
                if path.name != "telemetry.jsonl" or any(name in line for name in NEEDED):
                    try:
                        yield json.loads(line)
                    except ValueError:
                        continue


def load(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def thin(points, most=400):
    keep = points[::max(1, math.ceil(len(points) / most))]
    return [[round(float(v), 3) for v in p] for p in keep]


def make_report(folder):
    folder = Path(folder)
    result, session = load(folder / "result.json"), load(folder / "session.json")
    place, battery, sensor, texts, sats, armed, modes = [], [], [], [], [], [], []
    for r in rows(folder / "telemetry.jsonl"):
        t, name, f = r.get("received_monotonic_ns", 0) / 1e9, r.get("message"), r.get("fields") or {}
        if name == "LOCAL_POSITION_NED":
            place.append((t, f["x"], f["y"], -f["z"]))
        elif name == "HEARTBEAT" and f.get("autopilot") == 3:
            armed.append((t, bool(int(f.get("base_mode") or 0) & 128)))
        elif name == "SYS_STATUS" and 0 < (f.get("voltage_battery") or 0) < 65535:
            battery.append((t, f["voltage_battery"] / 1000))
        elif name == "DISTANCE_SENSOR":
            sensor.append((t, downward_range_m(f)))
        elif name == "GPS_RAW_INT":
            sats.append((t, f.get("satellites_visible")))
        elif name == "STATUSTEXT" and (f.get("severity") or 0) <= SERIOUS:
            texts.append((t, str(f.get("text"))))
    if not place and (folder / "flight.csv").is_file():
        with (folder / "flight.csv").open(encoding="utf-8") as file:
            place = [(float(r["seconds"]), float(r["north_m"]), float(r["east_m"]), float(r["height_m"])) for r in csv.DictReader(file)
                     if all(r.get(k) for k in ("seconds", "north_m", "east_m", "height_m"))]
            armed = [(place[0][0], True), (place[-1][0], False)] if place else []
    if not place:
        raise RuntimeError("This recording has no Pixhawk position, so there is nothing to report.")

    on = [t for t, state in armed if state]
    begin, end = (on[0], on[-1]) if on else (place[0][0], place[-1][0])
    during = lambda series: [r for r in series if begin - .5 <= r[0] <= end + .5]
    flight = np.array(during(place) or place)
    before = [r[3] for r in place if r[0] <= begin][-20:]
    ground = float(np.median(before or flight[:3, 3]))
    height = flight[:, 3] - ground
    report = dict(folder=folder.name, flew=bool(on), simulated=bool(session.get("simulation")), seconds=round(end - begin, 1), max_height_m=round(float(height.max()), 2),
                  distance_m=round(float(np.hypot(*np.diff(flight[::max(1, len(flight) // 400), 1:3], axis=0).T).sum()), 1),
                  gps_path=thin(flight[:, 1:3]), vision_path=[], warnings=[], rows=[])
    say, warn = lambda name, value, ok=None: report["rows"].append(dict(name=name, value=value, ok=ok)), report["warnings"].append
    if result:
        say("Mission", {True: "Landed by itself", False: "Ended early"}[bool(result.get("landed_and_disarmed"))], bool(result.get("landed_and_disarmed")))
        for key in ("error", "hold_problem"):
            if result.get(key):
                warn(str(result[key]))
        if result.get("held_s"):
            say("Flew on vision" if result.get("search") else "Held on vision", f"{result['held_s']:.0f} s")
        if result.get("search"):
            say(*crosshair(result))

    vision(folder, flight, begin, end, report, say, warn)

    if sensor:
        # Out of reach, the sensor mostly sends nothing at all, so what counts is time without a fresh reading.
        good = np.array([begin, *(t for t, metres in during(sensor) if metres is not None and begin <= t <= end), end])
        gaps = np.maximum(0, np.diff(good) - .35)
        share, longest = 1 - gaps.sum() / max(end - begin, 1e-6), gaps.max()
        say("Height sensor worked", f"{100 * share:.0f}% of the time, longest gap {longest:.1f} s", bool(longest < .5))
        if longest > 2:
            warn(f"The height sensor was silent for up to {longest:.0f} s. A vision hold stops after 2 s without height.")
    volts = during(battery)
    if volts:
        values = [v for _, v in volts]
        say("Battery", f"{values[0]:.1f} V at the start, {min(values):.1f} V at the lowest")
    seen = [s for _, s in during(sats) if s is not None and s != 255]
    if seen:
        say("GPS satellites", f"{min(seen)}–{max(seen)}", min(seen) >= 10)
    for t, text in sorted(dict((text, (t, text)) for t, text in reversed(during(texts))).values()):
        warn(f"{max(0, t - begin):.0f} s: {text}")
    if not on:
        warn("The drone was never armed in this recording.")
    report["warnings"] = report["warnings"][:30]
    return report


def crosshair(result):
    search = result["search"]
    first = next((s for s in search.get("states", []) if s["state"] == "FOUND"), None)
    if not search.get("place_ne_m"):
        return "Crosshair", "None in the whole area" if search["state"] == "MISSING" else "Not found before the flight ended", None
    north, east = search["place_ne_m"]
    after = f"Found after {first['t'] - result['vision_started_s']:.0f} s, " if first and result.get("vision_started_s") is not None else ""
    return "Crosshair", (f"{after}{abs(north):.2f} m {'north' if north >= 0 else 'south'} and {abs(east):.2f} m "
                         f"{'east' if east >= 0 else 'west'} of where the search began"), search["state"] in ("DONE", "OVER")


def vision(folder, flight, begin, end, report, say, warn):
    """Compare the camera's path with GPS, lined up at the first moment both are known."""
    flow = [r for r in rows(folder / "flow.jsonl") if begin - .5 <= r["seconds"] <= end + .5]
    if not flow:
        return
    measured = np.array([r["quality"] >= 0 for r in flow])
    say("Vision gave a position", f"{100 * measured.mean():.0f}% of pictures", bool(measured.mean() > .9))
    if measured.sum() < 10:
        return warn("Vision hardly worked in this flight.")
    t = np.array([r["seconds"] for r in flow])[measured]
    seen = np.array([[r["north_m"], r["east_m"]] for r in flow])[measured]
    gps = np.column_stack([np.interp(t, flight[:, 0], flight[:, k]) for k in (1, 2)])
    seen = seen - np.median(seen[:10], axis=0) + np.median(gps[:10], axis=0)
    apart = np.linalg.norm(seen - gps, axis=1)
    report["vision_path"] = thin(seen)
    report["apart"] = thin(np.column_stack([t - begin, apart]))
    say("Vision against GPS", f"{np.median(apart):.2f} m typical, {np.percentile(apart, 95):.2f} m at 95%", bool(np.percentile(apart, 95) < .5))
    events = list(rows(folder / "events.jsonl"))
    holds = [(e["t"], events[i + 1]["t"] if i + 1 < len(events) else end) for i, e in enumerate(events) if e.get("event") == "holding on vision"]
    held = np.any([(t >= a) & (t <= b) for a, b in holds], axis=0) if holds else np.zeros(len(t), bool)
    if held.sum() > 10:
        moved = np.linalg.norm(gps[held] - gps[held][0], axis=1)
        say("Moved during the vision hold", f"{moved.max():.2f} m at most, by GPS", bool(moved.max() < .5))
    slam = [e for e in events if e.get("event") == "slam"]
    if slam:
        used = [e for e in slam if e.get("action") in ("used", "repeated")]
        say("SLAM", f"{len(slam)} answers, {len(used)} used, {slam[-1].get('photos', 0)} photos in its map")
        if used:
            say("SLAM moved the position", f"{max(math.hypot(*e['correction_m']) for e in used):.2f} m at most")
    if any(e.get("event") == "slam_error" for e in events):
        warn("SLAM had errors. The flight continued on optical flow.")
    resets = max(r["resets"] for r in flow) - min(r["resets"] for r in flow)
    if resets:
        warn(f"Vision lost its place and started again {resets} time{'s' * (resets != 1)}.")
