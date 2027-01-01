"""Decisions about what to show, kept apart from the drawing so they can be tested."""

MISSIONS = {
    "hover": ("Hover", "Take off, hover on GPS, land.", ("height_m", "hold_s")),
    "line": ("Out and back", "Fly forward, return, land.", ("height_m", "distance_m")),
    "square": ("Square", "Fly a 2 × 2 m square, land.", ("height_m",)),
    "flow_hold": ("Vision hold", "Fly out on GPS, hold on the camera, land.", ("height_m", "distance_m", "hold_s")),
    "flow_line": ("Vision line", "Forward on the camera, land.", ("height_m", "distance_m", "hold_s")),
    "flow_square": ("Vision square", "A square on the camera, land.", ("height_m", "distance_m", "hold_s")),
    "search": ("Find crosshair", "Search on the camera, land on it.", ("height_m", "side_m", "hold_s", "map_all")),
}
ON_VISION = ("flow_hold", "flow_line", "flow_square", "search")
SEARCH_WORDS = dict(SEARCHING="Searching", GOING="Flying to the crosshair", OVER="Over the crosshair", MISSING="No crosshair found", DONE="Search finished")
STALE_S = 1.5
LINK_S = 3.
VISION_WORDS = {
    "missing_height": "No height reading", "missing_attitude": "No attitude from the Pixhawk", "too_low": "Too close to the ground",
    "too_little_texture": "Too little ground texture", "tilted": "Tilted too far", "keyframe": "Tracking",
    "first_frame": "Starting", "frame_to_frame": "Tracking", "relocalised": "Found its place again",
}


def fresh(telemetry, age_s):
    """True while both the laptop link and the Pixhawk's heartbeat are current."""
    beat = (telemetry or {}).get("heartbeat_age_s")
    return age_s is not None and age_s <= STALE_S and beat is not None and beat <= LINK_S


def checks(telemetry, age_s, state, mission):
    """Rows of (name, ok, detail). None means not known yet."""
    t = telemetry or {}
    live = fresh(t, age_s)
    known = lambda value: value if live else None
    fix, sats = t.get("gps_fix"), t.get("sats")
    rows = [
        ("Pixhawk", live, "Connected" if live else "Not connected"),
        ("GPS", known(fix is not None and fix >= 3), f"{sats if sats is not None else '—'} satellites" if live else "—"),
        ("Position estimate", known(t.get("ekf_ok")), ("Ready" if t.get("ekf_ok") else "Waiting") if live else "—"),
        ("Pixhawk's own checks", known(t.get("prearm")), ("Passed" if t.get("prearm") else "Not passed") if live else "—"),
        ("Transmitter", known(t.get("rc_ok")), ("Connected" if t.get("rc_ok") else "Not seen") if live else "—"),
        ("GUIDED mode", known(t.get("mode") == "GUIDED"), t.get("mode") or "—" if live else "—"),
    ]
    if mission in ON_VISION:
        settings = (state or {}).get("camera_settings") or {}
        camera = bool((state or {}).get("camera")) and not t.get("camera_error")
        lens = settings.get("lens_position")
        rows += [("Camera", camera, "Running" if camera else "Off"),
                 ("Fixed focus", camera and lens is not None, f"Set to {lens:.2f}" if lens is not None else "Not set")]
    return rows


def check_groups(rows):
    """Rows by group. Groups with problems come first, and inside a group the problems too."""
    rank = dict(bad=0, warn=1, none=2, good=3)
    groups = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    return sorted(((name, sorted(found, key=lambda r: rank[r["level"]])) for name, found in groups.items()), key=lambda g: rank[g[1][0]["level"]])


def check_summary(result):
    """(title, words, level) for the whole check."""
    c = result["counts"]
    took = f"{sum(c.values())} checks in {result['seconds']:.0f} s."
    if c["bad"]:
        return f"{c['bad']} problem{'s' * (c['bad'] != 1)} to fix", f"{took} Don't fly before the red lines are solved.", "bad"
    if c["warn"] or c["none"]:
        count = c["warn"] + c["none"]
        return f"No problems, {count} thing{'s' * (count != 1)} to look at", f"{took} Read the yellow and grey lines and decide.", "warn"
    return "Everything checked is good", f"{took} Motors and propellers are not part of this. Look at them yourself.", "good"


def headline(telemetry, age_s, connected, rows):
    """The one big status: (text, level). Level is good, warn, bad or idle."""
    t = telemetry or {}
    if not connected:
        return "Not connected", "idle"
    if age_s is None or age_s > STALE_S:
        return "No data from the Pi", "bad"
    if t.get("phase"):
        words = {"preflight": "Checking the drone", "confirm": "Waiting for you to launch"}.get(t["phase"], str(t["phase"]))
        return words[:1].upper() + words[1:], "good" if t.get("armed") else "warn"
    if not fresh(t, age_s):
        return ("Pixhawk link lost", "bad") if t.get("heartbeat_age_s") is not None else ("Pi connected, no Pixhawk", "warn")
    if t.get("armed"):
        return "Armed", "warn"
    missing = [name for name, ok, _ in rows if not ok]
    return ("Ready to fly", "good") if not missing else (f"Not ready: {missing[0].lower() if missing[0] not in ('GPS', 'GUIDED mode') else missing[0]}", "warn")


def vision_note(vision):
    """Short text and level for the camera picture."""
    if not vision:
        return None
    if vision["state"] == "tracking":
        return f"Tracking at {vision['rate_hz']}/s", "good"
    reason = vision.get("reason")
    words = VISION_WORDS.get(reason, str(reason or "waiting").replace("_", " ").capitalize())
    return ("Lost: " if vision["state"] == "lost" else "") + words, "bad" if vision["state"] == "lost" else "warn"


def slam_note(vision):
    """What SLAM is doing, for the camera picture. None when it is off."""
    slam = (vision or {}).get("slam")
    if not slam:
        return None
    if slam["state"] in ("stopped", "silent"):
        return "SLAM stopped. Flow continues alone", "warn"
    if slam["state"] == "waiting":
        return "SLAM is waiting for pictures", "warn"
    return f"SLAM: {slam['photos']} photos, corrects {100 * (slam.get('correction_m') or 0):.0f} cm", "good"


def focus_distance(lens):
    if lens is None:
        return "Not set"
    return "Far away" if lens < .05 else f"{1 / lens:.2f} m" if lens < 10 else f"{100 / lens:.0f} cm"


def plan_words(plan):
    name = MISSIONS[plan["pattern"]][0]
    parts = [f"{plan['height_m']:.1f} m high"]
    fields = MISSIONS[plan["pattern"]][2]
    if "side_m" in fields:
        parts.append(f"{plan['side_m']:.0f} × {plan['side_m']:.0f} m around the start")
        if plan.get("map_all"):
            parts.append("the whole area first")
    if "distance_m" in fields:
        parts.append(f"{plan['distance_m']:.1f} m " + ("on each side" if plan["pattern"] == "flow_square" else "forward"))
    if "hold_s" in fields:
        words = dict(search="over the crosshair", flow_line="hover at the end", flow_square="hover at the end")
        parts.append(f"{plan['hold_s']:.0f} s {words.get(plan['pattern'], 'hold')}")
    if plan.get("slam"):
        parts.append("SLAM corrects the drift" if plan["pattern"] in ON_VISION else "SLAM only watches")
    return f"{name}: " + ", ".join(parts)


# Debug page ----------------------------------------------------------------------------

# In the order ArduPilot's motor test uses: clockwise from the front right, for the X500's X frame.
MOTORS = {1: ("Front right", "counter-clockwise"), 2: ("Back right", "clockwise"), 3: ("Back left", "counter-clockwise"), 4: ("Front left", "clockwise")}


def motor_words(event):
    """(words, level) for what the motor test is doing or did."""
    stage = event["stage"]
    if stage == "checking":
        return "Checking that the drone stands still and may arm. This takes 5 seconds or more.", "none"
    if stage == "ready":
        return "Ready to arm in Guided. Press Arm now.", "warn"
    if stage == "turning":
        return "Now. Keep away from the motors.", "warn"
    if event.get("still_armed"):
        return "THE DRONE MAY STILL BE ARMED. Disarm it with the transmitter now. " + (event.get("error") or ""), "bad"
    if event.get("error"):
        return event["error"], "bad"
    if event["arm"]:
        count = event.get("motors_idled", 0)
        if count < 4:
            return f"It armed in Guided and disarmed again, but only {count} of 4 motors got power. MOT_SPIN_ARM sets how fast they idle.", "warn"
        return "It armed in Guided, all four motors got power, and it is disarmed again. All four should have turned slowly.", "good"
    name, way = MOTORS[event["motor"]]
    return (f"{name} got power for 0.8 s and the Pixhawk is disarmed again. "
            f"Seen from above, it should have turned {way}. If another motor turned, or the wrong way round, fix it before flying."), "good"


def gps_words(gps):
    """(title, details, level) for the GPS card."""
    parts = [f"{gps['satellites']} satellites" if gps["satellites"] is not None else None, f"spread {gps['spread']:.1f} (needs {gps['limit']:.1f} or less)" if gps["spread"] is not None else None,
             f"right to about {gps['accuracy_m']:.1f} m" if gps["accuracy_m"] else None]
    words = ", ".join(p for p in parts if p) or "Nothing received from the GPS."
    if gps["locked_after_s"] is not None:
        words += f". First lock {gps['locked_after_s']} s after this page opened"
    if gps["losses"]:
        words += f". Lost {gps['losses']} time{'s' * (gps['losses'] != 1)} since"
    return ("Locked" if gps["locked"] else "No lock yet") + f": {gps['fix']}", words + ".", "good" if gps["locked"] else "bad"


def room_words(free_mb, used_mb, seconds):
    """How long the Pi's card lasts, from what this recording has used so far."""
    if free_mb is None:
        return ""
    if used_mb is None or seconds < 5 or used_mb < 5:
        return f"{free_mb / 1000:.0f} GB free on the Pi."
    return f"{free_mb / 1000:.0f} GB free on the Pi, enough for about {max(0, (free_mb - 1500) / (used_mb / seconds) / 60):.0f} more minutes."


# Updating the Pixhawk ------------------------------------------------------------------

SETUP_GROUPS = {"safety": "Safety settings", "script": "Stick takeover on the Pixhawk", "vision": "Flying on vision"}


def setup_choices(plan):
    """For each part: its words, whether it can be chosen, and whether it is ticked at first."""
    about, script = plan["firmware"], plan["script"]
    if about["problem"]:
        firmware = (f"Firmware {about['now'] or ''}: can't be updated here", False, False)
    elif about["needed"]:
        firmware = (f"Firmware {about['now'] or 'missing'} → {about['to']}", True, True)
    else:
        firmware = (f"Firmware {about['now']} is right", False, False)
    found = dict(firmware=firmware)
    for key, name in SETUP_GROUPS.items():
        count = len(plan["groups"][key])
        copy = key == "script" and script["now"] != script["to"]
        words = " and ".join(([f"{count} change{'s' * (count != 1)}"] if count else []) + (["copy the script"] if copy else []))
        # Vision is a choice: with it on, the Pixhawk only arms while the Pi is connected.
        found[key] = (f"{name}: {words or 'already right'}", bool(words), bool(words) and key != "vision")
    return found


def setup_words(plan):
    if plan["rescue"]:
        return "This Pixhawk waits in its bootloader, because an update was interrupted. Install the firmware to bring it back. Your settings are still on it."
    return f"{plan['board'] or 'Unknown board'}, {plan['settings_read']} settings read. {plan['firmware']['problem'] or 'Nothing has changed yet.'}"


def setup_details(plan, chosen):
    value = lambda v: "missing" if v is None else f"{v:g}"
    rows = [f"{name}  {value(now)} → {value(needed)}   {why}" for key in chosen if key != "firmware" for name, now, needed, why in plan["groups"][key]]
    if "vision" in chosen:
        rows.append("With vision on, the Pixhawk only arms while the Pi runs and is connected in the app. Leave it off until you want to fly on vision.")
    return "\n".join(rows)


def setup_question(plan, chosen):
    choices = setup_choices(plan)
    return ("This changes the Pixhawk:\n\n" + "\n".join(f"•  {choices[k][0]}" for k in chosen) + "\n\nEvery setting is saved on the Pi first. "
            + ("Writing the firmware takes about a minute or two. Don't unplug anything. " if "firmware" in chosen else "") + "The Pixhawk restarts.\n\nAre the propellers off?")
