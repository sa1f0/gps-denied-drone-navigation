"""What still stops the drone from arming in Guided, live, with the reason for each line. This only reads.

The limits are the ones the missions use (x500_guided.preflight), so a line that is red here also stops a mission.
"""
import math
import time

from .quick_check import AXES, CELLS, row, stick_position
from .x500_guided import GUIDED, STICK_CENTRED
from .x500_preflight import MODES, PREARM, RC_RECEIVER_BIT, sensor_health

FIXES = {0: "No GPS receiver", 1: "No satellites fixed", 2: "2D only", 3: "3D", 4: "3D, corrected", 5: "RTK, rough", 6: "RTK, exact"}
# The position filter's flags, and what each one missing means.
NEEDED = ((1, "angles"), (2, "sideways speed"), (4, "climb rate"), (16, "position"), (32, "height"))
WRONG = ((128, "it is only guessing its position"), (1024, "it hasn't started"), (32768, "GPS jumped"))
GROUP = "Before arming"
SETTINGS = ("GPS_HDOP_GOOD", "BATT_MONITOR", *(f"RCMAP_{function}" for _, function in AXES))


async def read_settings(parameters):
    values = await parameters.read(list(SETTINGS))
    channels = [int(values[f"RCMAP_{f}"]) for _, f in AXES if values.get(f"RCMAP_{f}")]
    return values | await parameters.read([f"RC{c}_{part}" for c in channels for part in ("MIN", "TRIM", "MAX", "REVERSED")])


class Watcher:
    def __init__(self, values, clock=time.monotonic):
        self.values, self.clock, self.begun = values, clock, clock()
        self.locked_s, self.locked, self.losses = None, False, 0
        self.radio, self.radio_lost, self.radio_back = False, False, False
        self.reasons = []            # Why the Pixhawk itself refuses, in its own words.

    def gps(self, link):
        raw = link.fresh("GPS_RAW_INT", 2.5) or {}
        fix, eph, limit = raw.get("fix_type"), raw.get("eph"), (self.values.get("GPS_HDOP_GOOD") or 140) / 100
        spread = eph / 100 if eph is not None and 0 <= eph < 65535 else None
        good = fix is not None and fix >= 3 and spread is not None and spread <= limit
        if good and self.locked_s is None:
            self.locked_s = self.clock() - self.begun
        self.losses += self.locked and not good
        self.locked = good
        sats, accuracy = raw.get("satellites_visible"), raw.get("h_acc")
        return dict(locked=good, fix=FIXES.get(fix, "No data" if fix is None else f"Type {fix}"), has_fix=bool(fix and fix >= 3), satellites=sats if sats != 255 else None, spread=spread, limit=limit,
                    accuracy_m=accuracy / 1000 if accuracy else None, locked_after_s=None if self.locked_s is None else round(self.locked_s), losses=self.losses)

    def update(self, link):
        gps, rows = self.gps(link), []
        add = lambda name, ok, detail, fix="", bad="bad": rows.append(row(GROUP, name, "good" if ok else bad, detail, fix))
        beat = link.fresh("HEARTBEAT", 2.5)
        status, local = link.fresh("SYS_STATUS", 3) or {}, link.fresh("LOCAL_POSITION_NED", 1.1) or {}
        add("Pixhawk answers", beat is not None, "Yes" if beat else "No heartbeat", "Check its USB cable to the Pi.")
        mode = (beat or {}).get("custom_mode")
        add("Guided mode", mode == GUIDED, str(MODES.get(mode, mode)) if beat else "Not known", "Flip the transmitter's switch to Guided, or use Set mode on the Fly page.")
        add("GPS lock", gps["has_fix"], gps["fix"], "Go outside, with open sky, and wait a few minutes. Keep the GPS away from the Pi and its cables.")
        add("GPS quality", gps["locked"], "Not known" if gps["spread"] is None else f"Spread {gps['spread']:.1f}, needs {gps['limit']:.1f} or less", "Wait for more satellites. Move away from walls and trees.")
        flags = (link.fresh("EKF_STATUS_REPORT", 2) or {}).get("flags")
        missing = ["nothing received"] if flags is None else [name for bit, name in NEEDED if not flags & bit] + [name for bit, name in WRONG if flags & bit]
        add("Position estimate", not missing, "Ready" if not missing else "Not ready", "Missing: " + ", ".join(missing) + ". It needs GPS lock, a calibrated compass and a drone that stands still.")
        add("Home position", link.fresh("HOME_POSITION", 2.5) is not None, "Set" if link.fresh("HOME_POSITION", 2.5) is not None else "Not set", "It is set by itself soon after GPS lock.")
        healthy = sensor_health(status, PREARM)
        add("Pixhawk's own checks", healthy is True, {True: "Passed", False: "Not passed", None: "Not known"}[healthy], " · ".join(self.reasons) or "Waiting for its reasons.")
        landed = (link.fresh("EXTENDED_SYS_STATE", 1.5) or {}).get("landed_state")
        add("On the ground", landed == 1, "Yes" if landed == 1 else "Not known" if landed is None else "No", "The Pixhawk must believe that it has landed.")
        speed = math.hypot(local["vx"], local["vy"]) if all(isinstance(local.get(k), (int, float)) for k in ("vx", "vy")) else None
        height = (link.fresh("GLOBAL_POSITION_INT", 1.1) or {}).get("relative_alt")
        still = None not in (speed, height) and speed <= .35 and abs(height) <= 500
        add("Stands still", still, "Not known" if None in (speed, height) else f"{height / 1000:+.1f} m, {speed:.1f} m/s",
            "On the ground it must read within 0.5 m and 0.35 m/s. Changing air pressure can cause this: wait, or restart the Pixhawk.")
        self._radio(link, status, add)
        volts, monitor = status.get("voltage_battery") or 0, self.values.get("BATT_MONITOR")
        if not monitor:
            add("Battery", False, "Not measured", "The Pixhawk has no battery monitor set up (BATT_MONITOR is 0), so it can't warn you when it runs low. Measure it yourself before every flight.", "warn")
        else:
            cell = volts / 1000 / CELLS if 0 < volts < 65535 else 0.
            add("Battery", cell >= 3.8, f"{cell * CELLS:.1f} V" if cell else "No reading", "A full 4-cell battery has 16.8 V. Charge it below 15.2 V. On USB alone this is normal.", "warn")
        add("Losing the transmitter is noticed", self.radio_back, "Seen" if self.radio_back else "Lost now" if self.radio_lost else "Not tried",
            "Switch the transmitter on again." if self.radio_lost else "With the propellers off, switch the transmitter off for a few seconds. The line must change.", "warn")
        return dict(gps=gps, rows=rows, ready=all(r["level"] == "good" for r in rows if r["level"] != "warn"))

    def _radio(self, link, status, add):
        rc = link.fresh("RC_CHANNELS", 1.2) or {}
        connected = sensor_health(status, RC_RECEIVER_BIT) is True and bool(rc.get("chancount"))
        self.radio_back |= connected and self.radio_lost
        self.radio_lost = not connected and (self.radio or self.radio_lost)
        self.radio = connected
        add("Transmitter", connected, "Connected" if connected else "Not seen", "Switch it on and check that it is bound.")
        sticks = {function: stick_position(rc, self.values, function) for _, function in AXES} if connected else {}
        known = connected and None not in sticks.values()
        low = known and sticks["THROTTLE"] <= -.9
        add("Throttle down", low, "Yes" if low else "No" if known else "Not known", "The Pixhawk only arms with the throttle stick all the way down.")
        off = [name for name, function in AXES if known and function != "THROTTLE" and abs(sticks[function]) > STICK_CENTRED]
        add("Other sticks centred", known and not off, "Not known" if not known else ", ".join(off) or "Yes", "Let go of them. If they are centred, calibrate the radio.")
