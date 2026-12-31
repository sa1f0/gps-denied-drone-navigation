"""The Pixhawk's flight modes in plain words, and the few settings worth changing in each.

Names and units belong to ArduCopter 4.7, where these settings are in metres. Used by the desktop app
and by the Pi. The Pi only ever writes settings that are listed here, inside these limits, and only
while the drone is disarmed.
"""
import asyncio
from dataclasses import dataclass
import math
import time

ARMED = 128


@dataclass(frozen=True)
class Setting:
    name: str
    title: str
    unit: str
    low: float
    high: float
    step: float
    note: str = ""
    scale: float = 1.     # Shown value = stored value * scale.
    zero: str = ""        # What a stored 0 means, if it is special. Then 0 is always allowed.


SETTINGS = {s.name: s for s in (
    Setting("ATC_ANGLE_MAX", "Largest tilt", "°", 10, 45, 1, "More tilt means faster and harder to handle. Used by every mode the pilot steers."),
    Setting("PILOT_SPD_UP", "Climb speed", "m/s", .3, 5, .1, "With the throttle stick fully up."),
    Setting("PILOT_SPD_DN", "Descent speed", "m/s", .3, 3, .1, "With the throttle stick fully down.", zero="same as climb"),
    Setting("PILOT_Y_RATE", "Turning speed", "°/s", 20, 250, 5, "With the yaw stick at its end."),
    Setting("LOIT_SPEED_MS", "Top speed", "m/s", .5, 12.5, .5, "With the stick fully over. 1 to 2 m/s suits a small space."),
    Setting("LOIT_BRK_ACC_M", "Braking strength", "m/s²", .3, 5, .1, "How firmly it stops after you let go of the stick."),
    Setting("LOIT_BRK_DELAY", "Wait before braking", "s", 0, 2, .1),
    Setting("PHLD_BRK_ANGLE", "Braking tilt", "°", 15, 45, 1, "How far it leans back to stop."),
    Setting("WP_SPD", "Travel speed", "m/s", .3, 10, .1, "When the Pixhawk flies by itself. 1 m/s or less suits a small space."),
    Setting("WP_SPD_UP", "Climb speed", "m/s", .3, 5, .1, "When the Pixhawk climbs by itself."),
    Setting("WP_SPD_DN", "Descent speed", "m/s", .3, 3, .1, "When the Pixhawk descends by itself."),
    Setting("RTL_ALT_M", "Return height", "m", 2, 50, 1, "It climbs to this height first, above everything on the way back."),
    Setting("RTL_SPEED_MS", "Return speed", "m/s", .3, 10, .1, zero="same as travel speed"),
    Setting("RTL_LOIT_TIME", "Wait above launch", "s", 0, 60, 1, "Before it comes down.", scale=.001),
    Setting("SRTL_ACCURACY", "Path accuracy", "m", .5, 10, .5, "How closely it follows its own path back."),
    Setting("LAND_SPD_MS", "Landing speed", "m/s", .3, 1.5, .1, "For the last part of the way down."),
    Setting("LAND_ALT_LOW_M", "Slow down below", "m", 1, 10, .5, "Height where the landing speed starts."),
    Setting("CIRCLE_RADIUS_M", "Circle size", "m", 1, 30, .5, "Radius. The circle starts ahead of the drone."),
    Setting("CIRCLE_RATE", "Circle speed", "°/s", -30, 30, 1, "Negative goes anticlockwise."),
)}


@dataclass(frozen=True)
class Mode:
    number: int
    name: str             # As the Pixhawk reports it.
    title: str
    short: str
    text: str
    gps: bool
    settings: tuple = ()
    warning: str = ""
    pilot: bool = False   # The pilot can fly the drone to safety with the sticks.


PILOT = ("ATC_ANGLE_MAX", "PILOT_SPD_UP", "PILOT_SPD_DN", "PILOT_Y_RATE")
TRAVEL = ("WP_SPD", "WP_SPD_UP", "WP_SPD_DN")
MODES = {m.name: m for m in (
    Mode(0, "STABILIZE", "Stabilize", "You do everything",
         "Levels itself when you let go of the stick. You control the motors' power directly, so height is up to you.",
         False, ("ATC_ANGLE_MAX", "PILOT_Y_RATE"), "It drifts with the wind and doesn't hold its height.", True),
    Mode(2, "ALTHOLD", "Alt Hold", "Holds height",
         "Holds its height with the throttle stick in the middle. You steer sideways. The app switches to this when you take over with the sticks.",
         False, PILOT, "It still drifts with the wind.", True),
    Mode(5, "LOITER", "Loiter", "Holds position",
         "Stays where it is when you let go of the sticks. The easiest mode to fly by hand.",
         True, ("LOIT_SPEED_MS", "LOIT_BRK_ACC_M", "LOIT_BRK_DELAY", *PILOT), "With bad GPS or a compass problem it can move by itself. Switch to Alt Hold if it does.", True),
    Mode(16, "POSHOLD", "PosHold", "Holds position, feels direct",
         "Like Loiter, but the stick sets the tilt directly, so it reacts faster.",
         True, ("PHLD_BRK_ANGLE", *PILOT), "It can go fast. Try Loiter first.", True),
    Mode(4, "GUIDED", "Guided", "The Pi flies",
         "The Pi tells the drone where to go. Every mission in this app needs it.",
         True, TRAVEL, "The sticks don't steer in this mode. Moving any stick gives you Alt Hold."),
    Mode(17, "BRAKE", "Brake", "Stops now",
         "Stops as fast as it can and stays there.", True, (), "The sticks don't steer in this mode. Moving any stick gives you Alt Hold."),
    Mode(9, "LAND", "Land", "Comes straight down",
         "Comes down where it is and turns the motors off.", False, ("LAND_SPD_MS", "LAND_ALT_LOW_M", "WP_SPD_DN"),
         "Moving a stick stops the landing and gives you Alt Hold. Lowering the throttle doesn't."),
    Mode(6, "RTL", "Return to launch", "Climbs, flies back, lands",
         "Climbs to the return height, flies back in a straight line and lands where it took off.",
         True, ("RTL_ALT_M", "RTL_SPEED_MS", "RTL_LOIT_TIME", *TRAVEL, "LAND_SPD_MS"), "It climbs first. Never use it under a roof or trees. Moving any stick stops it and gives you Alt Hold."),
    Mode(21, "SMART_RTL", "Smart return", "Flies back along its path",
         "Follows its own path back instead of a straight line, so it avoids what you flew around.",
         True, ("SRTL_ACCURACY", *TRAVEL, "LAND_SPD_MS"), "It needs good GPS from takeoff. Without a stored path it can't be used. Moving any stick gives you Alt Hold."),
    Mode(7, "CIRCLE", "Circle", "Flies a circle",
         "Flies a circle with the nose pointing at its centre.", True, ("CIRCLE_RADIUS_M", "CIRCLE_RATE"), "Check the size first. Your space may be smaller than the circle. Moving any stick gives you Alt Hold."),
    Mode(20, "GUIDED_NOGPS", "Guided, no GPS", "A computer sets the tilt",
         "For a computer that controls the drone's tilt directly. Nothing in this app uses it.", False, ("ATC_ANGLE_MAX",),
         "The drone doesn't hold its position. Don't leave it on your mode switch."),
)}
BY_NUMBER = {m.number: m for m in MODES.values()}
SWITCH = tuple(f"FLTMODE{i}" for i in range(1, 7))
THREE = {"FLTMODE1": 1, "FLTMODE4": 2, "FLTMODE6": 3}   # A 3-position switch only reaches these slots (about 1000, 1500 and 2000 us).
SWITCH_EDGES = (1230, 1360, 1490, 1620, 1749)      # Pulse lengths between the six positions, in microseconds.
READ_ONLY = ("FLTMODE_CH", *(f"RC{i}_OPTION" for i in range(5, 13)))
READ = (*SETTINGS, *SWITCH, *READ_ONLY)
SWITCH_JOBS = {4: "return to launch", 18: "land", 31: "motor emergency stop", 41: "arm or disarm (old style)", 55: "guided",
               56: "loiter", 68: "stabilize", 69: "PosHold", 70: "Alt Hold", 153: "arm or disarm", 154: "arm or disarm", 165: "arm, or motor emergency stop"}


def mode_title(number):
    mode = BY_NUMBER.get(int(number))
    return mode.title if mode else f"Other ({int(number)})"


def switch_position(pwm):
    """Which of the six positions (1 to 6) a mode channel is in, or None."""
    if pwm is None or not 800 < pwm < 2200:
        return None
    return 1 + sum(pwm > edge for edge in SWITCH_EDGES)


def problem(name, value):
    """Why a stored value may not be written, or None if it may."""
    if name not in SETTINGS and name not in SWITCH:
        return f"{name} can't be changed from this app."
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return f"{name} needs a number."
    if name in SWITCH:
        return None if value in BY_NUMBER else f"Mode number {value:g} can't be chosen in this app."
    s = SETTINGS[name]
    shown = value * s.scale
    if (s.zero and value == 0) or s.low - 1e-6 <= shown <= s.high + 1e-6:
        return None
    return f"{s.title}: use {s.low:g} to {s.high:g} {s.unit}" + (f", or 0 for {s.zero}." if s.zero else ".")


def switch_problem(values):
    """The pilot must always be able to reach a mode that they fly by hand, with a 3-position switch."""
    numbers = [int(values[n]) for n in THREE if values.get(n) is not None]
    if not any(BY_NUMBER[n].pilot for n in numbers if n in BY_NUMBER):
        return "Keep Stabilize, Alt Hold, Loiter or PosHold on at least one switch position, so the pilot can take over."
    return None


def same(a, b):
    return math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-5)


class Parameters:
    """Reads and writes Pixhawk settings. Give `receive` every message from the link."""

    def __init__(self, link):
        self.link, self.waiting, self.types, self.listing = link, {}, {}, None

    def receive(self, name, fields):
        if name != "PARAM_VALUE":
            return
        key = str(fields.get("param_id", "")).rstrip("\0")
        if self.listing is not None and key:
            index, value = fields.get("param_index", 65535), float(fields["param_value"])
            self.listing["values"][key] = value if math.isfinite(value) else None
            self.types[key], self.listing["at"] = fields["param_type"], time.monotonic()
            if index < fields.get("param_count", 0):
                self.listing["seen"].add(index)
                self.listing["count"] = fields["param_count"]
        future = self.waiting.get(key)
        if future and not future.done():
            self.types[key] = fields["param_type"]
            future.set_result(float(fields["param_value"]))

    async def _ask(self, key, message, fields, timeout, attempts):
        for _ in range(attempts):
            self.waiting[key] = future = asyncio.get_running_loop().create_future()
            try:
                await self.link.send(message, dict(target_system=self.link.system_id, target_component=self.link.component_id,
                                                   param_id=key, **fields))
                return await asyncio.wait_for(future, timeout)
            except asyncio.TimeoutError:
                pass
            finally:
                self.waiting.pop(key, None)
        return None

    async def read(self, names, timeout=1., attempts=3):
        """Values by name. A setting the Pixhawk doesn't have is None."""
        values, names = {}, list(names)
        for start in range(0, len(names), 8):      # A few at a time, so a slow serial link keeps up.
            part = names[start:start + 8]
            found = await asyncio.gather(*(self._ask(n, "PARAM_REQUEST_READ", dict(param_index=-1), timeout, attempts) for n in part))
            values.update(zip(part, found))
        return values

    async def read_all(self, timeout=25.):
        """Every setting on the Pixhawk by name. Empty if some never arrived, so nothing is judged on half a list."""
        target = dict(target_system=self.link.system_id, target_component=self.link.component_id)
        self.listing = found = dict(values={}, seen=set(), count=None, at=time.monotonic())
        end = time.monotonic() + timeout
        try:
            await self.link.send("PARAM_REQUEST_LIST", target)
            asked = 0
            while time.monotonic() < end:
                await asyncio.sleep(.05)
                if found["count"] is not None and len(found["seen"]) >= found["count"]:
                    return dict(found["values"])
                if time.monotonic() - found["at"] < .8:
                    continue
                found["at"] = time.monotonic()
                if found["count"] is None:
                    asked += 1
                    if asked > 3:
                        break
                    await self.link.send("PARAM_REQUEST_LIST", target)
                else:                              # Ask again for the ones that got lost on the way.
                    for index in [i for i in range(found["count"]) if i not in found["seen"]][:40]:
                        await self.link.send("PARAM_REQUEST_READ", target | dict(param_id="", param_index=index))
            return {}
        finally:
            self.listing = None

    async def write(self, name, value):
        """Set one value and read it back. Raises if the Pixhawk holds something else afterwards."""
        if name not in self.types:
            raise RuntimeError(f"The Pixhawk doesn't have the setting {name}.")
        await self._ask(name, "PARAM_SET", dict(param_value=float(value), param_type=self.types[name]), 1., 2)
        now = (await self.read([name]))[name]
        if now is None or not same(now, value):
            raise RuntimeError(f"{name} was not saved. The Pixhawk now reports {'nothing' if now is None else f'{now:g}'}.")
        return now
