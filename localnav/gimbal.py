"""Set up and level a gimbal of two ordinary servos that the Pixhawk moves, so the camera looks straight down.

ArduPilot works out the angle each servo needs and turns it into a pulse: the lowest angle gives SERVOn_MIN and the
highest gives SERVOn_MAX. By default -90 degrees, straight down, is the lowest pitch. The camera could then only lean
one way from it. So both ranges here go as far to one side of straight down as to the other, and the middle of the
pulses is where the camera looks straight down. Levelling moves that middle.
"""
from dataclasses import dataclass
import math

SERVO, FOLLOW_TRANSMITTER = 1, 3      # Without a transmitter channel for it, the gimbal stays in the middle of its range.
REACH = 30                            # Degrees to each side.
US_PER_DEGREE = 10.                   # A start for an MG90S. Each servo differs, so the app lets you adjust it.
PULSES = 500, 2500
MOTORS = {*range(33, 41), *range(82, 86)}
BLOCKS = (1, 2), (3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14), (15, 16)      # Outputs that share one pulse rate on a Pixhawk 6X.


@dataclass(frozen=True)
class Axis:
    function: int
    angle: str
    down: int


AXES = dict(roll=Axis(8, "MNT1_ROLL", 0), pitch=Axis(7, "MNT1_PITCH", -90))
COMMON = dict(MNT1_TYPE=SERVO, MNT1_DEFLT_MODE=FOLLOW_TRANSMITTER, MNT1_RC_RATE=0)
LIMITS = {f"{a.angle}_{end}": a.down + side * REACH for a in AXES.values() for end, side in (("MIN", -1), ("MAX", 1))}
READ = (*COMMON, *LIMITS, *(f"SERVO{i}_{part}" for i in range(1, 17) for part in ("FUNCTION", "MIN", "MAX", "REVERSED")))


def find(values, axis):
    """The output this servo is on, or None."""
    return next((i for i in range(1, 17) if values.get(f"SERVO{i}_FUNCTION") == AXES[axis].function), None)


def free_outputs(values):
    """Outputs without a job, or with a gimbal servo. Not beside a motor: a motor's fast pulses can burn a servo."""
    job = {i: values.get(f"SERVO{i}_FUNCTION") for i in range(1, 17)}
    return [i for block in BLOCKS if not any(job[i] in MOTORS for i in block)
            for i in block if job[i] in (0, *(a.function for a in AXES.values()))]


def pulses(values, axis):
    """Where the servo is with the camera straight down, and how far it goes for one degree."""
    a, output = AXES[axis], find(values, axis)
    if output is None:
        return None
    low, high, first, last = (values.get(n) for n in (f"{a.angle}_MIN", f"{a.angle}_MAX", f"SERVO{output}_MIN", f"SERVO{output}_MAX"))
    reverse = bool(values.get(f"SERVO{output}_REVERSED"))
    if None in (low, high, first, last) or high <= low or last <= first:
        return dict(output=output, middle=1500., per_degree=US_PER_DEGREE, reverse=reverse)
    share = min(1, max(0, (a.down - low) / (high - low)))
    return dict(output=output, middle=first + (1 - share if reverse else share) * (last - first),
                per_degree=round((last - first) / (high - low), 2), reverse=reverse)


def look(values):
    """What the app shows. `ready` means both servos can be levelled now."""
    axes = {axis: pulses(values, axis) for axis in AXES}
    ready = all(axes.values()) and all(values.get(n) == v for n, v in (COMMON | LIMITS).items())
    return dict(ready=bool(ready), supported=values.get("MNT1_TYPE") is not None, axes=axes, free=free_outputs(values))


def span(output, middle, per_degree, reverse):
    if not (math.isfinite(middle) and math.isfinite(per_degree)) or not 3 <= per_degree <= 25:
        raise ValueError("A servo needs between 3 and 25 µs for one degree.")
    low, high = round(middle - REACH * per_degree), round(middle + REACH * per_degree)
    if low < PULSES[0] or high > PULSES[1]:
        raise ValueError("The servo would reach its end. Put its arm on one tooth further round, and level it again.")
    return {f"SERVO{output}_MIN": low, f"SERVO{output}_MAX": high, f"SERVO{output}_REVERSED": int(bool(reverse))}


def first_settings(values, roll, pitch):
    """Everything to write for servos on these two outputs. A servo that had this job already keeps its position."""
    chosen, free = dict(roll=roll, pitch=pitch), free_outputs(values)
    if roll == pitch or any(output not in free for output in chosen.values()):
        raise ValueError("Choose two different free outputs, away from the motors.")
    settings = COMMON | LIMITS
    for axis in AXES:                 # Free the old output first.
        old = find(values, axis)
        if old and old not in chosen.values():
            settings[f"SERVO{old}_FUNCTION"] = 0
    for axis, output in chosen.items():
        now = pulses(values, axis)
        if not now or now["output"] != output:
            now = dict(middle=1500., per_degree=US_PER_DEGREE, reverse=False)
        room = min(now["middle"] - PULSES[0], PULSES[1] - now["middle"]) / REACH
        settings |= span(output, now["middle"], min(now["per_degree"], room), now["reverse"])
        settings[f"SERVO{output}_FUNCTION"] = AXES[axis].function
    return settings


def turn(values, axis, middle, per_degree, reverse):
    """The settings that move one servo's middle."""
    if axis not in AXES or not find(values, axis):
        raise ValueError("Set up the gimbal first.")
    return span(find(values, axis), float(middle), float(per_degree), reverse)
