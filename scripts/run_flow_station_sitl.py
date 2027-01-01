"""Simulation only: fly the real Pi station program in Gazebo, with simulated camera and FC.

This runs the same localnav/flow_station.py and flow_mission.py as the Pi. Only the
camera and the link address differ. Gazebo's true position is used for scoring only.
"""
import argparse
import asyncio
from contextlib import ExitStack
from datetime import datetime
from functools import partial
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import struct
import sys
from tempfile import TemporaryDirectory
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from run_flow_hold_sitl import (blow, ground_texture, real_sensors, CAMERA_FRD, LIMIT_M, RANGE_FRD, RC_PORT, UDP_PORT, Simulator, firmware_binary, grounded,
                                start_arducopter, start_gazebo, until)
import cv2
import numpy as np
from localnav import flight_modes
from localnav.flow_hold import drift
from localnav.flow_station import Station
from localnav.mavlink import Link
from run_crosshair_search_sitl import draw_ground

SEARCH = dict(pattern="search", height_m=1.5, distance_m=2., hold_s=10., side_m=5.)
HOLD = dict(pattern="flow_hold", height_m=1.5, distance_m=2., hold_s=60.)
CASES = {
    "hold": dict(plan=HOLD),
    "line": dict(plan=dict(pattern="line", height_m=1.5, distance_m=2., hold_s=10.)),
    "square": dict(plan=dict(pattern="square", height_m=1.5, distance_m=2., hold_s=10.)),
    # Routes on vision, without GPS. Try them with --repeat: each time other ground, other air and other sensor noise.
    "vision_line": dict(plan=dict(pattern="flow_line", height_m=1.5, distance_m=5., hold_s=5.), metres=18),
    "vision_line_3m": dict(plan=dict(pattern="flow_line", height_m=3., distance_m=5., hold_s=5.), metres=18),
    "vision_square": dict(plan=dict(pattern="flow_square", height_m=1.5, distance_m=5., hold_s=5.), metres=18),
    "vision_square_3m": dict(plan=dict(pattern="flow_square", height_m=3., distance_m=5., hold_s=5.), metres=18),
    "vision_square_slam": dict(plan=dict(pattern="flow_square", height_m=1.5, distance_m=5., hold_s=5.), metres=18, slam=True),
    "vision_land_now": dict(plan=dict(pattern="flow_square", height_m=1.5, distance_m=5., hold_s=5.), metres=18, phase="flying on vision", at=20.),
    "vision_pilot": dict(plan=dict(pattern="flow_square", height_m=1.5, distance_m=5., hold_s=5.), metres=18, phase="flying on vision", at=20., stick=(1, 1650)),
    "land_now": dict(plan=HOLD, at=12.),
    "laptop_gone": dict(plan=HOLD | dict(hold_s=20.), at=8.),
    "pilot": dict(plan=HOLD, at=12.),
    "yaw": dict(plan=HOLD, at=12., stick=(3, 1700)),
    "throttle": dict(plan=HOLD, at=12., stick=(2, 1650)),
    "small_roll": dict(plan=HOLD, at=12., stick=(0, 1600)),
    "landing": dict(plan=dict(pattern="hover", height_m=3., distance_m=2., hold_s=3.), phase="landing", at=1.5, stick=(1, 1650)),
    "low_throttle": dict(plan=dict(pattern="hover", height_m=1.5, distance_m=2., hold_s=10.)),
    # The same with SLAM correcting the drift.
    "slam_hold": dict(plan=HOLD, slam=True),
    "slam_dies": dict(plan=HOLD, slam=True, at=15.),
    "slam_hangs": dict(plan=HOLD, slam=True, at=15.),
    "slam_land_now": dict(plan=HOLD, slam=True, at=12.),
    "slam_laptop_gone": dict(plan=HOLD | dict(hold_s=20.), slam=True, at=8.),
    "slam_pilot": dict(plan=HOLD, slam=True, at=12.),
    "slam_line": dict(plan=dict(pattern="line", height_m=1.5, distance_m=2., hold_s=10.), slam=True),
    "slam_no_start": dict(plan=HOLD, slam=True),
    "modes": dict(plan=dict(pattern="hover", height_m=1.5, distance_m=2., hold_s=20.)),
    # Search an area for a crosshair. Its place is random and only used for scoring.
    "search": dict(plan=SEARCH | dict(side_m=8.), ground=dict(seed=21)),
    "search_map_all": dict(plan=SEARCH | dict(map_all=True), ground=dict(seed=23, side=5.)),
    "search_none": dict(plan=SEARCH, ground=dict(seed=22, crosshair=False)),
    "search_slam_dies": dict(plan=SEARCH | dict(map_all=True), ground=dict(seed=24, side=5.), phase="searching on vision", at=10.),
    "search_land_now": dict(plan=SEARCH | dict(map_all=True), ground=dict(seed=25, side=5.), phase="searching on vision", at=10.),
    "search_pilot": dict(plan=SEARCH | dict(map_all=True), ground=dict(seed=26, side=5.), phase="searching on vision", at=10., stick=(1, 1650)),
    # The one-button check on the ground, with the Pixhawk's script running, then sticks moved for the hands-on part.
    "check": dict(plan=dict(pattern="hover", height_m=1.5, distance_m=2., hold_s=5.), lua=True, check=True),
    # The Debug page: what stops arming, every motor alone, then arming in Guided and every way to stop that.
    "debug": dict(plan=dict(pattern="hover", height_m=1.5, distance_m=2., hold_s=5.), debug=True),
    # No mission: the pilot chooses each mode, then moves a stick. First the Pi must react, then only the Pixhawk's script.
    "every_mode": dict(plan=dict(pattern="hover", height_m=4., distance_m=2., hold_s=60.)),
    "lua_every_mode": dict(plan=dict(pattern="hover", height_m=4., distance_m=2., hold_s=60.), lua=True),
    # With the script on the Pixhawk, and the Pi's own stick takeover switched off.
    "lua_roll": dict(plan=HOLD, at=12., lua=True),
    "lua_throttle": dict(plan=HOLD, at=6., stick=(2, 1650), lua=True),
    "lua_landing": dict(plan=dict(pattern="hover", height_m=3., distance_m=2., hold_s=3.), phase="landing", at=1.5, stick=(1, 1650), lua=True),
    "lua_pi_dead": dict(plan=dict(pattern="hover", height_m=1.5, distance_m=2., hold_s=40.), phase="hover on GPS", at=4., stick=(3, 1700), lua=True),
    "lua_pi_dead_hold": dict(plan=HOLD, at=12., stick=(0, 1650), lua=True),
    "lua_no_move": dict(plan=HOLD | dict(hold_s=20.), lua=True),
}

PILOT = ("pilot", "yaw", "throttle", "small_roll", "landing", "slam_pilot", "search_pilot", "vision_pilot")     # The pilot moves one stick.


class SimCamera:
    """Gazebo images in the same form as LiveCamera."""

    def __init__(self, simulator, settings, deliver):
        self.simulator, self.settings, self.deliver = simulator, settings, deliver
        self.started, self.error = threading.Event(), None

    def start(self):
        self.simulator.on_image = self._image
        self.started.set()

    def _image(self, pixels, stamp, received, sequence):
        jpeg = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        self.deliver(dict(sequence=sequence, sensor_timestamp_ns=round(stamp * 1e9), jpeg=jpeg, metadata={},
                          host_received_monotonic_ns=round(received * 1e9)))

    def close(self):
        self.simulator.on_image = None


async def radio(sticks):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        while True:
            sender.sendto(struct.pack("<16H", *sticks, *([1000] * 12)), ("127.0.0.1", RC_PORT))
            await asyncio.sleep(.03)


async def try_modes(station, seen, result):
    """Read and save settings, then try every mode, all on the ground."""
    async def ask(**message):
        before = len(seen)
        await station.handle(message)
        return next((e["text"] for e in seen[before:] if e["kind"] == "error"), None)

    latest = lambda: next(e["values"] for e in reversed(seen) if e["kind"] == "mode_settings")
    begun = time.monotonic()
    result["read_problem"] = await ask(do="mode_settings")
    result["read_wall_s"], old = round(time.monotonic() - begun, 2), latest()
    result["missing"] = [n for n, v in old.items() if v is None]
    new = dict(LOIT_SPEED_MS=1.5, WP_SPD=1.2, RTL_ALT_M=5., PILOT_SPD_DN=.7, CIRCLE_RATE=-5., FLTMODE6=16)
    begun = time.monotonic()
    result["save_problem"] = await ask(do="save_mode_settings", changes=new, expected={n: old[n] for n in new})
    result["save_wall_s"] = round(time.monotonic() - begun, 2)
    result["saved"] = all(flight_modes.same(latest()[n], v) for n, v in new.items())
    result["refused"] = {}
    for mode in flight_modes.MODES.values():
        wrong = await ask(do="mode", name=mode.name)
        try:
            await until(lambda: station.link.fresh("HEARTBEAT", 3)["custom_mode"] == mode.number, 3, "")
        except RuntimeError:
            result["refused"][mode.name] = wrong or "accepted but not entered"
    return ask


async def try_check(station, seen, sticks, result, config):
    """The one-button check on the real firmware: twice, with one setting changed in between, then the hands-on part."""
    await until(lambda: station.telemetry().get("ekf_ok") and station.telemetry().get("prearm"), 90, "The Pixhawk never got ready")
    last = lambda kind: next((e for e in reversed(seen) if e["kind"] == kind), None)
    await station.handle(dict(do="check", config=config))
    first = result["check"] = last("check")
    await station.handle(dict(do="save_good"))
    await station.parameters.read(["WP_SPD"])
    before = (await station.parameters.read(["WP_SPD"]))["WP_SPD"]
    await station.parameters.write("WP_SPD", before + 1)
    await station.handle(dict(do="check", config=config))
    second = last("check")
    await station.parameters.write("WP_SPD", before)
    await station.handle(dict(do="hands_on", on=True))
    for stick in range(4):
        for value in (1000, 2000, 1000 if stick == 2 else 1500):
            sticks[stick] = value
            await asyncio.sleep(.6)
    await asyncio.sleep(.5)
    rows = {r["name"]: r["ok"] for r in (last("hands_on") or dict(rows=[]))["rows"]}
    levels = {r["name"]: r["level"] for r in first["rows"]}
    result["check_seen"] = dict(seconds=[first["seconds"], second["seconds"]], settings=first["settings_read"], changed=second["changed"], bad=[r for r in first["rows"] if r["level"] != "good"], hands=rows)
    print(f"check: {result['check_seen']}", flush=True)
    result["check_ok"] = bool(first["settings_read"] > 800 and max(result["check_seen"]["seconds"]) < 20 and [c[0] for c in second["changed"]] == ["WP_SPD"]
                              and levels["Stick takeover on the Pixhawk"] == levels["Position estimate"] == levels["Ready to arm"] == "good"
                              and all(ok for n, ok in rows.items() if "stick" in n) and not rows["Lift it by half a metre"] and not station.armed())


async def try_debug(station, seen, sticks, result, config):
    """The Debug page on the real firmware. Nothing may stay armed, and each motor must be the one that was asked for."""
    found = result["debug"] = dict(motors={}, armed={})
    last = lambda kind: next((e for e in reversed(seen) if e["kind"] == kind), {})
    line = lambda name: next((r for r in last("debug").get("rows", []) if r["name"] == name), {})
    await station.handle(dict(do="debug", on=True))
    await until(lambda: last("debug"), 20, "No debug lines")
    found["mode_before"] = line("Guided mode").get("level")
    raised = []

    async def turn(motor, arm=False, act=None, after="turning", wait=0., **more):
        count = len(seen)
        new = lambda stage: next((e for e in seen[count:] if e["kind"] == "motor" and e["stage"] == stage), None)
        await station.handle(dict(do="motor", motor=motor, arm=arm, props_off=True) | more)
        if arm:
            await until(lambda: new("ready") or new("done"), 100, "No confirmation request")
            if new("ready"):
                raised.append(station.armed())                  # It must not be armed before the confirmation.
                await station.handle(dict(do="motor_go", token="wrong"))
                raised.append(station.armed())
                if after == "ready":
                    await act()
                else:
                    await station.handle(dict(do="motor_go", token=new("ready")["token"]))
        if act and after == "turning":
            await until(lambda: station.armed() or new("done"), 10, "It never armed")
            await asyncio.sleep(wait)
            await act()
        await until(lambda: new("done"), 90, "The motor test never ended")
        await until(lambda: not station.armed(), 10, "STILL ARMED")
        sticks[:] = [1500, 1500, 1000, 1500]
        await asyncio.sleep(1.5)
        return {k: v for k, v in new("done").items() if k not in ("kind", "t", "stage")}

    for motor in (1, 2, 3, 4):
        found["motors"][motor] = await turn(motor)
    await station.handle(dict(do="motor", motor=1))
    found["props"] = last("error").get("text")
    await station.handle(dict(do="mode", name="GUIDED"))
    await until(lambda: last("debug").get("ready"), 90, "Never ready")
    found["gps"] = last("debug")["gps"]

    async def stop():
        await station.handle(dict(do="motor_stop"))
        await station.handle(dict(do="motor_stop"))

    async def stick():
        sticks[0] = 1700
    found["armed"]["normal"] = await turn(None, arm=True)
    found["armed"]["stop"] = await turn(None, arm=True, act=stop)
    found["armed"]["stop_turning"] = await turn(None, arm=True, act=stop, wait=3.)
    found["armed"]["stick"] = await turn(None, arm=True, act=stick)
    found["armed"]["cancel"] = await turn(None, arm=True, act=stop, after="ready")
    found["motors"][1] = await turn(1)            # After all this, one motor and arming must still work.
    found["armed"]["again"] = await turn(None, arm=True)
    found["armed_too_early"] = any(raised)
    await station.parameters.read(["SIM_RC_FAIL"])
    await station.parameters.write("SIM_RC_FAIL", 1)           # Without packets, the simulator repeats the last sticks.
    await until(lambda: line("Transmitter").get("level") == "bad", 15, "A lost transmitter was not noticed")
    await station.parameters.write("SIM_RC_FAIL", 0)
    await until(lambda: line("Losing the transmitter is noticed").get("level") == "good", 15, "Its return was not noticed")
    await until(lambda: last("debug").get("ready"), 60, "Not ready again")
    await station.handle(dict(do="debug", on=False))
    await station.handle(dict(do="vision", on=True, config=config, record=True, assume_level_height_m=None))      # Record by hand: disarmed.
    await asyncio.sleep(6)
    await station.handle(dict(do="vision", on=False))
    found["recorded"] = dict(pictures=last("recorded").get("summary", {}).get("frames"), files=sorted(p.name for p in (station.output / "datasets" / last("recorded").get("folder", "-")).glob("*.jsonl")))
    top = lambda r: max((v, k) for k, v in r["observed_peak_outputs_us"].items() if k in [f"servo{i}_raw" for i in range(1, 5)])[1]
    found["turned"] = {m: top(r) for m, r in found["motors"].items()}
    print(f"debug: {json.dumps(found)}", flush=True)
    result["debug_ok"] = bool(found["turned"] == {1: "servo1_raw", 2: "servo4_raw", 3: "servo2_raw", 4: "servo3_raw"} and found["mode_before"] == "bad" and "propellers" in found["props"]
        and all(r["disarm_confirmed"] and not r.get("error") and not r["still_armed"] for r in (*found["motors"].values(), found["armed"]["normal"])) and found["armed"]["normal"]["normal_arm_confirmed"]
        and all(r.get("error") and not r["still_armed"] for n, r in found["armed"].items() if n not in ("normal", "again")) and "transmitter" in found["armed"]["stick"]["error"]
        and (found["recorded"]["pictures"] or 0) > 30 and {"frames.jsonl", "telemetry.jsonl"} <= set(found["recorded"]["files"])
        and found["armed"]["normal"]["motors_idled"] == 4 and found["armed"]["again"]["normal_arm_confirmed"] and not found["armed_too_early"] and not station.armed())


async def every_mode(station, sticks, result, clock):
    """Choose modes like the pilot's switch does, move a stick, and time how long Alt Hold takes."""
    mode = lambda: station.link.fresh("HEARTBEAT", 3)["custom_mode"]
    rows = result["every_mode"] = []

    async def choose(number):
        for _ in range(5):
            try:
                await station.link.command(176, [1, number, 0, 0, 0, 0, 0], timeout=2)
                return await until(lambda: mode() == number, 3, f"Mode {number} was not entered")
            except (RuntimeError, asyncio.TimeoutError) as error:
                problem = error
                await asyncio.sleep(.5)
        raise RuntimeError(f"Mode {number}: {problem}")

    moves = ((0, 1700), (1, 1350), (3, 1700), (2, 1700))
    await choose(2)
    for i, number in enumerate((4, 7, 17, 20, 6, 21, 9)):
        await choose(number)
        await asyncio.sleep(2.5)
        stayed = mode() == number
        stick, value = moves[i % 4]
        begun, sticks[stick] = clock(), value
        try:
            await until(lambda: mode() == 2, 5, "")
            took = clock() - begun
        except RuntimeError:
            took = None
        sticks[:] = [1500] * 4
        rows.append(dict(mode=number, stick=stick, stayed_while_resting=stayed, took_s=took))
        print(f"every_mode: {rows[-1]}", flush=True)
        await asyncio.sleep(1.5)
    await choose(5)                      # Loiter: the pilot flies, so nothing may happen.
    await asyncio.sleep(1)
    sticks[0] = 1650
    await asyncio.sleep(1)
    result["loiter_left_alone"] = mode() == 5
    await choose(6)                      # Return, with the stick still held over.
    await asyncio.sleep(2)
    result["held_stick_left_alone"] = mode() == 6
    sticks[0] = 1500
    await asyncio.sleep(1)
    sticks[0] = 1300
    await until(lambda: mode() == 2, 5, "After letting go, the stick must count again")
    sticks[:] = [1500] * 4
    await asyncio.sleep(1)
    result["every_mode_done"] = True
    sticks[2] = 1000


async def fly(name, case, binary, folder, run=0):
    result, seen = dict(case=name, run=run, passed=False), []
    with ExitStack() as stack:
        start_gazebo(folder, stack, *([lambda path: draw_ground(path, **case["ground"])] if "ground" in case else
                                       [partial(ground_texture, seed=4 + run, metres=case["metres"], pixels=6144), case["metres"]] if "metres" in case else []))
        if case.get("lua"):
            (folder / "scripts").mkdir()
            shutil.copy(ROOT / "tools/pixhawk/stick_takeover.lua", folder / "scripts")
        start_arducopter(binary, folder, stack, dict(SCR_ENABLE=1) if case.get("lua") else None)
        simulator = Simulator(folder / "truth.jsonl")
        stack.callback(simulator.close)
        await until(lambda: simulator.time is not None, 30, "No Gazebo pose messages")

        def emit(kind, **fields):
            if kind in ("frame", "telemetry"):
                result[f"{kind}s"] = result.get(f"{kind}s", 0) + 1
                result[f"last_{kind}"] = {k: v for k, v in fields.items() if k != "jpeg"}
                return
            seen.append(dict(kind=kind, t=simulator.clock(), **fields))
            print(f"{name}: {kind} {fields.get('text') or fields.get('name') or fields.get('error') or ''}", flush=True)

        station = Station(emit, folder, make_camera=lambda s, d: SimCamera(simulator, s, d), clock=simulator.clock, need_pilot=not case.get("lua"),
                          make_link=lambda **k: Link(server_port=50058, **k))
        texts, inner = [], station._message
        real = real_sensors(simulator, np.random.default_rng(5 + run))      # Our laser and air pressure as recorded, not perfect ones.
        station._message = lambda n, f, ns: (texts.append(dict(f)) if n == "STATUSTEXT" else None, inner(n, real(n, f), ns))
        sticks = [1500, 1500, 1000, 1500]     # The Pixhawk only arms with the throttle down.
        config = dict(hfov_deg=66., camera_frd=CAMERA_FRD, range_frd=RANGE_FRD, use_pressure=True, slam=bool(case.get("slam")))
        first = lambda kind, **match: next((e for e in seen if e["kind"] == kind and all(e.get(k) == v for k, v in match.items())), None)
        jobs = [asyncio.create_task(radio(sticks)), asyncio.create_task(station.report())]
        try:
            await station.handle(dict(do="camera", on=True, settings=dict(lens_position=.67)))
            await station.handle(dict(do="fc", address=f"udpin://127.0.0.1:{UDP_PORT}"))
            await until(lambda: (station.link.fresh("GPS_RAW_INT", 3) or {}).get("fix_type", 0) >= 3, 90, "No GPS fix")
            jobs.append(asyncio.create_task(blow(station.link, "rough", simulator.clock, begin_s=17. * run)))
            ask = await try_modes(station, seen, result) if name == "modes" else None
            if case.get("check"):
                await try_check(station, seen, sticks, result, config)
            if case.get("debug"):
                await try_debug(station, seen, sticks, result, config)
            await station.handle(dict(do="mode", name="GUIDED"))
            if name == "slam_no_start":
                def broken(**_):
                    raise OSError("made to fail")
                station.make_slam = broken
            await station.handle(dict(do="prepare", plan=case["plan"], config=config))
            if name == "slam_no_start":
                await asyncio.sleep(3)
                result["passed"] = not station.armed() and station.mission is None and "SLAM didn't start" in (first("error") or {}).get("text", "")
                return result
            await until(lambda: first("confirm") or first("finished"), 150, "No confirmation request")
            if not first("confirm"):
                raise RuntimeError(first("finished")["error"])
            await station.handle(dict(do="go", token="wrong"))
            if not first("error") or station.armed():
                raise RuntimeError("A wrong token was accepted")
            await station.handle(dict(do="go", token=first("confirm")["token"]))
            if name != "low_throttle":
                await until(lambda: first("phase", name="takeoff") or first("finished"), 60, "The takeoff never began")
                await until(lambda: station.armed() or first("finished"), 30, "The drone did not arm")
                for sticks[2] in range(1000, 1501, 25):      # The pilot raises the throttle to the middle.
                    await asyncio.sleep(.05)
            if ask:
                await until(lambda: first("phase", name="hover on GPS") or first("finished"), 60, "The hover never began")
                writes = station.parameters.write
                station.parameters.write = lambda *a: result.update(wrote_in_flight=True) or writes(*a)
                result["in_flight"] = [await ask(do="save_mode_settings", changes=dict(WP_SPD=3.), expected=dict(WP_SPD=1.2)),
                                       await ask(do="mode", name="LOITER")]
            if name.endswith("every_mode"):
                await until(lambda: first("phase", name="hover on GPS") or first("finished"), 90, "The hover never began")
                await every_mode(station, sticks, result, simulator.clock)
                await until(lambda: grounded(station.link), 120, "The pilot did not land")
            if "at" in case:
                await until(lambda: first("phase", name=case.get("phase", "holding on vision")) or first("finished"), 120, "The hold never began")
                begun = first("phase", name=case.get("phase", "holding on vision"))["t"]
                await until(lambda: simulator.clock() >= begun + case["at"], 90, "Time stopped")
                result["acted_s"] = simulator.clock()
                if name.endswith("land_now"):
                    await station.handle(dict(do="land"))
                elif name in ("slam_dies", "slam_hangs", "search_slam_dies"):
                    worker = next(iter(station.slam._processes.values()))
                    os.kill(worker.pid, signal.SIGKILL if name.endswith("slam_dies") else signal.SIGSTOP)
                elif name.endswith("laptop_gone"):
                    await station.close()
                else:
                    stick, value = case.get("stick", (0, 1850))
                    if name.startswith("lua_pi_dead"):      # The Pi stops in mid-air: no commands, no vision, nothing.
                        async def silence(*_, **__):
                            raise RuntimeError("The Pi is dead")
                        station.link.send = station.link.command = silence      # Its cleanup can't help either.
                        station.mission_task.cancel()
                        await asyncio.sleep(2)
                        result["mode_before"] = station.link.fresh("HEARTBEAT", 3)["custom_mode"]
                        result["acted_s"] = simulator.clock()
                    sticks[stick] = value
                    await until(lambda: station.link.fresh("HEARTBEAT", 3)["custom_mode"] == 2, 10, "The pilot didn't get Alt Hold")
                    result["takeover_s"] = simulator.clock() - result["acted_s"]
                    sticks[:] = [1500, 1500, 1500, 1500]
                    await until(lambda: first("finished"), 30, "The station kept running")
                    sticks[2] = 1000   # The pilot descends. The FC only disarms with the throttle fully down.
            await until(lambda: first("finished"), 240, "The mission did not finish")
            if name in PILOT or name.startswith("lua") and "at" in case:
                await until(lambda: grounded(station.link), 90, "The pilot did not land")
                station.link.close()
            if case.get("lua"):
                result["source"] = [f["text"] for f in texts if "GPS" in f["text"] or "Pilot moved" in f["text"] or "takeover" in f["text"]]
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"
            print(f"{name}: {result['error']}", flush=True)
        finally:
            await station.close()
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
        result.update(events=seen, real_time_factor=simulator.real_time_factor())
    judge(name, case, result, folder)
    return result


def judge_search(name, result, mission, done, folder, recording):
    """Scores a search with Gazebo's true positions."""
    begin = mission.get("vision_started_s")
    if begin is None:
        return False
    rows = np.array([(r["t"], r["n"], r["e"]) for r in map(json.loads, (folder / "truth.jsonl").open())])
    true = lambda t: np.array([np.interp(t, rows[:, 0], rows[:, k]) for k in (1, 2)])
    end, found = begin + mission["held_s"] if "held_s" in mission else result["acted_s"], mission["search"]
    flow = [r for r in map(json.loads, (recording / "flow.jsonl").open()) if begin <= r["seconds"] <= end and r["quality"] >= 0]
    seen, real = np.array([(r["north_m"], r["east_m"]) for r in flow]), np.array([true(r["seconds"]) for r in flow])
    error = float(np.linalg.norm((seen - seen[0]) - (real - real[0]), axis=1).max())
    spot, over = json.loads((folder / "ground.json").read_text())["crosshair"], next((s["t"] for s in found["states"] if s["state"] == "OVER"), None)
    score = result["search_score"] = dict(state=found["state"], error_m=error, searched_s=end - begin, picture=(recording / "search_map.jpg").is_file())
    if spot and over is not None:
        away = np.linalg.norm(rows[(rows[:, 0] > over + 2) & (rows[:, 0] < end)][:, 1:] - [spot["north_m"], spot["east_m"]], axis=1)
        score.update(hover_m=float(away.max()), landed_m=float(np.linalg.norm(rows[-1, 1:] - [spot["north_m"], spot["east_m"]])))
    print(f"{name}: {score}", flush=True)
    good = error <= LIMIT_M and bool(done["landed"]) == (name != "search_pilot")
    if name in ("search", "search_map_all", "search_slam_dies"):
        return good and found["state"] == "DONE" and score["hover_m"] <= LIMIT_M and (score["picture"] or name == "search_slam_dies")
    if name == "search_none":
        return good and found["state"] == "MISSING" and found["place_ne_m"] is None
    if name == "search_land_now":
        return good and bool(mission.get("land_requested")) and end - begin < 20
    return good and mission["pilot_takeover"]["confirmed"] and mission["gps_restored"]


def judge_route(result, mission, done, folder, recording):
    """True distance from every corner of a route on vision, and how good the estimate was on the way."""
    begin, route = mission["vision_started_s"], mission["vision_route"]
    rows = np.array([(r["t"], r["n"], r["e"], r["up"], *r["q"]) for r in map(json.loads, (folder / "truth.jsonl").open())])
    true = lambda t: np.array([np.interp(t, rows[:, 0], rows[:, k]) for k in (1, 2)])
    start = true(begin)
    # The corners above follow the compass, which is about 2 degrees wrong here. A tape laid straight ahead of the nose isn't.
    w, x, y, z = rows[0, 4:]
    off = math.pi / 2 - math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) - math.atan2(*route["corners_ne_m"][1][::-1])
    turn = np.array([[math.cos(off), -math.sin(off)], [math.sin(off), math.cos(off)]])
    misses = [(true(begin + s) - start - np.array(corner)).tolist() for s, corner in zip(route["reached_s"], route["corners_ne_m"][1:])]
    tape = [float(np.linalg.norm(true(begin + s) - start - turn @ corner)) for s, corner in zip(route["reached_s"], route["corners_ne_m"][1:])]
    flow = [r for r in map(json.loads, (recording / "flow.jsonl").open()) if begin <= r["seconds"] <= begin + mission["held_s"]]
    good = [r for r in flow if r["quality"] >= 0]
    seen, real = np.array([(r["north_m"], r["east_m"]) for r in good]), np.array([true(r["seconds"]) for r in good])
    error = np.linalg.norm((seen - seen[0]) - (real - real[0]), axis=1)
    high = np.array([(r["height_m"], np.interp(r["seconds"], rows[:, 0], rows[:, 3]) - rows[:, 3].min() + RANGE_FRD[2] - CAMERA_FRD[2])
                     for r in good if r["height_m"]])
    score = result["route_score"] = dict(corner_miss_m=misses, tape_miss_m=tape, compass_error_deg=-math.degrees(math.remainder(off, 2 * math.pi)), largest_corner_m=float(np.linalg.norm(misses, axis=1).max()),
        end_miss_m=misses[-1], landed_miss_m=(rows[-1, 1:3] - start - np.array(route["corners_ne_m"][-1])).tolist(), estimate_error_m=float(error.max()),
        height_ratio=float(np.median(high[:, 0] / high[:, 1])), measured=len(good) / len(flow), lost=flow[-1]["resets"] - flow[0]["resets"])
    print(f"route: {score}", flush=True)
    return bool(done["landed"]) and score["largest_corner_m"] <= LIMIT_M


def judge(name, case, result, folder):
    path = next((folder / "datasets").glob("*/result.json"), None)
    if path is None or "error" in result:
        return
    mission = result["mission"] = json.loads(path.read_text())
    done = next(e for e in result["events"] if e["kind"] == "finished")
    held = mission.get("held_s")
    if mission.get("vision_started_s") is not None:
        points = [(r["t"], r["n"], r["e"]) for r in map(json.loads, (folder / "truth.jsonl").open())]
        end = mission["vision_started_s"] + held if held else result.get("acted_s")
        result["true_drift"] = drift(points, mission["vision_started_s"], end)
    close = (result.get("true_drift") or {"max_m": 0})["max_m"] <= LIMIT_M
    summary = json.loads((path.parent / "summary.json").read_text()) if (path.parent / "summary.json").is_file() else {}
    result["slam"] = {k: v for k, v in summary.items() if k.startswith("slam")} | dict(counts=summary.get("counts"))
    helped = lambda: (summary.get("slam_used") or 0) > 20 and (path.parent / "slam_map.jpg").is_file()
    if name == "vision_land_now":
        result["passed"] = bool(done["landed"] and mission.get("land_requested") and held < 30)
        return
    if name == "vision_pilot":
        result["passed"] = bool(not done["landed"] and mission["pilot_takeover"]["confirmed"] and mission["gps_restored"] and result["takeover_s"] < 1.)
        return
    if "vision_route" in mission and "held_s" in mission:
        result["passed"] = judge_route(result, mission, done, folder, path.parent)
        return
    if name.startswith("vision_"):      # It never got to fly on vision.
        return
    if case["plan"]["pattern"] == "search":
        result["passed"] = judge_search(name, result, mission, done, folder, path.parent)
        return
    if case.get("check"):
        result["passed"] = bool(result.get("check_ok") and done and done["landed"])
        return
    if case.get("debug"):
        result["passed"] = bool(result.get("debug_ok") and done["landed"])
        return
    if name.endswith("every_mode"):
        rows = result.get("every_mode", [])
        result["passed"] = bool(result.get("every_mode_done") and len(rows) == 7 and result["loiter_left_alone"] and result["held_stick_left_alone"]
                                and all(r["stayed_while_resting"] and r["took_s"] is not None and r["took_s"] < 1.5 for r in rows))
        return
    result["passed"] = {
        "hold": lambda: done["landed"] and held >= 60 and close,
        "slam_hold": lambda: done["landed"] and held >= 60 and close and helped(),
        **dict.fromkeys(("slam_dies", "slam_hangs"), lambda: done["landed"] and held >= 60 and close and
                        any("optical flow alone" in e.get("text", "") for e in result["events"])),
        "slam_line": lambda: done["landed"] and len(mission["legs"]) == 2 and helped(),
        "low_throttle": lambda: done["landed"] and "throttle" in (done.get("problem") or ""),
        "modes": lambda: (done["landed"] and result["saved"] and not result["missing"] and all(result["in_flight"])
                          and not result.get("wrote_in_flight") and not set(result["refused"]) - {"SMART_RTL"}),
        "line": lambda: done["landed"] and len(mission["legs"]) == 2,
        "square": lambda: done["landed"] and len(mission["legs"]) == 4,
        **dict.fromkeys(("land_now", "slam_land_now"), lambda: done["landed"] and mission.get("land_requested") and held < 20 and close),
        **dict.fromkeys(("laptop_gone", "slam_laptop_gone"), lambda: done["landed"] and held >= 20 and close),
        "lua_no_move": lambda: done["landed"] and held >= 20 and close,
        **dict.fromkeys([n for n, c in CASES.items() if c.get("lua") and "at" in c],
                        lambda: not done["landed"] and result["takeover_s"] < 1. and any("Pilot moved" in t for t in result["source"])
                        and (name != "lua_pi_dead_hold" or any("back on GPS" in t for t in result["source"]))),
        **dict.fromkeys(PILOT, lambda: not done["landed"] and mission["pilot_takeover"]["confirmed"]
                        and (name == "landing" or mission["gps_restored"]) and close),
    }[name]()


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", default=list(CASES))
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--first", type=int, default=0, help="number of the first repeat, to continue a series")
    args = parser.parse_args()
    if sys.platform != "linux" or set(args.cases) - set(CASES):
        parser.error(f"Run in the Ubuntu VM with cases from: {', '.join(CASES)}")
    output = ROOT / "output" / f"flow_station_sitl_{datetime.now():%Y%m%d_%H%M%S}"
    output.mkdir(parents=True)
    results = []
    for name, run in ((name, run) for name in args.cases for run in range(args.first, args.first + args.repeat)):
        label = f"{name}_{run}" if args.repeat > 1 or args.first else name
        with TemporaryDirectory(prefix="flow-station-") as temporary:
            folder = Path(temporary) / name
            folder.mkdir()
            try:
                result = await fly(name, CASES[name], firmware_binary(folder), folder, run)
            except Exception as error:
                result = dict(case=name, passed=False, error=f"{type(error).__name__}: {error}")
            (folder / "station.json").write_text(json.dumps(result, indent=2, default=str))
            shutil.copytree(folder, output / label, ignore=shutil.ignore_patterns(
                "arducopter", "eeprom.bin", "ground.png", "terrain", "world.sdf"))
        results.append(result)
        print(f"{'PASS' if result['passed'] else 'FAIL'} {label}: drift {(result.get('true_drift') or {}).get('max_m')} "
              f"{result.get('error') or (result.get('mission') or {}).get('error') or ''}", flush=True)
        (output / "summary.json").write_text(json.dumps(results, indent=2, default=str))
    print(output)
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
