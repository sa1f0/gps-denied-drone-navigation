"""Simulation only: fly the real Pi station program in Gazebo, with simulated camera and FC.

This runs the same localnav/flow_station.py and flow_mission.py as the Pi. Only the
camera and the link address differ. Gazebo's true position is used for scoring only.
"""
import argparse
import asyncio
from contextlib import ExitStack
from datetime import datetime
import json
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
from run_flow_hold_sitl import (CAMERA_FRD, LIMIT_M, RANGE_FRD, RC_PORT, UDP_PORT, Simulator, firmware_binary, grounded,
                                start_arducopter, start_gazebo, until)
import cv2
from localnav import flight_modes
from localnav.flow_hold import drift
from localnav.flow_station import Station
from localnav.mavlink import Link

HOLD = dict(pattern="flow_hold", height_m=1.5, distance_m=2., hold_s=60.)
CASES = {
    "hold": dict(plan=HOLD),
    "line": dict(plan=dict(pattern="line", height_m=1.5, distance_m=2., hold_s=10.)),
    "square": dict(plan=dict(pattern="square", height_m=1.5, distance_m=2., hold_s=10.)),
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
    # With the script on the Pixhawk, and the Pi's own stick takeover switched off.
    "lua_roll": dict(plan=HOLD, at=12., lua=True),
    "lua_throttle": dict(plan=HOLD, at=6., stick=(2, 1650), lua=True),
    "lua_landing": dict(plan=dict(pattern="hover", height_m=3., distance_m=2., hold_s=3.), phase="landing", at=1.5, stick=(1, 1650), lua=True),
    "lua_pi_dead": dict(plan=dict(pattern="hover", height_m=1.5, distance_m=2., hold_s=40.), phase="hover on GPS", at=4., stick=(3, 1700), lua=True),
    "lua_pi_dead_hold": dict(plan=HOLD, at=12., stick=(0, 1650), lua=True),
    "lua_no_move": dict(plan=HOLD | dict(hold_s=20.), lua=True),
}

PILOT = ("pilot", "yaw", "throttle", "small_roll", "landing", "slam_pilot")     # The pilot moves one stick.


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


async def fly(name, case, binary, folder):
    result, seen = dict(case=name, passed=False), []
    with ExitStack() as stack:
        start_gazebo(folder, stack)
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
        station._message = lambda n, f, ns: (texts.append(dict(f)) if n == "STATUSTEXT" else None, inner(n, f, ns))
        sticks = [1500, 1500, 1000, 1500]     # The Pixhawk only arms with the throttle down.
        config = dict(hfov_deg=66., camera_frd=CAMERA_FRD, range_frd=RANGE_FRD, slam=bool(case.get("slam")))
        first = lambda kind, **match: next((e for e in seen if e["kind"] == kind and all(e.get(k) == v for k, v in match.items())), None)
        jobs = [asyncio.create_task(radio(sticks)), asyncio.create_task(station.report())]
        try:
            await station.handle(dict(do="camera", on=True, settings=dict(lens_position=.67)))
            await station.handle(dict(do="fc", address=f"udpin://127.0.0.1:{UDP_PORT}"))
            await until(lambda: (station.link.fresh("GPS_RAW_INT", 3) or {}).get("fix_type", 0) >= 3, 90, "No GPS fix")
            ask = await try_modes(station, seen, result) if name == "modes" else None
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
            if "at" in case:
                await until(lambda: first("phase", name=case.get("phase", "holding on vision")) or first("finished"), 120, "The hold never began")
                begun = first("phase", name=case.get("phase", "holding on vision"))["t"]
                await until(lambda: simulator.clock() >= begun + case["at"], 90, "Time stopped")
                result["acted_s"] = simulator.clock()
                if name.endswith("land_now"):
                    await station.handle(dict(do="land"))
                elif name in ("slam_dies", "slam_hangs"):
                    worker = next(iter(station.slam._processes.values()))
                    os.kill(worker.pid, signal.SIGKILL if name == "slam_dies" else signal.SIGSTOP)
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
    args = parser.parse_args()
    if sys.platform != "linux" or set(args.cases) - set(CASES):
        parser.error(f"Run in the Ubuntu VM with cases from: {', '.join(CASES)}")
    output = ROOT / "output" / f"flow_station_sitl_{datetime.now():%Y%m%d_%H%M%S}"
    output.mkdir(parents=True)
    results = []
    for name in args.cases:
        with TemporaryDirectory(prefix="flow-station-") as temporary:
            folder = Path(temporary) / name
            folder.mkdir()
            try:
                result = await fly(name, CASES[name], firmware_binary(folder), folder)
            except Exception as error:
                result = dict(case=name, passed=False, error=f"{type(error).__name__}: {error}")
            (folder / "station.json").write_text(json.dumps(result, indent=2, default=str))
            shutil.copytree(folder, output / name, ignore=shutil.ignore_patterns(
                "arducopter", "eeprom.bin", "ground.png", "terrain", "world.sdf"))
        results.append(result)
        print(f"{'PASS' if result['passed'] else 'FAIL'} {name}: drift {(result.get('true_drift') or {}).get('max_m')} "
              f"{result.get('error') or (result.get('mission') or {}).get('error') or ''}", flush=True)
        (output / "summary.json").write_text(json.dumps(results, indent=2, default=str))
    print(output)
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
