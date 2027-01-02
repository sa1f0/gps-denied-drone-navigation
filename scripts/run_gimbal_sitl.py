"""Test the app's gimbal levelling on the real ArduCopter program (simulated), in the Ubuntu VM.

It sets the gimbal up as the app does, lets the Pixhawk restart, leans the drone up to 8 degrees each way, and checks
that the servos are told to lean the camera back by the same angle. There are no real servos here.

    python3 scripts/run_gimbal_sitl.py
"""
import asyncio
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from localnav import gimbal
from localnav.flow_station import Station
from localnav.mavlink import Link
from run_flow_hold_sitl import RC_PORT, UDP_PORT, firmware_binary, until
from run_flow_station_sitl import radio
from run_x500_sitl import stock_parameters

ROLL, PITCH = 9, 10


async def main(folder):
    with (folder / "log.txt").open("w") as log:
        child = subprocess.Popen([str(firmware_binary(folder)), "--model", "quad", "--speedup", "1", "-I0", "--rc-in-port", str(RC_PORT),
            f"--serial0=udpclient:127.0.0.1:{UDP_PORT}", "--home=-35.363262,149.165237,584,0",
            "--defaults", str(stock_parameters("copter.parm"))], cwd=folder, stdout=log, stderr=subprocess.STDOUT)
    events, sticks = [], asyncio.create_task(radio([1500, 1500, 1000, 1500]))
    station = Station(lambda kind, **f: events.append(dict(kind=kind, **f)), folder / "output", need_pilot=False, make_link=lambda **k: Link(server_port=50058, **k))
    last = lambda kind: next((e for e in reversed(events) if e["kind"] == kind), None)
    worst, commanded = 0., []

    async def compare(what):
        nonlocal worst
        await asyncio.sleep(3)
        servo, attitude = station.link.fresh("SERVO_OUTPUT_RAW", 2), station.link.fresh("ATTITUDE", 2)
        axes, line = last("gimbal")["axes"], [what]
        for axis, output in (("roll", ROLL), ("pitch", PITCH)):
            lean, a = math.degrees(attitude[axis]), axes[axis]
            told = (servo[f"servo{output}_raw"] - a["middle"]) / a["per_degree"] * (-1 if a["reverse"] else 1)
            worst = max(worst, abs(told + lean))
            commanded.append((axis, told))
            line.append(f"{axis}: drone {lean:+.2f}°, servo {servo[f'servo{output}_raw']} µs = camera {told:+.2f}°")
        print("  ".join(line), flush=True)
    try:
        await station.handle(dict(do="fc", address=f"udpin://127.0.0.1:{UDP_PORT}"))
        await until(lambda: station.link and station.link.fresh("HEARTBEAT", 2), 40, f"No Pixhawk: {last('error')}")
        await station.handle(dict(do="gimbal"))
        print("before", last("gimbal"), flush=True)
        await station.handle(dict(do="gimbal_setup", roll=ROLL, pitch=PITCH))
        print("after", last("gimbal"), last("error"), flush=True)
        await asyncio.sleep(12)                           # The attitude settles after the restart.
        await compare("level")
        for name in ("AHRS_TRIM_Y", "AHRS_TRIM_X"):       # Mounting trim: for the Pixhawk the drone now leans.
            await station.parameters.read([name])
            for lean in (.14, -.14):
                await station.parameters.write(name, lean)
                await compare(f"{name} {lean:+.2f}")
            await station.parameters.write(name, 0.)
        await station.handle(dict(do="gimbal_turn", axis="pitch", middle=1534, per_degree=11.5, reverse=True))
        await station.parameters.write("AHRS_TRIM_Y", .14)
        await compare("moved, reversed")
        await station.restart_pixhawk()
        await station.handle(dict(do="gimbal"))
        kept = last("gimbal")
        print("after another restart", kept["axes"], last("error"), flush=True)
        both = all(any(a == axis and side * t > 5 for a, t in commanded) for axis in gimbal.AXES for side in (1, -1))
        print("largest difference", round(worst, 2), "degrees, leaned both ways:", both, flush=True)
        return bool(worst < .5 and both and kept["ready"] and abs(kept["axes"]["pitch"]["middle"] - 1534) < 1 and not last("error"))
    finally:
        await station.close()
        sticks.cancel()
        child.terminate()
        child.wait(10)


if __name__ == "__main__":
    with TemporaryDirectory() as place:
        passed = asyncio.run(main(Path(place)))
    print("PASS" if passed else "FAIL")
    raise SystemExit(0 if passed else 1)
