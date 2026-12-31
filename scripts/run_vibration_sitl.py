"""Does this ArduCopter version lose control of the throttle when its vibration protection switches on?

Simulation only, with ArduPilot's own simple drone model. After a takeoff it hovers in Loiter. Then the simulated
accelerometers get a constant error, which is how ArduPilot's own test makes the protection switch on.
ArduPilot fixed a throttle fault in this protection in Copter 4.7.3 (pull request 34607).

    python3 scripts/run_vibration_sitl.py            # in the Ubuntu VM
"""
import asyncio
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from localnav.mavlink import Link
from localnav.x500_preflight import firmware_commit, firmware_version, observe
from run_flow_hold_sitl import RC_PORT, UDP_PORT, firmware_binary, until
from run_flow_station_sitl import radio
from run_x500_sitl import stock_parameters
from localnav.x500_preflight import EKF_REQUIRED

HEIGHT_M, WATCH_S = 15., 25.
# (name, protection on, accelerometer error in m/s²)
CASES = (("no vibration", 1, 0.), ("vibration, protection on", 1, 2.), ("vibration, protection off", 0, 2.))


async def fly(name, protection, bias, binary, folder):
    base = folder / "base.parm"
    base.write_text(f"FS_VIBE_ENABLE {protection}\nARMING_SKIPCHK 0\nFS_THR_ENABLE 1\n", encoding="ascii")
    with (folder / "log.txt").open("w") as log:
        child = subprocess.Popen([str(binary), "--model", "quad", "--speedup", "1", "-I0", "--rc-in-port", str(RC_PORT),
            f"--serial0=udpclient:127.0.0.1:{UDP_PORT}", "--home=-35.363262,149.165237,584,0",
            "--defaults", f"{stock_parameters('copter.parm')},{base}"], cwd=folder, stdout=log, stderr=subprocess.STDOUT)
    rows, sticks = [], [1500, 1500, 1000, 1500]
    texts = []

    def receive(kind, fields, ns):
        if kind == "VFR_HUD":
            rows.append((ns / 1e9, fields["throttle"], fields["alt"], fields["climb"]))
        elif kind == "STATUSTEXT":
            texts.append((ns / 1e9, fields["text"]))
    link, pilot = Link(server_port=50058, message_callback=receive), asyncio.create_task(radio(sticks))
    try:
        await link.connect(f"udpin://127.0.0.1:{UDP_PORT}", request_streams=False)
        await observe(link, ((1, 2), (24, 2), (74, 20), (193, 2), (30, 5), (33, 5), (245, 2)))
        await until(lambda: (link.fresh("EKF_STATUS_REPORT", 2) or {}).get("flags", 0) & EKF_REQUIRED == EKF_REQUIRED
                    and (link.fresh("SYS_STATUS", 3) or {}).get("onboard_control_sensors_health", 0) & (1 << 28), 90, "Never ready to arm")
        await link.command(176, [1, 4, 0, 0, 0, 0, 0])
        await link.command(400, [1, 0, 0, 0, 0, 0, 0])
        await link.command(22, [0, 0, 0, 0, 0, 0, HEIGHT_M])
        ground = rows[-1][2]
        await until(lambda: rows[-1][2] - ground > HEIGHT_M - .5, 60, "No takeoff")
        sticks[2] = 1500
        await asyncio.sleep(1)
        await link.command(176, [1, 5, 0, 0, 0, 0, 0])
        await asyncio.sleep(4)
        for i in (1, 2, 3):
            if bias:
                try:
                    await link.system.param.set_param_float(f"SIM_ACC{i}_BIAS_Z", bias)
                except Exception as error:
                    print(name, f"SIM_ACC{i}_BIAS_Z", error)
        begin = time.monotonic()
        await asyncio.sleep(WATCH_S)
    finally:
        pilot.cancel()
        link.close()
        child.terminate()
        child.wait(10)
    shown = [r for r in rows if r[0] >= begin]
    jumps = sum(abs(b[1] - a[1]) > 15 for a, b in zip(shown, shown[1:]))
    about = (link.latest.get("AUTOPILOT_VERSION") or (0, {}))[1]
    return dict(case=name, version=firmware_version(about), commit=firmware_commit(about), readings=len(shown), protection_said=[(round(t - begin, 1), x) for t, x in texts if "ibration" in x],
                throttle_pct=[min(r[1] for r in shown), max(r[1] for r in shown)], throttle_jumps_over_15=jumps,
                height_m=[round(min(r[2] for r in shown) - ground, 2), round(max(r[2] for r in shown) - ground, 2)],
                climb_m_s=[round(min(r[3] for r in shown), 2), round(max(r[3] for r in shown), 2)], rows=[(round(r[0] - begin, 3), *r[1:]) for r in shown])


async def main():
    output = ROOT / "output" / f"vibration_sitl_{datetime.now():%Y%m%d_%H%M%S}"
    output.mkdir(parents=True)
    results = []
    for case in CASES:
        with TemporaryDirectory(prefix="vibration-") as temporary:
            folder = Path(temporary)
            result = await fly(*case, firmware_binary(folder), folder)
            for log in (folder / "logs").glob("*.BIN"):
                shutil.copy(log, output / f"{case[0].replace(' ', '_').replace(',', '')}.BIN")
        results.append(result)
        print({k: v for k, v in result.items() if k != "rows"}, flush=True)
        (output / "summary.json").write_text(json.dumps(results, indent=1))
    print(output)


if __name__ == "__main__":
    asyncio.run(main())
