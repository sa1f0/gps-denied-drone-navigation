"""Test the app's Pixhawk setup in the Ubuntu VM, without any hardware.

First the settings and the stick takeover script on the real ArduCopter program (simulated): look, change, restart,
read back, look again. Then the firmware writer through a real serial line (a Linux pseudo terminal) to a made-up
bootloader that follows ArduPilot's bl_protocol.cpp, including a cable that is pulled halfway.

    python3 scripts/run_pixhawk_setup_sitl.py
"""
import asyncio
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
import tty

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")]
from localnav import pixhawk_setup
from localnav.flow_station import Station
from localnav.mavlink import Link
from run_flow_hold_sitl import RC_PORT, UDP_PORT, firmware_binary, until
from run_flow_station_sitl import radio
from run_x500_sitl import stock_parameters
from test_pixhawk_setup import Board, BootloaderPort, apj


async def settings(folder):
    base = folder / "base.parm"
    base.write_text("ARMING_SKIPCHK 0\nFS_THR_ENABLE 1\nFS_EKF_ACTION 0\n", encoding="ascii")
    with (folder / "log.txt").open("w") as log:
        child = subprocess.Popen([str(firmware_binary(folder)), "--model", "quad", "--speedup", "1", "-I0", "--rc-in-port", str(RC_PORT),
            f"--serial0=udpclient:127.0.0.1:{UDP_PORT}", "--home=-35.363262,149.165237,584,0",
            "--defaults", f"{stock_parameters('copter.parm')},{base}"], cwd=folder, stdout=log, stderr=subprocess.STDOUT)
    events, sticks = [], asyncio.create_task(radio([1500, 1500, 1000, 1500]))
    station = Station(lambda kind, **f: events.append(dict(kind=kind, **f)), folder / "output", need_pilot=False, make_link=lambda **k: Link(server_port=50058, **k))
    station.script_folder = "scripts"                 # The simulator's folder. On the Pixhawk it is /APM/scripts.
    last = lambda kind: next((e for e in reversed(events) if e["kind"] == kind), None)
    config = dict(hfov_deg=66., camera_frd=(0., 0., .08), range_frd=(0., 0., .2))
    try:
        await station.handle(dict(do="fc", address=f"udpin://127.0.0.1:{UDP_PORT}"))
        await until(lambda: station.link and station.link.fresh("HEARTBEAT", 2), 40, f"No Pixhawk: {last('error')}")
        await station.handle(dict(do="setup_look", config=config))
        plan = last("setup_plan")
        print("needs", {g: [(r[0], r[1], r[2]) for r in rows] for g, rows in plan["groups"].items()}, plan["script"], plan["firmware"], flush=True)
        begun = time.monotonic()
        await station.handle(dict(do="setup_go", token=plan["token"], groups=["safety", "script", "vision"]))
        done = last("setup_done")
        print("done", round(time.monotonic() - begun, 1), "s", done, last("error"), flush=True)
        await station.handle(dict(do="setup_look", config=config))
        again = last("setup_plan")
        left = [r for rows in again["groups"].values() for r in rows]
        print("left", left, again["script"], flush=True)
        return bool(done and done["ok"] and sum(map(len, plan["groups"].values())) > 8 and not left and again["script"]["now"] == again["script"]["to"] and again["token"] != plan["token"])
    finally:
        await station.close()
        sticks.cancel()
        child.terminate()
        child.wait(10)


class Terminal:
    """A bootloader behind a pseudo terminal. `cut` closes the line after that many bytes, once."""

    def __init__(self, board, folder, cut=None):
        self.board, self.path, self.cut = board, folder / "usb-ArduPilot_Pixhawk6X-BL_1-if00", cut
        self.appear()

    def appear(self):
        self.host, device = os.openpty()
        tty.setraw(device)
        self.path.unlink(missing_ok=True)
        self.path.symlink_to(os.ttyname(device))
        self.device = device
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()

    def serve(self):
        model, held, total = BootloaderPort(self.board), b"", 0
        model.out = b""
        while True:
            if not select.select([self.host], [], [], 20)[0]:
                return
            try:
                data = os.read(self.host, 4096)
            except OSError:
                return
            held, total = held + data, total + len(data)
            if self.cut and total > self.cut:                # The cable comes off, and a moment later it is back.
                self.cut = None
                os.close(self.device)
                os.close(self.host)
                self.path.unlink()
                time.sleep(1)
                return self.appear()
            while held:
                size = {0x22: 3, 0x27: (held[1] + 3) if len(held) > 1 else 999}.get(held[0], 2)
                if len(held) < size:
                    break
                command, held = held[:size], held[size:]
                try:
                    model.write(command)
                except OSError:
                    self.path.unlink()
                    return
                os.write(self.host, model.out)
                model.out = b""


def firmware(folder, cut):
    board, seen = Board(), []
    board.where = "bootloader"
    Terminal(board, folder, cut)

    class Ports(pixhawk_setup.Usb):
        def socket(self, path):
            return "1-1" if Path(path).exists() else None
    real = ROOT / "output/pixhawk_firmware/official_4.7.3/arducopter.apj"      # Used if you downloaded it.
    print("firmware file:", "the official one" if real.is_file() else "made up", flush=True)
    image = pixhawk_setup.check_file(real.read_bytes(), "Pixhawk6X") if real.is_file() else pixhawk_setup.read_firmware(apj(), "Pixhawk6X")
    begun = time.monotonic()
    pixhawk_setup.install(Ports(folder), "1-1", image, 53, lambda words, share: seen.append(words))
    print(f"written {len(image)} bytes in {time.monotonic() - begun:.1f} s, erased {board.erased} times", [s for s in seen if "again" in s], flush=True)
    return board.flash == image and board.erased == (2 if cut else 1)


async def main():
    results = {}
    for name, job in (("serial line", lambda f: firmware(f, None)), ("cable pulled", lambda f: firmware(f, 300_000)), ("settings and script", settings)):
        with TemporaryDirectory(prefix="pixhawk-setup-") as temporary:
            try:
                found = job(Path(temporary))
                results[name] = await found if asyncio.iscoroutine(found) else found
            except Exception as error:
                print(name, repr(error), flush=True)
                results[name] = False
        print("PASS" if results[name] else "FAIL", name, flush=True)
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
