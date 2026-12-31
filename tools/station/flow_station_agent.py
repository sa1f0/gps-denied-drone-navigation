"""Runs on the Pi for the X500 Station app. Reads JSON lines from SSH and reports back."""
import asyncio
import fcntl
import json
import os
from pathlib import Path
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from localnav.flow_station import Emitter, Station
from localnav.pixhawk_setup import BOOTLOADER

PORTS = Path("/dev/serial/by-id")
PREFIX = "@X500 "


class Printed:
    """Sends print() output from the flight code to the laptop without ever blocking it."""

    def __init__(self, emit):
        self.emit, self.rest = emit, ""

    def write(self, text):
        *lines, self.rest = (self.rest + text).split("\n")
        for line in lines:
            if line.strip():
                self.emit("log", text=line.strip())
        return len(text)

    def flush(self):
        pass


def devices():
    """A Pixhawk that waits in its bootloader is left out, because it can't fly or answer. The update finds it by itself."""
    return sorted(p.name for p in PORTS.glob("*") if not BOOTLOADER.search(p.name)) if PORTS.is_dir() else []


def lock():
    """The older Ground Station uses the same lock, so the two never share the Pixhawk or camera."""
    path = Path.home() / ".cache/x500-fc.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("a")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return None
    return stream


async def serve(emit):
    station = Station(emit, Path("output"))
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=1 << 20)
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    report = asyncio.create_task(station.report())
    jobs = set()
    emit("ready", devices=devices(), calibration=Path("calibration/camera.json").is_file())
    try:
        while line := await reader.readline():
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if message.get("do") == "devices":
                emit("ready", devices=devices(), calibration=Path("calibration/camera.json").is_file())
                continue
            if message.get("do") == "fc" and message.get("device"):
                if message["device"] not in devices():
                    emit("error", text="That Pixhawk USB device is no longer connected.")
                    continue
                message = dict(do="fc", address=f"serial://{PORTS / message['device']}:{int(message.get('baud', 115200))}")
            elif message.get("do") == "fc":
                message = dict(do="fc")
            # Land and cancel must get through while a slow request is still running.
            job = asyncio.create_task(station.handle(message))
            jobs.add(job)
            job.add_done_callback(jobs.discard)
    finally:
        await station.close()
        report.cancel()


def main():
    for name in (signal.SIGHUP, signal.SIGPIPE):
        signal.signal(name, signal.SIG_IGN)
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1, encoding="ascii")
    emit = Emitter(lambda line: print(PREFIX + line, file=output, flush=True))
    sys.stdout = Printed(emit)
    held = lock()
    if held is None:
        emit("error", text="Another ground station job is using the Pi. A flight in progress will land by itself.", fatal=True)
        emit.close()
        return 3
    asyncio.run(serve(emit))
    emit.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
