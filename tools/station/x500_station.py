"""X500 Station: a desktop ground station for the X500 and its Pi camera.

    python tools/station/x500_station.py          real drone
    python tools/station/x500_station.py --demo   made-up data, nothing is connected
    python tools/station/x500_station.py --check report.json   test the Pi, camera and map, write a report, close
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/station"), str(ROOT)]
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from station_ui.backend import Backend, DemoBackend
from station_ui.theme import style
from station_ui.window import Window

ASSETS = Path(getattr(sys, "_MEIPASS", ROOT / "output/x500_station_build"))
STATE = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "X500 Station"


def check(app, path):
    """Connect with the saved settings and run the camera, the map and SLAM for a few seconds. No missions, no Pixhawk commands."""
    backend = Backend(ASSETS / "STATION_PI.zip", STATE)
    window = Window(backend, STATE)
    report, events = dict(connected=False, pictures=0, problems=[]), []
    backend.event.connect(events.append)
    backend.closed.connect(lambda reason: reason and report["problems"].append(reason))

    def wait(seconds, done=lambda: False):
        end = time.monotonic() + seconds
        while time.monotonic() < end and not done():
            app.processEvents()
            time.sleep(.01)

    s = window.settings
    backend.open(s["host"], s["user"], s["project"], s["key"])
    wait(40, lambda: report["problems"] or any(e["kind"] == "ready" for e in events))
    ready = next((e for e in events if e["kind"] == "ready"), None)
    if ready:
        report.update(connected=True, pixhawk_usb=ready["devices"], calibration_file=ready["calibration"])
        backend.send("camera", on=True, settings=window.camera_settings())
        wait(6)
        frames = [e for e in events if e["kind"] == "frame"]
        report["pictures"] = len(frames)
        if frames:
            report["last_picture"] = {k: frames[-1][k] for k in ("sharpness", "points", "brightness", "exposure_us", "gain", "lens_position")}
        backend.send("check", config=window.vision_config())
        wait(15, lambda: any(e["kind"] == "check" for e in events))
        looked = next((e for e in events if e["kind"] == "check"), None)
        report["check"] = looked and dict(seconds=looked["seconds"], counts=looked["counts"], rows=[f"{r['group']}, {r['name']}: {r['level']}, {r['detail']}" for r in looked["rows"]])
        backend.send("map", on=True, config=window.vision_config(), height_m=1.)
        wait(5)
        places = [e for e in events if e["kind"] == "map_place"]
        report["map"] = dict(updates=len(places), drawings=sum(e["kind"] == "map_picture" for e in events), **({k: places[-1][k] for k in ("state", "photos", "rate_hz")} if places else {}))
        backend.send("map", on=False)
        backend.send("vision", on=True, config=window.vision_config() | dict(slam=True), assume_level_height_m=1.)     # Without a Pixhawk.
        wait(12)
        seen = [e["vision"] for e in events if e["kind"] == "telemetry" and (e.get("vision") or {}).get("slam")]
        report["slam"] = dict(state=seen[-1]["slam"]["state"], photos=seen[-1]["slam"]["photos"], flow_rate_hz=seen[-1]["rate_hz"]) if seen else None
        backend.send("camera", on=False)
        wait(2)
        backend.close()
        wait(3, lambda: not backend.running)
    report["problems"] += [e["text"] for e in events if e["kind"] == "error"]
    Path(path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["pictures"] and not report["problems"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--check", metavar="REPORT", help="Test the Pi and camera and write a report")
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(style())
    app.setWindowIcon(QIcon(str(ASSETS / "station.ico")))
    if args.check:
        return check(app, args.check)
    window = Window(DemoBackend() if args.demo else Backend(ASSETS / "STATION_PI.zip", STATE), STATE)
    window.resize(1360, 820)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
