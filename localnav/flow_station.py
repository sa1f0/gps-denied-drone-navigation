"""The Pi side of the ground station: camera, vision, Pixhawk telemetry and missions.

One process owns all of them, so the camera you tune is the camera that flies. Messages
from the laptop go to `handle`, and everything reported back goes through `emit`.

If the laptop disconnects, a flight that has already armed carries on and lands by
itself. Nothing arms without the one-time token from the confirmation step.
"""
import asyncio
import base64
from collections import deque
from datetime import datetime
from functools import partial
import json
import math
from pathlib import Path
import secrets
import shutil
import threading
import time

import cv2
import numpy as np

from . import flight_modes, gimbal, pixhawk_setup, takeoff_debug
from .crosshair_search import SearchRuntime, draw_result
from .flight_report import make_report
from .flow_mission import ON_VISION, FlowMission, Plan
from .flow_pipeline import FlowPipeline, PipelineConfig
from .flow_runtime import SILENCE_S, STREAMS as FLOW_STREAMS, FlowRuntime, Output, Recorder
from .geometry import body_to_ned
from .guided_bench import arm_briefly, spin_one
from .lens_calibration import Collector, finish, save
from .live_camera import LiveCamera, picture_quality
from .mavlink import Link
from .pixhawk_setup import SetupError
from .quick_check import HandsOn, ask_version, differences, prearm_messages, run_check, save_good
from .slam_runtime import SlamPipeline, SlamRuntime, map_photo, save_map, slam_process, stop_process
from .station_map import StationMap
from .x500_guided import STREAMS as FLIGHT_STREAMS, MissionStopped, StickGuard, stable_preflight
from .x500_preflight import MODES, FIRMWARE, FIRMWARE_COMMIT, RC_RECEIVER_BIT, firmware_commit, firmware_version, observe, read_parameters, sensor_health, snapshot

CONFIRM_S = 60.
URGENT = {"land", "cancel", "go", "motor_go", "motor_stop"}   # These never wait behind a slower request.
SAVE_MAP_S = 15.
LEAST_FREE = 1.5e9                   # A recording by hand stops here, before the Pi's card is full.
BOARD_EVERY_S, BOARD_THREADS = .25, 2     # Looking without a pause on all four cores took the Pi from 2.6 to 7.1 W.
SLAM_EVERY_S = .4                    # More often slows the flow on the Pi and corrects no better.
channels = lambda link: [(link.fresh("RC_CHANNELS", 1.2) or {}).get(f"chan{i}_raw") or 0 for i in range(1, 9)]
CONFIG_KEYS = ("hfov_deg", "camera_yaw_deg", "stabilised", "max_range_m", "use_pressure", "camera_frd", "range_frd")


def streams():
    rates = {}
    for number, hz in (*FLIGHT_STREAMS, *FLOW_STREAMS, (32, 20), (74, 4), (242, 1), (36, 10)):      # 36: what the gimbal's servos were told.
        rates[number] = max(hz, rates.get(number, 0))
    return tuple(rates.items())


def plain(value):
    """For JSON: NumPy's numbers, True and False become Python's. As text, "False" would count as true."""
    return value.tolist() if isinstance(value, (np.generic, np.ndarray)) else str(value)


class Emitter:
    """Writes to the laptop from its own thread. A slow Wi-Fi link can never pause the flight code."""

    def __init__(self, write, limit=400):
        self.write, self.limit = write, limit
        self.lines, self.frame, self.closed, self.dropped = [], None, False, 0
        self.ready = threading.Condition()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def __call__(self, kind, **fields):
        with self.ready:
            if kind == "frame":
                self.frame = fields   # Only the newest picture matters.
            elif len(self.lines) >= self.limit:
                self.dropped += 1
                return
            else:
                self.lines.append((kind, fields))
            self.ready.notify()

    def _run(self):
        while True:
            with self.ready:
                while not self.lines and self.frame is None and not self.closed:
                    self.ready.wait()
                batch, self.lines = self.lines, []
                if self.frame is not None:
                    batch.append(("frame", self.frame))
                    self.frame = None
                if not batch and self.closed:
                    return
            for kind, fields in batch:
                try:
                    self.write(json.dumps(dict(kind=kind, **fields), ensure_ascii=True, default=plain))
                except (OSError, ValueError):
                    pass   # The laptop is gone. Keep draining so nothing piles up.

    def close(self, timeout=2):
        with self.ready:
            self.closed = True
            self.ready.notify()
        self.thread.join(timeout)


def number(value, digits=2):
    return round(float(value), digits) if isinstance(value, (int, float)) and math.isfinite(value) else None


class Station:
    def __init__(self, emit, output, *, make_camera=LiveCamera, make_link=Link, clock=time.monotonic, need_pilot=True, make_slam=slam_process, usb=None):
        self.emit, self.output = emit, Path(output)
        self.make_camera, self.make_link, self.clock, self.need_pilot = make_camera, make_link, clock, need_pilot
        self.make_slam, self.slam, self.slam_state, self.closing = make_slam, None, None, False
        self.loop, self.queue = None, asyncio.Lock()
        self.link = self.camera = self.runtime = self.flow_task = self.recorder = self.folder = None
        self.mission = self.mission_task = self.level_task = self.quiet_task = self.guard_task = None
        self.phase, self.token, self.answer = None, None, None
        self.vision_config, self.preview_busy, self.preview_at = PipelineConfig(), False, 0.
        self.recording_since, self.last_vision = None, None
        self.parameters = self.mode_values = None
        self.map = self.collector = self.lens_result = None
        self.hands_task, self.all_values, self.picture_at, self.quality = None, None, deque(maxlen=60), None
        self.usb, self.address, self.setup, self.setup_task = usb or pixhawk_setup.Usb(), None, None, None
        self.script_folder = pixhawk_setup.SCRIPT_FOLDER
        self.gimbal_values = None
        self.debug_task = self.motor_task = self.motor_answer = self.motor_token = None
        self.motor_stopping = False
        self.board_busy, self.jobs, self.calibration_file = False, set(), Path("calibration/camera.json")
        self.unfinished, self.board_at, self.cv_threads = self.output / "lens_calibration_unfinished.json", 0., cv2.getNumThreads()

    # Laptop messages -------------------------------------------------------------------

    async def handle(self, message):
        action = message.get("do")
        method = getattr(self, f"do_{action}", None) if isinstance(action, str) else None
        if method is None:
            return self.emit("error", text=f"Unknown request: {action}")
        values = {k: v for k, v in message.items() if k != "do"}
        try:
            if action in URGENT:
                await method(**values)
            else:
                async with self.queue:
                    await method(**values)
            self.emit("state", **self.state())
        except (RuntimeError, ValueError, TypeError, OSError, asyncio.TimeoutError) as error:
            self.emit("error", action=action, text=str(error) or type(error).__name__)

    def state(self):
        return dict(camera=self.camera is not None, vision=self.runtime is not None, fc=self.link is not None,
                    recording=self.recorder is not None, map=self.map is not None, calibrating=self.collector is not None, mission=self.mission is not None, motor=self.motor_task is not None, phase=self.phase,
                    folder=str(self.folder) if self.folder else None,
                    camera_settings=self.camera.settings if self.camera else None)

    def idle(self):
        if self.mission:
            raise RuntimeError("Wait for the mission to finish first.")
        if self.motor_task:
            raise RuntimeError("Wait for the motor test to finish first.")

    async def do_camera(self, on, settings=None):
        self.idle()
        await self.stop_vision()
        await self.stop_map()
        self.collector = None
        if self.camera:
            camera, self.camera = self.camera, None
            await asyncio.to_thread(camera.close)
        if on:
            self.loop = asyncio.get_running_loop()
            camera = self.make_camera(settings or {}, lambda item: self.loop.call_soon_threadsafe(self._image, item))
            camera.start()
            await asyncio.to_thread(camera.started.wait, 10)
            if camera.error:
                raise RuntimeError(f"The camera didn't start: {camera.error}")
            self.camera = camera

    async def do_tune(self, settings):
        self.idle()
        if not self.camera:
            raise RuntimeError("Start the camera first.")
        if {"width", "height"} & set(settings):
            raise ValueError("Restart the camera to change the image size.")
        self.camera.apply(settings)

    async def do_autofocus(self):
        self.idle()
        if not self.camera:
            raise RuntimeError("Start the camera first.")
        self.camera.autofocus(lambda ok, lens: self.loop.call_soon_threadsafe(
            lambda: self.emit("focus", ok=ok, lens_position=lens)))

    async def do_fc(self, address=None):
        self.idle()
        await self.stop_vision()
        await self.stop_map()
        if self.quiet_task:
            self.quiet_task.cancel()
            self.quiet_task = None
        if self.guard_task:
            self.guard_task.cancel()
            self.guard_task = None
        await self.stop_hands_on()
        await self.stop_debug()
        self.all_values = None
        if self.link:
            link, self.link = self.link, None
            self.parameters = self.mode_values = None
            link.close()
        if address:
            link = self.make_link(message_callback=self._message)
            try:
                await link.connect(address, request_streams=False)
            except BaseException:
                link.close()
                raise
            self.link, self.parameters, self.address = link, flight_modes.Parameters(link), address
            await observe(link, streams())
            if self.need_pilot:
                self.guard_task = asyncio.create_task(self._guard_sticks(link))
            if (await read_parameters(link, ("VISO_TYPE",)))["VISO_TYPE"] == 1:
                self.quiet_task = asyncio.create_task(self._stay_present(link))

    async def _guard_sticks(self, link):
        """Outside a mission of ours, moving a stick in any automatic mode gives the pilot Alt Hold."""
        while True:
            try:
                guard = await StickGuard.configured(link, {}, lambda *a, **k: None)
                self.emit("log", text="Moving any stick switches every automatic mode to Alt Hold.")
                await guard.watch(self.watching_sticks, lambda text: self.emit("log", text=text))
            except MissionStopped as error:
                self.emit("log", text=f"Stick takeover is off outside missions: {error}")
                return
            except Exception as error:
                self.emit("log", text=f"Stick takeover: {error!r}. Trying again.")
                await asyncio.sleep(2)

    def watching_sticks(self):
        """True while the mission watches the sticks itself, so only one of the two reacts."""
        pilot = getattr(self.mission, "pilot", None)
        return bool(pilot and pilot.supervising)

    async def _stay_present(self, link):
        """With vision enabled, the Pixhawk refuses to arm in any mode unless vision messages arrive.

        Outside a vision hold these say "no measurement" (quality -1), so the position ignores them.
        """
        output = Output()
        while True:
            if self.runtime is None or self.runtime.send is None:
                try:
                    await link.send("ODOMETRY", output.message(self.clock(), None))
                except Exception as error:
                    self.emit("log", text=f"Vision presence message: {error!r}")
                    await asyncio.sleep(1)
            await asyncio.sleep(SILENCE_S)

    async def do_mode(self, name):
        self.idle()
        if name not in flight_modes.MODES or not self.link:
            raise ValueError("Connect the Pixhawk and choose a listed mode.")
        beat = self.link.fresh("HEARTBEAT", 2.5)
        if beat is None:
            raise RuntimeError("No fresh Pixhawk heartbeat.")
        if beat["base_mode"] & 128 and name != "LAND":
            raise RuntimeError("The drone is armed. Change flight modes with the transmitter.")
        mode = flight_modes.MODES[name]
        try:
            await self.link.command(176, [1, mode.number, 0, 0, 0, 0, 0], timeout=3)
        except RuntimeError as error:
            why = " It only works after a takeoff with good GPS." if name == "SMART_RTL" else " It needs a good GPS position first." if mode.gps else ""
            raise RuntimeError(f"The Pixhawk refused {mode.title}.{why}") from error

    def require_disarmed(self):
        """Settings only change on the ground, and only while a fresh heartbeat proves it."""
        self.idle()
        beat = self.link.fresh("HEARTBEAT", 2.5) if self.link else None
        if beat is None:
            raise RuntimeError("Connect the Pixhawk first. Its heartbeat is missing.")
        if beat["base_mode"] & flight_modes.ARMED:
            raise RuntimeError("The drone is armed. Settings can only change while it is disarmed.")

    async def do_check(self, config=None):
        """Check the Pi, the camera, the Pixhawk and all its settings at once. This changes nothing."""
        self.idle()
        await self.stop_hands_on()
        if self.link and self.armed():
            raise RuntimeError("The drone is armed. Check it on the ground, disarmed.")
        settings = self.pipeline_config(config)
        result, values = await run_check(self.link, self.parameters, self.output, camera=lambda: self.camera_state(settings),
                                         camera_frd=settings.camera_frd, temperature=pi_temperature)
        self.all_values = values or None
        self.emit("check", **result)

    def camera_state(self, settings):
        if not self.camera:
            return None
        recent = [t for t in self.picture_at if time.monotonic() - t < 1.5]
        return dict(error=self.camera.error, rate_hz=len(recent) / 1.5, wanted_hz=self.camera.settings.get("fps") or 20, calibrated=settings.calibration is not None,
                    points=(self.quality or {}).get("points"), brightness=(self.quality or {}).get("brightness"), lens_position=self.camera.settings.get("lens_position"))

    async def do_save_good(self):
        """Keep every Pixhawk setting from the last check on the Pi. Nothing is written to the Pixhawk."""
        self.idle()
        if not self.all_values:
            raise RuntimeError("Run the check first, with the Pixhawk connected.")
        about = (self.link.latest.get("AUTOPILOT_VERSION") or (0, {}))[1] if self.link else {}
        await asyncio.to_thread(save_good, self.output, self.all_values, firmware_version(about))
        self.emit("good_saved", settings=len(self.all_values))

    # Updating and setting up the Pixhawk -------------------------------------------------

    async def do_setup_look(self, config=None):
        """What the Pixhawk needs. This only reads. The answer has a token that starts exactly this."""
        self.idle()
        await self.stop_hands_on()
        self.setup, camera_frd = None, self.pipeline_config(config).camera_frd
        version = commit = problem = None
        if self.link:
            self.require_disarmed()
            await ask_version(self.link)
            board, values = await pixhawk_setup.board_name(self.link), await self.parameters.read_all()
            if not values:
                raise RuntimeError("Not every setting arrived from the Pixhawk. Try again.")
            about = (self.link.latest.get("AUTOPILOT_VERSION") or (0, {}))[1]
            version, commit = firmware_version(about), firmware_commit(about)
            port = str(self.address or "").removeprefix("serial://").rsplit(":", 1)[0]
            socket = self.usb.socket(port) if port.startswith("/dev/") else None
            if board not in pixhawk_setup.BOARDS:
                problem = f"This is a {board or 'board without a name'}. The app only updates a Pixhawk 6X. Use QGroundControl."
            elif socket is None:
                problem = "The app updates over the Pixhawk's own USB cable to the Pi."
        else:
            old = pixhawk_setup.unfinished(self.output)
            port = old and await asyncio.to_thread(self.usb.bootloader)
            if not port:
                raise RuntimeError("Connect the Pixhawk first.")
            board, values, socket = old["board"], old["values"], self.usb.socket(port)
        needed = version != FIRMWARE or not (commit or "").startswith(FIRMWARE_COMMIT)
        groups = pixhawk_setup.wanted_settings(values, camera_frd)
        self.setup = dict(token=secrets.token_hex(8), board=board, socket=socket, camera_frd=camera_frd, rescue=self.link is None,
                          can_update=problem is None, names={g: [r[0] for r in rows] for g, rows in groups.items()})
        installed = values.get("STKT_VERSION")
        self.emit("setup_plan", token=self.setup["token"], board=board, rescue=self.setup["rescue"], groups=groups, settings_read=len(values),
                  firmware=dict(now=version, to=FIRMWARE, needed=needed, problem=problem),
                  script=dict(now=installed, to=pixhawk_setup.script_version()))

    async def do_setup_go(self, token, firmware=False, groups=()):
        """Do the chosen parts. It carries on by itself if the laptop disconnects."""
        self.idle()
        plan, self.setup = self.setup, None
        if not plan or token != plan["token"]:
            raise RuntimeError("Look at the Pixhawk again first.")
        groups = [g for g in ("safety", "script", "vision") if g in groups]
        if firmware and not plan["can_update"]:
            raise RuntimeError("The app can't update this Pixhawk.")
        if plan["rescue"] and not firmware:
            raise RuntimeError("This Pixhawk has no flight program. Update its firmware first.")
        if not firmware and not groups:
            raise ValueError("Nothing was chosen.")
        await self.stop_hands_on()
        self.setup_task = asyncio.create_task(self._set_up(plan, firmware, groups))
        try:
            await asyncio.shield(self.setup_task)
        finally:
            if self.setup_task.done():
                self.setup_task = None

    async def _set_up(self, plan, firmware, groups):
        done, step = [], "Reading every setting"

        def note(words, share=None):
            nonlocal step
            step = words
            self.emit("setup", words=words, share=share)
        try:
            before = None
            if firmware:
                note("Getting the firmware")
                image = await asyncio.to_thread(pixhawk_setup.get_firmware, self.output / "pixhawk_firmware", plan["board"])
                if plan["rescue"]:
                    before = (pixhawk_setup.unfinished(self.output) or {}).get("values")
                else:
                    before = await self._all_settings(note)
                    about = (self.link.latest.get("AUTOPILOT_VERSION") or (0, {}))[1]
                    kept = await asyncio.to_thread(pixhawk_setup.keep_backup, self.output, before, firmware_version(about), plan["board"])
                    self.emit("log", text=f"Every setting is kept on the Pi in output/pixhawk_settings/{kept.name}")
                    self.require_disarmed()
                    note("Restarting into the bootloader")
                    try:
                        await self.link.command(246, [3, 0, 0, 0, 0, 0, 0], timeout=3)
                    except asyncio.TimeoutError:
                        pass                     # It restarts at once, so the answer may be lost.
                    await self.do_fc(None)
                await asyncio.to_thread(pixhawk_setup.install, self.usb, plan["socket"], image, pixhawk_setup.BOARDS[plan["board"]], note)
                note("Starting the new firmware")
                await self._find_again(plan["socket"])
                await ask_version(self.link)
                about = (self.link.latest.get("AUTOPILOT_VERSION") or (0, {}))[1]
                if firmware_version(about) != FIRMWARE or not (firmware_commit(about) or "").startswith(FIRMWARE_COMMIT):
                    raise SetupError(f"After the update the Pixhawk says it runs {firmware_version(about)}, not {FIRMWARE}.")
                pixhawk_setup.finished(self.output)
                done.append(f"Firmware {FIRMWARE} is on the Pixhawk and was checked.")
            now = await self._all_settings(note)
            if before:
                changed = differences(before, now)
                self.emit("setup_changed", changed=changed)
                done.append(f"The update itself changed {len(changed)} settings." if changed else "The update kept all your settings.")
            if groups:
                if not firmware:
                    await asyncio.to_thread(pixhawk_setup.keep_backup, self.output, now, None, plan["board"])
                    pixhawk_setup.finished(self.output)
                found = pixhawk_setup.wanted_settings(now, plan["camera_frd"])
                # Only what the pilot saw and confirmed.
                rows = [r for g in groups for r in found[g] if r[0] in plan["names"][g]]
                written = await pixhawk_setup.write_settings(self.parameters, rows, self.require_disarmed, lambda name: note(f"Saving {name}"))
                script = "script" in groups and now.get("STKT_VERSION") != pixhawk_setup.script_version()
                if script:
                    note("Copying the stick takeover script")
                    await pixhawk_setup.copy_script(self.link, self.script_folder)
                if written or script:
                    self.require_disarmed()
                    note("Restarting the Pixhawk")
                    await self.restart_pixhawk(plan["socket"])
                    await asyncio.sleep(3)       # Scripts begin a moment after everything else.
                    now = await self._all_settings(note)
                    missing = [n for n, v in written.items() if now.get(n) is None or not flight_modes.same(now[n], v)]
                    if missing:
                        raise SetupError(f"After the restart these settings are not as saved: {', '.join(missing)}")
                    if "script" in groups and now.get("STKT_VERSION") != pixhawk_setup.script_version():
                        raise SetupError("The stick takeover script is on the SD card but isn't running. Look at Messages on the Logs page.")
                done.append(f"{len(written)} settings were saved and read back after a restart." if written else "All chosen settings were already right.")
                if "script" in groups:
                    done.append("The stick takeover script runs on the Pixhawk.")
            self.all_values = now
            self.emit("setup_done", ok=True, done=done, text=None)
        except Exception as error:
            text = str(error) or type(error).__name__
            self.emit("setup_done", ok=False, done=done, text=f"{step}: {text}")

    async def _all_settings(self, note):
        note("Reading every setting")
        self.require_disarmed()
        for _ in range(3):
            if values := await self.parameters.read_all():
                return values
        raise SetupError("Not every setting arrived from the Pixhawk.")

    async def restart_pixhawk(self, socket=None):
        if socket is None and self.usb and str(self.address).startswith("serial:///dev/"):
            socket = self.usb.socket(self.address.removeprefix("serial://").rsplit(":", 1)[0])
        try:
            await self.link.command(246, [1, 0, 0, 0, 0, 0, 0], timeout=3)
        except asyncio.TimeoutError:
            pass                                 # It restarts at once, so the answer may be lost.
        address = self.address
        await self.do_fc(None)
        await asyncio.sleep(3)
        await self._find_again(socket, address)

    async def _find_again(self, socket, address=None, wait_s=90.):
        """Connect to the Pixhawk after it restarted. Its port may have a new name."""
        end, problem = time.monotonic() + wait_s, "it didn't come back on USB"
        while time.monotonic() < end:
            port = await asyncio.to_thread(self.usb.flight, socket) if socket else None
            if port or (address and not socket):
                try:
                    await self.do_fc(f"serial://{port}:115200" if port else address)
                    end_beat = time.monotonic() + 10
                    while time.monotonic() < end_beat:
                        if self.link.fresh("HEARTBEAT", 2.):
                            return
                        await asyncio.sleep(.2)
                    problem = "it sends no heartbeat"
                except Exception as error:
                    problem = str(error) or type(error).__name__
            await asyncio.sleep(1)
        raise SetupError(f"The Pixhawk restarted, but {problem}. Unplug its USB cable, plug it in again and check it.")

    async def do_hands_on(self, on):
        """Follow the sticks, the switch and the drone while the pilot moves them by hand."""
        self.idle()
        await self.stop_hands_on()
        if on:
            self.require_disarmed()
            if not self.all_values:
                raise RuntimeError("Run the check first.")
            self.hands_task = asyncio.create_task(self._follow_hands(HandsOn(self.all_values)))

    async def do_bench_settings(self):
        """End the movement test and send every setting from the last check, for the report on the laptop."""
        self.idle()
        await self.stop_hands_on()
        if not self.all_values:
            raise RuntimeError("Run the check first, with the Pixhawk connected.")
        self.emit("bench_settings", values=self.all_values)

    async def _follow_hands(self, hands):
        shown = None
        while self.link and not self.armed():
            rows, finished = hands.update(self.link)
            if rows != shown:
                self.emit("hands_on", rows=rows, finished=finished)
                shown = rows
            if finished:
                return
            await asyncio.sleep(.1)
        self.emit("hands_on", rows=[], finished=False)

    async def stop_hands_on(self):
        job, self.hands_task = self.hands_task, None
        if job:
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)

    # Debugging before takeoff -----------------------------------------------------------

    async def do_debug(self, on):
        """Show live what still stops the drone from arming. This only reads."""
        await self.stop_debug()
        if on:
            self.idle()
            if not self.link:
                raise RuntimeError("Connect the Pixhawk first.")
            watcher = takeoff_debug.Watcher(await takeoff_debug.read_settings(self.parameters))
            self.debug_task = asyncio.create_task(self._debug(self.link, watcher))

    async def _debug(self, link, watcher):
        async def ask():
            while True:
                if not self.armed() and not self.motor_task and not self.mission:
                    watcher.reasons = await prearm_messages(link)
                await asyncio.sleep(4)
        asking = asyncio.create_task(ask())
        try:
            while self.link is link and not self.mission:
                try:
                    self.emit("debug", **watcher.update(link))
                except Exception as error:
                    self.emit("log", text=f"Debug: {error!r}")
                await asyncio.sleep(.5)
        finally:
            asking.cancel()
            await asyncio.gather(asking, return_exceptions=True)

    async def stop_debug(self):
        job, self.debug_task = self.debug_task, None
        if job:
            job.cancel()
            await asyncio.gather(job, return_exceptions=True)

    async def do_motor(self, motor=None, arm=False, props_off=False):
        """Turn one motor for a moment. Or, with `arm`, arm in Guided as a mission does, after a second confirmation, and disarm."""
        self.require_disarmed()
        if props_off is not True:
            raise RuntimeError("Take the propellers off and confirm it first.")
        if not arm and motor not in (1, 2, 3, 4):
            raise ValueError("Choose one of the four motors.")
        volts = (self.link.fresh("SYS_STATUS", 3) or {}).get("voltage_battery") or 0
        if 0 < volts < 10_000:
            raise RuntimeError(f"The flight battery reads {volts / 1000:.1f} V. The motors need it: plug it in, with the propellers off.")
        await self.stop_hands_on()
        self.motor_stopping = False
        self.motor_task = job = asyncio.create_task(self._turn_motor(self.link, motor, bool(arm)))

        def ended(_):
            if self.motor_task is job:           # Stopped before it even began.
                self.motor_task = None
                self.emit("motor", stage="done", motor=motor, arm=bool(arm), still_armed=False, error="Stopped.")
                self.emit("state", **self.state())
        job.add_done_callback(ended)

    async def _turn_motor(self, link, motor, arm):
        result = dict(normal_arm_confirmed=False, motor_command_accepted=False, disarm_confirmed=False)
        try:
            await observe(link, ((36, 12),))
            if arm:
                params = await read_parameters(link, ("AHRS_EKF_TYPE", "EK3_ENABLE", "EK3_SRC1_POSXY", "GPS_HDOP_GOOD", "ARMING_SKIPCHK", "FS_THR_ENABLE", "DISARM_DELAY"))
                if not (params["DISARM_DELAY"] or 0) > 0:
                    raise MissionStopped("DISARM_DELAY must be above 0, so the Pixhawk disarms by itself if the Pi stops.")
                if params["ARMING_SKIPCHK"] != 0 or not (params["FS_THR_ENABLE"] or 0) > 0:
                    raise MissionStopped("Every check before arming and the action for a lost transmitter must be on. Setup can do both.")
                self.emit("motor", stage="checking")
                await stable_preflight(link, params)
                await self._confirm_motor()
                self.emit("motor", stage="turning")
                sticks = asyncio.create_task(self._stop_on_sticks(link, channels(link), result))
                try:
                    await arm_briefly(link, params, result)
                finally:
                    sticks.cancel()
            else:
                self.emit("motor", stage="turning")
                await spin_one(link, motor, result)
        except asyncio.CancelledError:
            result["error"] = "You moved the transmitter, so it stopped." if result.pop("moved", False) else "Stopped."
        except Exception as error:
            result["error"] = str(error) or type(error).__name__
        finally:
            self.motor_task = None
            self.emit("motor", stage="done", motor=motor, arm=arm, still_armed=self.armed() and not result["disarm_confirmed"], **result)
            self.emit("state", **self.state())

    async def _stop_on_sticks(self, link, before, result):
        """Any stick or switch ends the armed test. The usual stick takeover only works in the air."""
        while True:
            if any(a and b and abs(a - b) > 100 for a, b in zip(before, channels(link))):
                result["moved"] = True
                return await self.do_motor_stop()
            await asyncio.sleep(.05)

    async def _confirm_motor(self):
        self.motor_token, self.motor_answer = secrets.token_hex(8), asyncio.get_running_loop().create_future()
        self.emit("motor", stage="ready", token=self.motor_token, seconds=CONFIRM_S)
        try:
            await asyncio.wait_for(self.motor_answer, CONFIRM_S)
        except asyncio.TimeoutError as error:
            raise MissionStopped("Nobody confirmed, so nothing was armed.") from error
        finally:
            self.motor_token = self.motor_answer = None

    async def do_motor_go(self, token):
        if not self.motor_answer or self.motor_answer.done() or not secrets.compare_digest(str(token), self.motor_token or ""):
            raise RuntimeError("This confirmation has expired. Start the motor test again.")
        self.motor_answer.set_result(True)

    async def do_motor_stop(self):
        """Ends the test. The test itself then disarms the Pixhawk."""
        if self.motor_task and not self.motor_stopping:      # A second stop must not interrupt the disarming.
            self.motor_stopping = True
            self.motor_task.cancel()

    async def do_mode_settings(self):
        """Read everything the Modes page shows. This changes nothing."""
        self.idle()
        if not self.link:
            raise RuntimeError("Connect the Pixhawk first.")
        values = await self.parameters.read(flight_modes.READ)
        if not any(v is not None for v in values.values()):
            raise RuntimeError("The Pixhawk didn't send its settings. Try again.")
        self.mode_values = values
        self.emit("mode_settings", values=values)

    def keep_before(self, now, changes):
        """Keep the values that are about to change. Returns the file's name."""
        folder = self.output / "pixhawk_settings"
        folder.mkdir(parents=True, exist_ok=True)
        backup = folder / f"{datetime.now():%Y%m%d_%H%M%S_%f}.json"
        backup.write_text(json.dumps(dict(before={n: now[n] for n in changes}, wanted=changes), indent=2), encoding="utf-8")
        return backup.name

    async def do_save_mode_settings(self, changes, expected):
        """Write listed settings. `expected` is what the pilot saw, so nothing is overwritten unseen."""
        self.require_disarmed()
        if not isinstance(changes, dict) or not changes or not isinstance(expected, dict):
            raise ValueError("There is nothing to save.")
        for name, value in changes.items():
            wrong = flight_modes.problem(name, value)
            if wrong and value != expected.get(name):
                raise ValueError(wrong)
        now = await self.parameters.read({*changes, *flight_modes.SWITCH})
        for name in changes:
            if now[name] is None:
                raise RuntimeError(f"The Pixhawk doesn't have the setting {name}.")
            if expected.get(name) is None or not flight_modes.same(now[name], expected[name]):
                raise RuntimeError(f"{name} changed on the Pixhawk in the meantime. Read the settings again.")
        if any(name in flight_modes.SWITCH for name in changes):
            wrong = flight_modes.switch_problem(now | changes)
            if wrong:
                raise ValueError(wrong)
        changes = {n: v for n, v in changes.items() if not flight_modes.same(v, now[n])}
        backup = self.keep_before(now, changes)
        saved, failure = {}, None
        for name, value in changes.items():
            try:
                self.require_disarmed()
                saved[name] = await self.parameters.write(name, value)
            except RuntimeError as error:
                failure = str(error)
                break
        try:
            self.mode_values = await self.parameters.read(flight_modes.READ)
            self.emit("mode_settings", values=self.mode_values)
        finally:
            self.emit("mode_saved", saved=saved, before={n: now[n] for n in saved}, failure=failure, backup=backup)
        if failure:
            raise RuntimeError(f"{len(saved)} of {len(changes)} settings were saved, then it stopped: {failure}")

    # Gimbal ------------------------------------------------------------------------------

    async def do_gimbal(self):
        """Read how the gimbal's two servos are set. This changes nothing."""
        self.idle()
        if not self.link:
            raise RuntimeError("Connect the Pixhawk first.")
        self.gimbal_values = values = await self.parameters.read(gimbal.READ)
        found = gimbal.look(values)
        if not found["supported"]:
            raise RuntimeError("The Pixhawk didn't send its gimbal settings. Try again.")
        self.emit("gimbal", **found)

    async def do_gimbal_setup(self, roll, pitch):
        """Give two outputs to the gimbal and restart the Pixhawk, which it needs for this."""
        self.require_disarmed()
        now = await self.parameters.read(gimbal.READ)
        wanted = {n: v for n, v in gimbal.first_settings(now, roll, pitch).items() if now[n] is None or not flight_modes.same(now[n], v)}
        if wanted:
            self.emit("log", text=f"The old gimbal settings are on the Pi in output/pixhawk_settings/{self.keep_before(now, wanted)}")
            for name, value in wanted.items():
                self.require_disarmed()
                await self.parameters.write(name, value)
            self.emit("log", text="Gimbal settings saved. Restarting the Pixhawk…")
            await self.restart_pixhawk()
        await self.do_gimbal()

    async def do_gimbal_turn(self, axis, middle, per_degree, reverse):
        """Move one servo's middle. The Pixhawk follows at once and remembers it."""
        self.require_disarmed()
        if not self.gimbal_values or not gimbal.look(self.gimbal_values)["ready"]:
            raise RuntimeError("Set up the gimbal first.")
        for name, value in gimbal.turn(self.gimbal_values, axis, middle, per_degree, reverse).items():
            if not flight_modes.same(self.gimbal_values[name], value):
                self.require_disarmed()
                self.gimbal_values[name] = await self.parameters.write(name, value)
        self.emit("gimbal", **gimbal.look(self.gimbal_values))

    async def do_vision(self, on, config=None, record=False, assume_level_height_m=None):
        self.idle()
        await self.stop_vision()
        if on:
            folder = self.new_folder() if record else None
            await self.start_vision(config, folder, assume_level_height_m)

    async def do_prepare(self, plan, config=None):
        self.idle()
        if not self.link:
            raise RuntimeError("Connect the Pixhawk first.")
        plan = Plan(**plan).check(self.pipeline_config(config).reach_m)
        if plan.pattern in ON_VISION and not self.camera:
            raise RuntimeError("Start the camera first. Flying on vision needs it.")
        if self.camera and self.camera.error:
            raise RuntimeError(f"The camera stopped: {self.camera.error}")
        if self.camera and plan.pattern in ON_VISION and (self.camera.settings.get("lens_position") is None):
            raise RuntimeError("Set a fixed focus on the Camera page first.")
        await self.stop_vision()
        await self.stop_map()       # In a mission, all of the Pi's time belongs to the vision that holds the drone.
        await self.stop_hands_on()
        await self.stop_debug()
        self.collector = None
        folder = self.new_folder()
        if self.camera:
            await self.start_vision(config, folder, search=plan.pattern == "search")
        self.folder = folder
        self.mission = FlowMission(self.link, plan, folder, confirm=self.confirm, runtime=self.runtime,
            flow_task=self.flow_task, camera_frd=self.vision_config.camera_frd, max_range_m=self.vision_config.reach_m,
            phase=self.set_phase, need_pilot=self.need_pilot, on_search=partial(self.emit, "search"))
        self.mission_task = asyncio.create_task(self.run_mission())

    async def do_go(self, token):
        if not self.answer or self.answer.done() or not secrets.compare_digest(str(token), self.token or ""):
            raise RuntimeError("This confirmation has expired. Prepare the flight again.")
        self.answer.set_result(True)

    async def do_cancel(self):
        """Stop a flight that hasn't armed. In the air, use Land."""
        if self.mission and self.mission.airborne:
            raise RuntimeError("The drone is flying. Use Land.")
        if self.answer and not self.answer.done():
            self.answer.set_result(False)
        elif self.mission_task:
            self.mission_task.cancel()

    async def do_land(self):
        if self.mission:
            if not self.mission.airborne:
                return await self.do_cancel()
            return self.mission.land_now()
        if self.motor_task:
            return await self.do_motor_stop()
        await self.do_mode("LAND")

    # Map, lens and report --------------------------------------------------------------

    async def do_map(self, on, config=None, height_m=1.2):
        """Draw a map from the camera. With a Pixhawk it uses tilt, heading and height. Nothing is sent to it."""
        self.idle()
        await self.stop_map()
        if on:
            if not self.camera:
                raise RuntimeError("Start the camera first.")
            if not isinstance(height_m, (int, float)) or not .1 <= height_m <= 20:
                raise ValueError("Use a camera height of 0.1–20 m.")
            self.map = StationMap(self.emit, self.pipeline_config(config), metric=self.link is not None, height_m=float(height_m), clock=self.clock)

    async def stop_map(self):
        drawing, self.map = self.map, None
        if drawing:
            await asyncio.to_thread(drawing.close)

    async def do_save_map(self):
        if not self.map:
            raise RuntimeError("Start the map first.")
        name, picture = await asyncio.to_thread(self.map.save, self.output / "maps")
        self.emit("map_saved", folder=name, jpeg=base64.b64encode(picture).decode("ascii"))

    async def do_calibrate(self, on, hfov_deg=66., fresh=False):
        """Collect pictures of the chessboard. The focus must stay as it is, because it changes the lens.

        Unless `fresh`, it carries on with the photos of a calibration that was cut off."""
        self.idle()
        self.collector = self.lens_result = None
        cv2.setNumThreads(self.cv_threads)
        if on:
            if not self.camera:
                raise RuntimeError("Start the camera first.")
            if self.camera.settings.get("lens_position") is None:
                raise RuntimeError("Lock the focus on the Camera page first. Calibration is only right for one focus.")
            await self.stop_vision()
            await self.stop_map()
            collector = Collector(float(hfov_deg))
            if fresh:
                self.unfinished.unlink(missing_ok=True)
            kept = collector.carry_on(self.unfinished, self.camera.settings["lens_position"])
            cv2.setNumThreads(BOARD_THREADS)
            self.collector = collector
            if kept:
                self.emit("calibration", **collector.report(f"Carrying on with {kept} photos from before. {collector.advice()}", True))

    async def do_finish_calibration(self):
        collector = self.collector
        if not collector:
            raise RuntimeError("Start the calibration first.")
        self.collector = None
        cv2.setNumThreads(self.cv_threads)
        self.lens_result = await asyncio.to_thread(finish, collector.views, collector.size, collector.hfov_deg, self.camera.settings.get("lens_position"))
        self.emit("calibrated", **{k: self.lens_result[k] for k in ("checks", "passed", "pictures")})

    async def do_save_calibration(self):
        if not self.lens_result:
            raise RuntimeError("Finish a calibration first.")
        kept = await asyncio.to_thread(save, self.lens_result, self.calibration_file)
        self.unfinished.unlink(missing_ok=True)
        self.emit("calibration_saved", kept=kept)

    def _look_for_board(self, item, collector):
        try:
            gray = cv2.imdecode(np.frombuffer(item["jpeg"], np.uint8), cv2.IMREAD_GRAYSCALE)
            before = len(collector.views)
            report = collector.add(gray)
            if len(collector.views) > before and self.collector is collector:
                collector.keep(self.unfinished, self.camera.settings.get("lens_position"))
            if self.collector is collector:
                self.emit("calibration", **report)
        except Exception as error:
            self.emit("error", action="calibrate", text=str(error) or repr(error))
        finally:
            self.board_busy = False

    async def do_report(self, name):
        """Sum up a recording by its folder name."""
        self.idle()
        folder = self.output / "datasets" / Path(str(name)).name
        if not folder.is_dir():
            raise RuntimeError("That recording has no flight data.")
        self.emit("report", **await asyncio.to_thread(make_report, folder))

    # Vision ----------------------------------------------------------------------------

    def new_folder(self):
        folder = self.output / "datasets" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True)
        return folder

    def pipeline_config(self, config, constant_height=None):
        config = config or {}
        values = {k: tuple(v) if isinstance(v, list) else v for k, v in config.items() if k in CONFIG_KEYS and v is not None}
        calibration = config.get("calibration")
        if calibration:
            path = Path(calibration)
            if not path.is_file():
                raise ValueError(f"The Pi has no calibration file at {calibration}.")
            values["calibration"] = path
            if self.camera:
                values["lens_position"] = self.camera.settings.get("lens_position")
        return PipelineConfig(**values, constant_height_m=constant_height)

    async def start_vision(self, config, folder=None, assume_level_height_m=None, search=False):
        if not self.camera:
            raise RuntimeError("Start the camera first.")
        if assume_level_height_m is not None and self.link:
            raise ValueError("The level test is only for a Pi without a Pixhawk.")
        if assume_level_height_m is None and not self.link:
            raise RuntimeError("Vision needs the Pixhawk's yaw and height. Connect it, or use the desk test.")
        self.vision_config = self.pipeline_config(config, assume_level_height_m)
        try:
            self.slam = await self.start_slam() if search or (config or {}).get("slam") else None
        except BaseException:
            if folder:
                folder.rmdir()      # Still empty.
            raise
        if folder:
            if shutil.disk_usage(folder).free < 3e9:
                raise RuntimeError("Free at least 3 GB on the Pi before recording.")
            details = dict(settings=dict(camera=self.camera.settings, vision={**(config or {})},
                                         assumed_level_height_m=assume_level_height_m))
            self.recorder, self.recording_since = Recorder(folder, self.clock(), details), self.clock()
            self.folder = folder
        if self.slam:
            self.slam_state = None
            self.runtime = (SearchRuntime if search else SlamRuntime)(SlamPipeline(self.vision_config), partial(self.slam.submit, map_photo), every_s=SLAM_EVERY_S,
                                       recorder=self.recorder, clock=self.clock)
        else:
            self.runtime = FlowRuntime(FlowPipeline(self.vision_config), recorder=self.recorder, clock=self.clock)
        self.flow_task = asyncio.create_task(self.runtime.run())
        self.flow_task.add_done_callback(self._vision_ended)
        if assume_level_height_m is not None:
            self.level_task = asyncio.create_task(self._assume_level())

    async def start_slam(self):
        """Load SLAM in its own process. This happens before the pilot is asked to launch, so a failure never meets a flight."""
        self.emit("log", text="Loading SLAM…")
        starting = asyncio.ensure_future(asyncio.to_thread(self.make_slam, config=self.vision_config))
        try:
            pool = await asyncio.shield(starting)
        except asyncio.CancelledError:
            starting.add_done_callback(lambda job: None if job.cancelled() or job.exception() else stop_process(job.result()))
            raise
        except Exception as error:
            raise RuntimeError(f"SLAM didn't start ({error!r}). Nothing was launched. Switch SLAM off to use optical flow alone.") from error
        if self.closing:
            stop_process(pool)
            raise RuntimeError("The laptop left while SLAM was loading.")
        return pool

    async def stop_slam(self, folder):
        """Save the map the drone drew, then end the process. A broken or slow one is simply ended."""
        slam, self.slam, self.slam_state = self.slam, None, None
        if not slam:
            return None
        try:
            return await asyncio.wait_for(asyncio.wrap_future(slam.submit(save_map, folder)), SAVE_MAP_S) if folder else None
        except Exception as error:
            self.emit("log", text=f"The SLAM map wasn't saved: {error!r}")
        finally:
            stop_process(slam)

    def watch_slam(self):
        """Tell the pilot once when SLAM stops helping. The drone continues on optical flow by itself."""
        status = self.runtime.status()
        if status["state"] != self.slam_state:
            if status["state"] in ("stopped", "silent"):
                self.emit("log", text="SLAM stopped answering. Continuing on optical flow alone.")
            elif self.slam_state == "silent":
                self.emit("log", text="SLAM answers again.")
            self.slam_state = status["state"]
        return status | dict(correction_m=number(status["correction_m"], 3))

    def _vision_ended(self, task):
        if not task.cancelled() and task.exception():
            self.emit("error", text=f"Vision stopped: {task.exception()!r}")

    async def _assume_level(self):
        """Desk test without a Pixhawk: level, facing north, at a typed-in height."""
        while True:
            now = self.clock()
            self.runtime.receive("ATTITUDE", dict(roll=0., pitch=0., yaw=0., time_boot_ms=round(now * 1000)), now)
            await asyncio.sleep(.02)

    async def stop_vision(self):
        jobs = [job for job in (self.level_task, self.flow_task) if job]
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        self.level_task = self.flow_task = None
        runtime, self.runtime = self.runtime, None
        recorder, self.recorder = self.recorder, None
        self.recording_since = None
        drawn = await self.stop_slam(recorder.folder if recorder else None)
        if recorder:
            await asyncio.to_thread(recorder.close)
            summary = runtime.summary() | (dict(slam_map=drawn) if isinstance(runtime, SlamRuntime) else {})
            (recorder.folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            self.emit("recorded", folder=recorder.folder.name, summary=summary)

    def _message(self, name, fields, received_ns):
        # On the Pi this is the receive time. The simulation passes its own clock.
        now = received_ns / 1e9 if self.clock is time.monotonic else self.clock()
        if self.parameters:
            self.parameters.receive(name, fields)
        if self.runtime:
            self.runtime.receive(name, fields, now)
        if self.map:
            self.map.receive(name, fields, now)
        if self.mission:
            self.mission.receive(name, fields, now)

    def _image(self, item):
        self.picture_at.append(time.monotonic())
        if self.runtime:
            self.runtime.add_frame(item)
        if self.map:
            job = self.loop.create_task(self.map.add(item))
            self.jobs.add(job)
            job.add_done_callback(self.jobs.discard)
        if self.collector and not self.board_busy and time.monotonic() - self.board_at >= BOARD_EVERY_S:
            self.board_busy, self.board_at = True, time.monotonic()
            self.loop.run_in_executor(None, self._look_for_board, item, self.collector)
        now = time.monotonic()
        # Fewer previews in flight, so the Pi's time goes to vision.
        interval = .5 if self.mission and self.mission.airborne else .25 if self.runtime or self.map else .12
        if not self.preview_busy and now - self.preview_at >= interval:
            self.preview_busy, self.preview_at = True, now
            self.loop.run_in_executor(None, self._preview, item)

    def _preview(self, item):
        try:
            color = cv2.imdecode(np.frombuffer(item["jpeg"], np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
            gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
            quality = self.quality = picture_quality(gray)
            small = cv2.resize(color, (640, round(640 * color.shape[0] / color.shape[1])), interpolation=cv2.INTER_AREA)
            jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 65])[1]
            metadata = item.get("metadata") or {}
            self.emit("frame", jpeg=base64.b64encode(jpeg).decode("ascii"), sequence=item["sequence"], **quality,
                      exposure_us=metadata.get("ExposureTime"), gain=number(metadata.get("AnalogueGain")),
                      lens_position=number(metadata.get("LensPosition"), 3))
        except Exception as error:
            self.emit("log", text=f"Preview: {error!r}")
        finally:
            self.preview_busy = False

    # Missions --------------------------------------------------------------------------

    def set_phase(self, name):
        self.phase = name
        self.emit("phase", name=name)
        if self.recorder:
            self.recorder.add("events", dict(t=self.clock(), event=name))

    async def confirm(self):
        self.token, self.answer = secrets.token_hex(8), asyncio.get_running_loop().create_future()
        self.emit("confirm", token=self.token, plan=self.mission.result["plan"] | dict(slam=self.slam is not None), seconds=CONFIRM_S)
        try:
            return await asyncio.wait_for(self.answer, CONFIRM_S)
        except asyncio.TimeoutError:
            return False
        finally:
            self.token = self.answer = None

    async def run_mission(self):
        mission, landed = self.mission, False
        try:
            landed = await mission.run()
            while mission.hand and mission.hand.on_vision and self.armed():
                await asyncio.sleep(.2)   # The FC still needs vision, so keep it coming.
        except asyncio.CancelledError:
            pass
        except Exception as error:
            self.emit("error", text=f"Mission error: {error!r}")
        finally:
            runtime = self.runtime
            await self.stop_vision()
            self.mission = self.mission_task = self.phase = None
            self.emit("finished", landed=landed, error=mission.result.get("error"), problem=mission.result.get("hold_problem"),
                      held_s=number(mission.result.get("held_s")), folder=mission.folder.name,
                      search=(mission.result.get("search") or {}).get("state"))
            if mission.result.get("search"):
                try:
                    await asyncio.to_thread(self.show_search, mission, runtime)
                except Exception as error:
                    self.emit("log", text=f"No picture of the search: {error!r}")
            if mission.flight:       # It got as far as arming.
                try:
                    self.emit("report", **await asyncio.to_thread(make_report, mission.folder))
                except Exception as error:
                    self.emit("log", text=f"No flight report: {error}")
            self.emit("state", **self.state())

    def show_search(self, mission, runtime):
        """Put the map of the search on the app's Map page, with the path and the crosshair."""
        drawn = json.loads((mission.folder / "summary.json").read_text(encoding="utf-8")).get("slam_map")
        start, place = runtime.pipeline.corrector.start, mission.result["search"]["place_ne_m"]
        if not drawn or start is None or runtime.origin is None:
            return
        picture = draw_result(mission.folder, drawn, start, None if place is None else np.asarray(place) + runtime.origin)
        if picture:
            jpeg = cv2.imencode(".jpg", picture[0], [cv2.IMWRITE_JPEG_QUALITY, 80])[1]
            self.emit("search_map", jpeg=base64.b64encode(jpeg).decode("ascii"), metres_per_pixel=drawn["metres_per_pixel"] / picture[1],
                      north=drawn["north"], west=drawn["west"], piece=0, found=place is not None)

    # Telemetry -------------------------------------------------------------------------

    def armed(self):
        beat = self.link.fresh("HEARTBEAT", 3) if self.link else None
        return bool(beat and beat["base_mode"] & 128)

    def telemetry(self):
        values = dict(phase=self.phase, temp_c=pi_temperature(), free_mb=round(shutil.disk_usage(".").free / 1e6),
                      camera_error=self.camera.error if self.camera else None,
                      recording_s=number(self.clock() - self.recording_since, 0) if self.recording_since else None)
        if self.link:
            values.update(fc_values(self.link))
            channel, radio = (self.mode_values or {}).get("FLTMODE_CH"), self.link.fresh("RC_CHANNELS", 1.5) or {}
            values["switch"] = flight_modes.switch_position(radio.get(f"chan{int(channel)}_raw")) if channel else None
        if self.runtime:
            e, recent = self.runtime.estimate, [t for t in self.runtime.done_at[-40:] if self.clock() - t < 1.]
            values["vision"] = dict(state=self.runtime.state, rate_hz=len(recent), sending=self.runtime.send is not None,
                delay_ms=number(1000 * self.runtime.latency[-1], 0) if self.runtime.latency else None,
                skipped=self.runtime.counts["frames_skipped"])
            pipeline = self.runtime.pipeline
            if self.vision_config.use_pressure and pipeline.attitude.times:
                known = pipeline.heights.look(self.clock() - .05, body_to_ned(*pipeline.attitude.values[-1]))
                values["vision"]["height"] = number(known[0]) if known else None
            if isinstance(self.runtime, SlamRuntime):
                values["vision"]["slam"] = self.watch_slam()
            if e:
                values["vision"].update(reason=e.reason, north=number(e.position[0], 3), east=number(e.position[1], 3),
                    speed=number(float(np.linalg.norm(e.velocity))), sigma=number(e.sigma_m, 3), quality=int(e.quality),
                    resets=int(e.reset_count))
        return values

    async def report(self, interval=.2):
        while True:
            try:
                self.emit("telemetry", **self.telemetry())
            except Exception as error:
                self.emit("log", text=f"Telemetry: {error!r}")
            if self.recorder and not self.mission and shutil.disk_usage(self.output).free < LEAST_FREE:
                await self.stop_vision()
                self.emit("error", text="The Pi's card is almost full, so the recording was stopped and saved.")
                self.emit("state", **self.state())
            await asyncio.sleep(interval)

    async def close(self):
        """The laptop left. Finish a flight that is in the air, and cancel anything else."""
        self.closing = True
        if self.setup_task:                      # Never leave a half written Pixhawk behind.
            await asyncio.gather(self.setup_task, return_exceptions=True)
        await self.stop_hands_on()
        await self.stop_debug()
        if self.motor_task:                      # It disarms before it ends.
            job = self.motor_task
            await self.do_motor_stop()
            await asyncio.gather(job, return_exceptions=True)
        if self.mission_task:
            if not self.mission.airborne:
                self.mission_task.cancel()
            await asyncio.gather(self.mission_task, return_exceptions=True)
        await self.stop_vision()
        await self.stop_map()
        if self.camera:
            await asyncio.to_thread(self.camera.close)
        for job in (self.quiet_task, self.guard_task):
            if job:
                job.cancel()
        if self.link:
            self.link.close()


def pi_temperature():
    try:
        return round(float(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000, 1)
    except (OSError, ValueError):
        return None


def fc_values(link):
    state = snapshot(link, {})
    beat = link.latest.get("HEARTBEAT")
    attitude, local = link.fresh("ATTITUDE", 1.5) or {}, link.fresh("LOCAL_POSITION_NED", 1.5) or {}
    status, mode = link.fresh("SYS_STATUS", 3) or {}, state["mode"]
    volts, percent = status.get("voltage_battery", 65535), status.get("battery_remaining", -1)
    speed = math.hypot(local["vx"], local["vy"]) if all(finite_field(local, k) for k in ("vx", "vy")) else None
    yaw = attitude.get("yaw")
    return dict(heartbeat_age_s=round(time.monotonic() - beat[0], 1) if beat else None,
        mode=str(mode) if mode is not None else None, armed=state["armed"], gps_fix=state["gps_fix_type"],
        sats=state["satellites"], hdop=number(state["gps_hdop"]), ekf_ok=state["checks"]["ekf_position_healthy"],
        prearm=state["checks"]["normal_prearm_health_bit"], home=state["fresh_home_message"],
        rc_ok=sensor_health(status, RC_RECEIVER_BIT), altitude=number(state["relative_altitude_m"]),
        range=number(state["downward_slant_range_m"]), speed=number(speed),
        climb=number(-local["vz"]) if finite_field(local, "vz") else None,
        north=number(local.get("x"), 3), east=number(local.get("y"), 3),
        roll=degrees(attitude.get("roll")), pitch=degrees(attitude.get("pitch")),
        yaw=round(math.degrees(yaw) % 360, 1) if isinstance(yaw, (int, float)) and math.isfinite(yaw) else None,
        battery_v=volts / 1000 if 0 < volts < 65535 else None, battery_pct=percent if 0 <= percent <= 100 else None)


def finite_field(fields, key):
    return isinstance(fields.get(key), (int, float)) and math.isfinite(fields[key])


def degrees(angle):
    return round(math.degrees(angle), 1) if isinstance(angle, (int, float)) and math.isfinite(angle) else None
