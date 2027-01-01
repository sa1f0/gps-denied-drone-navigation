"""Fly one autonomous mission: take off on GPS, fly out, optionally hold on vision, land.

The live Pi program and the Gazebo test both run this file. The pilot can always take
over with the sticks or the mode switch, and that ends every movement command.
"""
import asyncio
import csv
from dataclasses import asdict, dataclass
import json
import math
import time

import numpy as np

from .crosshair_search import CrosshairSearch, lanes, longest_s, view_angles
from .flow_hold import HandOver, HoldSettings, route_path
from .flow_runtime import check_vision_parameters
from .x500_guided import (FIELDS, MAX_DISTANCE, MAX_HEIGHT, MIN_HEIGHT, Flight, MissionStopped, PilotTakeover,
                          preflight, require_guided, route_offsets, stable_preflight, ARMED)
from .x500_preflight import FIRMWARE, firmware_version, read_parameters

PATTERNS = ("hover", "line", "square", "flow_hold", "flow_line", "flow_square", "search")
ON_VISION = ("flow_hold", "flow_line", "flow_square", "search")      # These fly on the camera, so they need it and the height sensor.
SAFETY = ("AHRS_EKF_TYPE", "EK3_ENABLE", "EK3_SRC1_POSXY", "GPS_HDOP_GOOD", "ARMING_SKIPCHK", "FS_THR_ENABLE",
          "GUID_OPTIONS", "FS_EKF_ACTION")
MIN_IMAGE_HZ = 10.
SPEED_M_S, PAUSE_S = .5, 3.               # Of a route on vision.
THROTTLE_WAIT_S = 15.


@dataclass(frozen=True)
class Plan:
    pattern: str = "hover"
    height_m: float = 1.5
    distance_m: float = 2.
    hold_s: float = 10.          # For a search: how long to hover over the crosshair. For a route on vision: at its end.
    side_m: float = 4.           # Search: the area is this wide and long, with the drone in its middle.
    map_all: bool = False        # Search: finish the whole area before flying to the crosshair.

    def check(self, max_range_m=2.):
        numbers = (self.height_m, self.distance_m, self.hold_s, self.side_m)
        if self.pattern not in PATTERNS or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in numbers):
            raise ValueError("Unknown mission or invalid number.")
        if not MIN_HEIGHT <= self.height_m <= MAX_HEIGHT or not 1 <= self.distance_m <= MAX_DISTANCE:
            raise ValueError(f"Use a height of {MIN_HEIGHT}–{MAX_HEIGHT:g} m and a distance of 1–{MAX_DISTANCE:g} m.")
        if not 3 <= self.hold_s <= 120:
            raise ValueError("Use a hold time of 3–120 s.")
        if self.pattern == "search" and not 3 <= self.side_m <= MAX_DISTANCE:
            raise ValueError(f"Search an area of 3–{MAX_DISTANCE:g} m.")
        if self.pattern in ON_VISION and self.height_m > .9 * max_range_m:
            raise ValueError(f"The rangefinder reads to {max_range_m:g} m, so a flight on vision must be at or below "
                             f"{.9 * max_range_m:.1f} m.")
        return self


class FlowMission:
    """`confirm` is awaited just before arming. `phase` is called whenever the stage changes."""

    def __init__(self, link, plan, folder, *, confirm, runtime=None, flow_task=None, camera_frd=(0., 0., 0.),
                 max_range_m=2., phase=None, lost_grace_s=0., need_pilot=True, on_search=None):
        self.link, self.plan, self.folder = link, plan.check(max_range_m), folder
        self.confirm, self.runtime, self.flow_task = confirm, runtime, flow_task
        self.camera_frd, self.on_phase = camera_frd, phase or (lambda name: None)
        self.lost_grace_s, self.need_pilot = lost_grace_s, need_pilot
        self.on_search = on_search or (lambda **news: None)
        self.hand = self.flight = self.pilot = None
        # `airborne` is set just before arming, so from then on a stop always means land.
        self.land_request, self.airborne = asyncio.Event(), False
        self.result = dict(plan=asdict(plan), phase="preflight", legs=[], landed_and_disarmed=False)

    def phase(self, name):
        self.result["phase"] = name
        self.on_phase(name)

    def receive(self, name, fields, received_s):
        if self.hand:
            self.hand.receive(name, fields, received_s)

    def land_now(self):
        """Land from wherever the mission is. A vision hold returns to GPS first."""
        self.land_request.set()

    def camera_ready(self):
        runtime = self.runtime
        if runtime is None or self.flow_task is None or self.flow_task.done():
            raise MissionStopped("Start the camera and vision before a flight on vision.")
        recent = [t for t in runtime.done_at[-60:] if runtime.clock() - t < 2.]
        if len(recent) / 2. < MIN_IMAGE_HZ * .9:
            raise MissionStopped(f"Vision is processing {len(recent) / 2:.0f} images/s. It needs at least {MIN_IMAGE_HZ:.0f}.")

    async def prepare(self):
        self.phase("preflight")
        parameters = await read_parameters(self.link, SAFETY)
        self.result["parameters"] = parameters
        if parameters["ARMING_SKIPCHK"] != 0 or not (parameters["FS_THR_ENABLE"] or 0) > 0:
            raise MissionStopped("Normal arming checks and an enabled RC failsafe are required.")
        if parameters["GUID_OPTIONS"] is None or parameters["GUID_OPTIONS"] & (16 | 32 | 64):
            raise MissionStopped("GUID_OPTIONS is unavailable or doesn't allow position targets.")
        self.result["firmware"] = firmware_version(self.link.latest.get("AUTOPILOT_VERSION", (0, {}))[1])
        if self.plan.pattern in ON_VISION:
            if self.result["firmware"] != FIRMWARE:
                raise MissionStopped(f"Flying on vision was tested on ArduCopter {FIRMWARE}, not {self.result['firmware']}. Press Check everything for what to do.")
            if not (parameters["FS_EKF_ACTION"] or 0) > 0:
                raise MissionStopped("FS_EKF_ACTION must be on, so the drone lands if vision and the Pi both fail.")
            try:
                self.result["vision_parameters"] = await check_vision_parameters(self.link, self.camera_frd)
            except RuntimeError as error:
                raise MissionStopped(str(error)) from error
            self.camera_ready()
            self.runtime.send = self.link.send
        self.pilot = await PilotTakeover.configured(self.link, self.result, lambda *a, **k: None) if self.need_pilot else None
        self.baseline = await stable_preflight(self.link, parameters, pilot=self.pilot)
        await self.link.command(401, timeout=3)
        self.phase("confirm")
        if not await self.confirm():
            raise MissionStopped("Launch cancelled.")
        if self.plan.pattern in ON_VISION:
            self.camera_ready()
        preflight(self.link, parameters, self.pilot)
        return parameters

    async def wait_for_throttle(self):
        """Hover until the throttle stick is in the middle, so a takeover can't drop the drone. Otherwise land."""
        if not self.pilot or self.pilot.throttle_rest is not None:
            return
        self.phase("waiting for the throttle stick")
        end = time.monotonic() + THROTTLE_WAIT_S
        while self.pilot.throttle_rest is None:
            if time.monotonic() > end:
                self.result["hold_problem"] = "The throttle stick was not in the middle, so the drone landed."
                print(self.result["hold_problem"], flush=True)
                self.land_now()
                await asyncio.Event().wait()     # The landing cancels this.
            self.flight.sample("hover")
            await asyncio.sleep(.2)

    async def outbound(self, writer, parameters):
        plan = self.plan
        self.flight = Flight(self.link, parameters, writer, self.result, pilot=self.pilot)
        self.phase("takeoff")
        yaw, down = await self.flight.arm_and_takeoff(plan.height_m, self.baseline)
        await self.wait_for_throttle()
        if plan.pattern == "hover":
            self.phase("hover on GPS")
            end = time.monotonic() + plan.hold_s
            while time.monotonic() < end:
                self.flight.sample("hover")
                await asyncio.sleep(.2)
            return
        if plan.pattern == "search":
            return await self.search(yaw, down)
        if plan.pattern in ("flow_line", "flow_square"):
            return await self.vision_route(yaw, down)
        route = route_offsets("square" if plan.pattern == "square" else "line", plan.distance_m, yaw)
        start = (0., 0.)
        for number, end in enumerate(route[:1] if plan.pattern == "flow_hold" else route, 1):
            self.phase(f"leg {number}")
            await self.flight.fly_leg(number, start, end, yaw, down, plan.height_m)
            start = end
        if plan.pattern == "flow_hold":
            self.phase("comparing vision with GPS")
            self.hand = HandOver(self.link, self.runtime, down, HoldSettings(hold_s=plan.hold_s, lost_grace_s=self.lost_grace_s),
                                 self.result, self.camera_frd)
            await self.hand.hold(lambda: self.phase("holding on vision"))

    async def vision_route(self, yaw, down):
        """A straight line, or a square that ends where it began, flown on vision. The landing follows there."""
        plan, runtime, d = self.plan, self.runtime, self.plan.distance_m
        ahead = [(d, 0.)] if plan.pattern == "flow_line" else [(d, 0.), (d, d), (0., d), (0., 0.)]
        c, s = math.cos(yaw), math.sin(yaw)
        corners = [(0., 0.)] + [(f * c - r * s, f * s + r * c) for f, r in ahead]
        path, seconds, stops = route_path(corners, SPEED_M_S, PAUSE_S)
        self.result["vision_route"] = dict(corners_ne_m=corners, reached_s=stops)
        self.phase("comparing vision with GPS")
        self.hand = HandOver(self.link, runtime, down, HoldSettings(hold_s=seconds + plan.hold_s, lost_grace_s=self.lost_grace_s),
                             self.result, self.camera_frd)
        # The nose stays where it points. Turning at the corners once made the simulated Pixhawk's heading 12 degrees wrong.
        self.hand.path, self.hand.yaw = path, yaw

        def begin():
            if runtime.recorder:
                runtime.recorder.add("events", dict(t=runtime.clock(), event="vision_hold"))
            self.phase("flying on vision")
        await self.hand.hold(begin)

    async def search(self, yaw, down):
        """Search the area on vision, fly to the crosshair and hover. The landing follows there."""
        plan, runtime = self.plan, self.runtime
        if runtime.pipeline.lens is None:
            raise MissionStopped("The camera gave no picture.")
        c, s = math.cos(yaw), math.sin(yaw)
        hfov, aspect = view_angles(runtime.pipeline.lens, runtime.pipeline.config.camera_yaw_deg)
        try:
            corners = [(f * c - r * s, f * s + r * c) for f, r in lanes(plan.side_m, plan.height_m, hfov, aspect)]
        except ValueError as error:
            raise MissionStopped(str(error)) from error
        found = self.result["search"] = dict(state="SEARCHING", place_ne_m=None, corners_ne_m=corners, states=[])
        words = dict(SEARCHING="searching on vision", GOING="flying to the crosshair", OVER="hovering over the crosshair",
                     MISSING="nothing found", DONE="search finished")

        def tell():
            target = self.result.get("hold_target_ne_m", (0., 0.))      # The app draws in the Pixhawk's coordinates.
            shift = lambda spot: None if spot is None else [round(float(a + b), 3) for a, b in zip(spot, target)]
            self.on_search(state=found["state"], place=shift(found["place_ne_m"]), route=[shift(spot) for spot in corners])

        def news(state, place):
            found["place_ne_m"] = None if place is None else [float(v) for v in place]
            found["states"].append(dict(t=runtime.clock(), state=state, place=found["place_ne_m"]))
            if runtime.recorder:
                runtime.recorder.add("events", dict(found["states"][-1], event="search"))
            if state != "FOUND":
                found["state"] = state
                self.phase(words[state])
            tell()
            self.hand.finish = self.hand.finish or state in ("DONE", "MISSING")

        search = CrosshairSearch(corners, over_s=plan.hold_s, map_all=plan.map_all, on_state=news)
        limit = longest_s(corners, plan.side_m, over_s=plan.hold_s)
        self.phase("comparing vision with GPS")
        self.hand = HandOver(self.link, runtime, down, HoldSettings(hold_s=limit, lost_grace_s=self.lost_grace_s), self.result, self.camera_frd)

        def path(seconds):
            aim = search.path(seconds)
            if runtime.recorder:
                runtime.recorder.add("events", dict(t=runtime.clock(), event="aim", north_m=float(aim[0]), east_m=float(aim[1])))
            return aim

        def begin():
            runtime.origin = np.array(self.result["hold_target_ne_m"]) - runtime.output.offset
            if runtime.recorder:
                runtime.recorder.add("events", dict(t=runtime.clock(), event="vision_hold"))
            self.phase(words["SEARCHING"])
            tell()

        runtime.on_place, self.hand.path, self.hand.yaw = search.seen, path, yaw      # The lanes count on a nose that doesn't turn.
        await self.hand.hold(begin)
        # Newer looks at the crosshair may have moved it a little.
        found["place_ne_m"] = None if search.place is None else [float(v) for v in search.place]
        if not search.finished and not self.land_request.is_set():
            self.result["hold_problem"] = "The search took longer than planned, so the drone landed."

    def armed(self):
        beat = self.link.fresh("HEARTBEAT", 3)
        return beat is None or bool(beat["base_mode"] & ARMED)   # No heartbeat: assume it is flying.

    async def fly(self, writer, parameters):
        self.airborne = True
        steps = asyncio.create_task(self.outbound(writer, parameters))
        asked = asyncio.create_task(self.land_request.wait())
        failure = None
        try:
            await asyncio.wait((steps, asked), return_when=asyncio.FIRST_COMPLETED)
            if not steps.done():
                self.result["land_requested"] = True
                if self.hand and self.hand.on_vision:
                    self.hand.finish = True
                else:
                    steps.cancel()
            await asyncio.wait((steps,))
            if not steps.cancelled() and steps.exception():
                failure = steps.exception()
        finally:
            for job in (steps, asked):
                job.cancel()
            await asyncio.gather(steps, asked, return_exceptions=True)
        if failure:
            # After a failed hold, GPS still works, so land. Any other failure leaves the drone to the pilot.
            if self.hand is None:
                raise failure
            self.result["hold_problem"] = str(failure) or type(failure).__name__
            print(f"{self.result['hold_problem']} Landing on GPS.", flush=True)
        if not self.armed():
            self.airborne = False
            raise MissionStopped("Stopped before takeoff.")
        if self.hand:
            await self.hand.restore_gps()
            await asyncio.sleep(2)   # Let the position settle after changing its source.
        require_guided(self.link, armed=True)
        self.phase("landing")
        await self.flight.land()
        self.airborne = False

    async def run(self):
        journal = (self.folder / "flight.csv").open("w", newline="", encoding="utf-8")
        writer = csv.DictWriter(journal, fieldnames=FIELDS)
        writer.writeheader()
        try:
            parameters = await self.prepare()
            route = self.fly(writer, parameters)
            await (self.pilot.supervise(route) if self.pilot else route)
            self.phase("done")
        except (Exception, asyncio.CancelledError) as error:
            self.result["error"] = str(error) or type(error).__name__
            self.on_phase("stopped")
            print(self.result["error"], flush=True)
            if self.airborne and self.armed():
                print("Movement commands stopped. Pilot: check the drone and take control.", flush=True)
            if isinstance(error, asyncio.CancelledError):
                raise
        finally:
            # Vision messages must keep flowing until the FC is back on GPS, whoever is flying.
            if self.hand and self.hand.on_vision:
                self.result["gps_restored"] = await self.hand.restore_gps()
                if not self.hand.on_vision:
                    print("The position source is back on GPS.", flush=True)
                else:
                    print("COULD NOT SWITCH BACK TO GPS. Pilot: use Alt Hold.", flush=True)
            if self.runtime and not (self.hand and self.hand.on_vision):
                self.runtime.send = None
            journal.close()
            (self.folder / "result.json").write_text(json.dumps(self.result, indent=2, default=str), encoding="utf-8")
        return self.result["landed_and_disarmed"]
