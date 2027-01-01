"""Simulation only: fly out on GPS, hold on vision, return to GPS and land.

Everything runs on Gazebo time, so a slow computer doesn't change the result. Gazebo's
true pose goes to a file for scoring and is never passed to the flight code.
"""
import argparse
import asyncio
from contextlib import ExitStack
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time

os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import cv2
import numpy as np

from localnav.fused_runtime import FusedPipeline, FusedRuntime, map_process, match_photo
from localnav.geometry import body_to_ned
from localnav.slam_runtime import SlamPipeline, SlamRuntime, map_photo, save_map, slam_process
from localnav.flow_hold import HandOver, HoldSettings, VisionLost, drift
from localnav.flow_pipeline import FlowPipeline, PipelineConfig
from localnav.flow_runtime import STREAMS as FLOW_STREAMS, FlowRuntime, Recorder, check_vision_parameters
from localnav.mavlink import Link
from localnav.x500_guided import FIELDS, STREAMS, Flight, route_offsets, stable_preflight
from localnav.x500_preflight import FIRMWARE, X500_EKF, firmware_version, observe, read_parameters
from run_x500_sitl import firmware_binary, stock_parameters, stop_child

# Each fault starts some seconds into the hold. `grace` waits out a loss instead of using GPS.
CASES = {
    "clean": {},
    "delay100": dict(frame_delay_s=.1),
    "height10": dict(range_scale=1.1),
    "yaw5": dict(camera_yaw_deg=5.),
    "lean3": dict(camera_lean_deg=3.),     # A crooked mount the program knows nothing about, sideways and forward.
    "loss1s": dict(blank=(20., 21.), grace=3.),
    "gps_jump": dict(gps_jump=(15., 40.)),
    "loss_long": dict(blank=(20., math.inf)),
    "pi_stops": dict(stop_at=20.),
    # Air pressure as recorded on 17 November 2026, and the laser as it read in daylight on that flight.
    "air_calm": dict(air="calm", daylight=True, pressure=True),
    "air_gusty": dict(air="gusty", daylight=True, pressure=True),
    "air_rough": dict(air="rough", daylight=True, pressure=True),
    "air_laser_only": dict(air="calm", daylight=True),      # The height as it was before. Expected to fail.
    "slam_dies": dict(kill_slam=40.),      # Only with --slam: its process is killed in mid-flight.
}
ALTITUDE, LEG_M, LIMIT_M = 1.5, 2., .5
UDP_PORT, RC_PORT = 14558, 15558
CAMERA_FRD = (0., 0., .08)
# The simulated range reads zero with the drone on its legs, 0.195 m below the FC.
RANGE_FRD = (0., 0., .195)
WORLD = "flow_hold"


def ground_texture(path, seed=4, metres=12, pixels=4096):
    """Asphalt-like: broad patches, fine grain and scattered stones."""
    rng = np.random.default_rng(seed)
    image = np.full((pixels, pixels), 115, np.float32)
    for cells, strength in ((24, 16), (160, 12), (1000, 12), (pixels, 10)):
        noise = rng.normal(0, strength, (cells, cells)).astype(np.float32)
        image += cv2.resize(noise, (pixels, pixels), interpolation=cv2.INTER_CUBIC)
    for _ in range(metres * metres * 120):
        x, y = rng.integers(0, pixels, 2)
        cv2.circle(image, (int(x), int(y)), int(rng.integers(1, 5)), float(rng.integers(40, 215)), -1, cv2.LINE_AA)
    cv2.imwrite(str(path), cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))


def daylight(height, rng):
    """What our VL53L0X answers in cm at a true height: often nothing, and too little (docs/results/pi_and_real_flight.md)."""
    steps = (.4, .5, .7, .9, 1.1, 1.3, 1.5, 1.8, 2.5)
    if rng.random() > np.interp(height, steps, (1, 1, .95, .85, .70, .43, .36, .09, .09)):
        return None
    share = np.interp(height, steps, (1, .95, .88, .81, .71, .69, .62, .46, .30))
    return round(100 * height * (share + (rng.normal(0, .08) if height > .6 else 0)))


def real_sensors(simulator, rng, laser=True, air=True):
    """Turns the simulator's perfect laser and pressure messages into ones like our own."""
    rest = []

    def change(message, fields):
        if laser and message == "DISTANCE_SENSOR" and simulator.up is not None:
            rest.append(simulator.up) if not rest else None      # On its legs the laser reads zero.
            return fields | dict(current_distance=daylight(simulator.up - rest[0], rng) or 0)
        if air and message.startswith("SCALED_PRESSURE"):        # Each real reading also jitters.
            return fields | dict(press_abs=fields["press_abs"] - .11 * rng.normal(0, .13 if message.endswith("2") else .2))
        return fields
    return change


async def blow(link, air, clock, note=lambda **_: None):
    """Recorded pressure wander. The FC feels it too, so it also climbs and sinks with it."""
    wander = json.loads((ROOT / "config/pressure_wander.json").read_text(encoding="utf-8"))[air]
    t0 = clock()
    while True:
        at = clock() - t0      # Forwards, then backwards, so there is never a jump.
        value = float(np.interp(at % (2 * len(wander) - 2), range(2 * len(wander) - 1), wander + wander[-2::-1]))
        for name in ("SIM_BARO_GLITCH", "SIM_BAR2_GLITCH"):
            await link.send("PARAM_SET", dict(target_system=1, target_component=1, param_id=name, param_value=value, param_type=9))
        note(t=clock(), event="air", metres=value)
        await asyncio.sleep(.5)


class Simulator:
    """Camera images, simulation time and a truth log from Gazebo."""

    def __init__(self, truth_path):
        from gz.msgs10.image_pb2 import Image
        from gz.msgs10.pose_v_pb2 import Pose_V
        from gz.transport13 import Node
        self.lock = threading.Lock()
        self.time = self.wall = None
        self.latest = -math.inf
        self.rate, self.on_image, self.sequence = 1., None, 0
        self.first = self.up = None
        self.truth = truth_path.open("w", encoding="utf-8")
        self.node = Node()
        if not (self.node.subscribe(Pose_V, f"/world/{WORLD}/pose/info", self._pose)
                and self.node.subscribe(Image, "/localnav/camera", self._image)):
            raise RuntimeError("Could not subscribe to Gazebo")

    @staticmethod
    def seconds(message):
        return message.header.stamp.sec + message.header.stamp.nsec * 1e-9

    def _pose(self, message):
        stamp, wall = self.seconds(message), time.monotonic()
        with self.lock:
            if self.time is not None and wall - self.wall > .001:
                self.rate += .05 * (min(3., (stamp - self.time) / (wall - self.wall)) - self.rate)
            if self.first is None:
                self.first = (stamp, wall)
            self.time, self.wall = stamp, wall
            for pose in message.pose:
                if pose.name == "local_iris" and not self.truth.closed:
                    # Gazebo is east, north, up.
                    p, q = pose.position, pose.orientation
                    self.up = p.z
                    self.truth.write(json.dumps(dict(t=stamp, n=p.y, e=p.x, up=p.z, q=[q.w, q.x, q.y, q.z])) + "\n")

    def _image(self, message):
        handler = self.on_image
        if handler is None or message.pixel_format_type != 3:
            return
        rows = np.frombuffer(message.data, np.uint8).reshape(message.height, message.step)
        rgb = rows[:, :message.width * 3].reshape(message.height, message.width, 3)
        stamp = self.seconds(message)
        received = max(self.clock(), stamp)
        self.sequence += 1
        handler(rgb[:, :, ::-1], stamp, received, self.sequence)

    def clock(self):
        """Simulation seconds, carried forward briefly between Gazebo messages. Never goes back."""
        with self.lock:
            if self.time is None:
                return 0.
            now = self.time + min(.05, max(0., (time.monotonic() - self.wall) * self.rate))
            self.latest = max(self.latest, now)
            return self.latest

    def real_time_factor(self):
        return (self.time - self.first[0]) / (self.wall - self.first[1])

    def close(self):
        self.on_image = None
        for topic in (f"/world/{WORLD}/pose/info", "/localnav/camera"):
            self.node.unsubscribe(topic)
        with self.lock:
            self.truth.close()


def start_gazebo(folder, stack, ground=ground_texture):
    plugins = Path.home() / "ardupilot_gazebo"
    if not (plugins / "build/libArduPilotPlugin.so").is_file() or not shutil.which("gz"):
        raise RuntimeError("Run this in the Ubuntu VM with Gazebo and ardupilot_gazebo")
    ground(folder / "ground.png")
    world = folder / "world.sdf"
    world.write_text((ROOT / "worlds/flow_hold.sdf").read_text(encoding="utf-8").replace(
        "<albedo_map>TEXTURE<", f"<albedo_map>{folder / 'ground.png'}<"), encoding="utf-8")
    os.environ["GZ_PARTITION"] = f"flow_hold_{os.getpid()}_{folder.name}"
    env = os.environ | {"LIBGL_ALWAYS_SOFTWARE": "1", "GZ_SIM_SYSTEM_PLUGIN_PATH": str(plugins / "build"),
                        "GZ_SIM_RESOURCE_PATH": f"{ROOT / 'models'}:{plugins / 'models'}:{plugins / 'worlds'}"}
    log = stack.enter_context((folder / "gazebo.log").open("w"))
    child = subprocess.Popen(["gz", "sim", "-r", "-s", "-v2", str(world)], cwd=folder, env=env, stdout=log,
                             stderr=subprocess.STDOUT, start_new_session=True)
    stack.callback(stop_child, child)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise RuntimeError("Gazebo stopped during startup. See gazebo.log")
        try:
            topics = subprocess.run(["gz", "topic", "-l"], env=env, capture_output=True, text=True, timeout=5).stdout
        except subprocess.TimeoutExpired:
            topics = ""
        if "/localnav/camera" in topics.splitlines():
            return child
        time.sleep(.4)
    raise RuntimeError("Gazebo did not start its camera. See gazebo.log")


def start_arducopter(binary, folder, stack, extra=None):
    base = folder / "base.parm"
    base.write_text("".join(f"{k} {v}\n" for k, v in {**X500_EKF, "GPS1_TYPE": 1, "GPS2_TYPE": 0, "ARMING_SKIPCHK": 0,
                    "FS_THR_ENABLE": 1, "WP_SPD_UP": 1, "WP_SPD_DN": .7, **(extra or {})}.items()), encoding="ascii")
    files = [stock_parameters("copter.parm"), stock_parameters("gazebo-iris.parm"), base, ROOT / "config/flow_hold_sitl.parm"]
    log = stack.enter_context((folder / "arducopter.log").open("w"))
    child = subprocess.Popen([str(binary), "--model", "JSON", "--speedup", "1", "-I0", "--rc-in-port", str(RC_PORT),
        f"--serial0=udpclient:127.0.0.1:{UDP_PORT}", "--home=-35.363262,149.165237,584,0",
        "--defaults", ",".join(map(str, files))], cwd=folder, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    stack.callback(stop_child, child)
    return child


async def radio():
    """A connected transmitter with centred sticks and low throttle, on SITL's RC input socket."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        while True:
            sender.sendto(struct.pack("<16H", 1500, 1500, 1000, 1500, *([1000] * 12)), ("127.0.0.1", RC_PORT))
            await asyncio.sleep(.05)


async def until(condition, wall_s, message):
    end = time.monotonic() + wall_s
    while not condition():
        if time.monotonic() > end:
            raise RuntimeError(message)
        await asyncio.sleep(.1)


def grounded(link):
    beat = link.fresh("HEARTBEAT", 5)
    return bool(beat) and not beat["base_mode"] & 128


async def fly(name, fault, binary, folder, hold_s, encoders=None, laps=0, own_map=None, slam=False, altitude=ALTITUDE):
    result = dict(case=name, fault={k: str(v) for k, v in fault.items()}, engine="Gazebo Iris, ArduCopter SITL",
                  phase="start", legs=[], passed=False)
    tasks, armed = [], False
    with ExitStack() as stack:
        start_gazebo(folder, stack)
        start_arducopter(binary, folder, stack)
        simulator = Simulator(folder / "truth.jsonl")
        stack.callback(simulator.close)
        await until(lambda: simulator.time is not None, 30, "No Gazebo pose messages")
        clock = simulator.clock
        config = PipelineConfig(hfov_deg=66., camera_yaw_deg=fault.get("camera_yaw_deg", 0.), camera_frd=CAMERA_FRD,
                                range_frd=RANGE_FRD, use_pressure=fault.get("pressure", False))
        recorder = Recorder(folder / "session", clock(), dict(case=name, simulation=True))
        stack.callback(recorder.close)
        if encoders:
            if own_map:   # Made earlier from a recorded flight, with its index beside it.
                shutil.copytree(own_map / "index", folder / "index")
                shutil.copy(own_map / "map.png", folder)
                spec = json.loads((own_map / "map.json").read_text(encoding="utf-8"))
                (folder / "map.json").write_text(json.dumps(spec | dict(image=str(folder / "map.png"))))
                result["map"] = str(own_map)
            else:
                from tools.flow.fusion_bench import make_map
                make_map(cv2.imread(str(folder / "ground.png"), cv2.IMREAD_GRAYSCALE), folder, encoders, seed=4)
            pool = map_process(map_path=folder / "map.json", index_dir=folder / "index", encoder=encoders / "drone.onnx",
                               config=config)
            stack.callback(pool.shutdown, wait=False, cancel_futures=True)
            runtime = FusedRuntime(FusedPipeline(config), lambda *photo: pool.submit(match_photo, *photo),
                                   recorder=recorder, clock=clock)
        elif slam:
            pool = slam_process(config=config)
            stack.callback(pool.shutdown, wait=False, cancel_futures=True)
            runtime = SlamRuntime(SlamPipeline(config), lambda *photo: pool.submit(map_photo, *photo), recorder=recorder, clock=clock)
        else:
            runtime = FlowRuntime(FlowPipeline(config), recorder=recorder, clock=clock)
        lean = math.radians(fault.get("camera_lean_deg", 0.))
        runtime.pipeline.mount = body_to_ned(lean, lean, 0.) @ runtime.pipeline.mount
        hand = None
        started = []

        real = real_sensors(simulator, np.random.default_rng(5), "daylight" in fault, "air" in fault)

        def receive(message, fields, _):
            now = clock()
            fields = real(message, fields)
            if message == "DISTANCE_SENSOR" and "range_scale" in fault:
                fields = fields | dict(current_distance=round(fields["current_distance"] * fault["range_scale"]))
            runtime.receive(message, fields, now)
            if hand:
                hand.receive(message, fields, now)

        link = Link(server_port=50058, message_callback=receive)
        stack.callback(link.close)
        loop = asyncio.get_running_loop()

        def image(pixels, stamp, received, sequence):
            begin, end = fault.get("blank", (math.inf, math.inf))
            if started and begin <= stamp - started[0] < end:
                pixels = np.full_like(pixels, 127)
            jpeg = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
            frame = dict(sequence=sequence, sensor_timestamp_ns=round(stamp * 1e9), jpeg=jpeg)

            async def deliver():
                due = received + fault.get("frame_delay_s", 0.)
                while clock() < due:
                    await asyncio.sleep(.002)
                runtime.add_frame(frame | dict(host_received_monotonic_ns=round(max(received, clock()) * 1e9)))

            asyncio.run_coroutine_threadsafe(deliver(), loop)

        try:
            tasks.append(asyncio.create_task(radio()))
            await link.connect(f"udpin://127.0.0.1:{UDP_PORT}", request_streams=False)
            await observe(link, tuple((dict(STREAMS) | dict(FLOW_STREAMS) | {32: 20, 242: 1}).items()))
            await until(lambda: "AUTOPILOT_VERSION" in link.latest, 10, "The FC did not report its firmware")
            result["firmware"] = firmware_version(link.latest.get("AUTOPILOT_VERSION", (0, {}))[1])
            if result["firmware"] != FIRMWARE:
                raise RuntimeError(f"Expected ArduCopter {FIRMWARE}, found {result['firmware']}")
            result["vision_parameters"] = await check_vision_parameters(link, CAMERA_FRD)
            runtime.send = link.send
            simulator.on_image = image
            flow_task = asyncio.create_task(runtime.run())
            tasks.append(flow_task)
            if "air" in fault:
                tasks.append(asyncio.create_task(blow(link, fault["air"], clock, lambda **row: recorder.add("events", row))))
            parameters = await read_parameters(link, (*X500_EKF, "GPS1_TYPE", "GPS_HDOP_GOOD", "ARMING_SKIPCHK"))
            await until(lambda: (link.fresh("GPS_RAW_INT", 3) or {}).get("fix_type", 0) >= 3, 90, "No simulated GPS fix")
            result["phase"] = "preflight"
            await until(lambda: link.fresh("HEARTBEAT", 3) is not None, 10, "No heartbeat")
            await link.command(176, [1, 4, 0, 0, 0, 0, 0])
            baseline = await stable_preflight(link, parameters, timeout=150)
            writer = csv.DictWriter(stack.enter_context((folder / "flight.csv").open("w", newline="")), fieldnames=FIELDS)
            writer.writeheader()
            flight = Flight(link, parameters, writer, result, on_armed=lambda: recorder.add("events", dict(t=clock(), event="armed")))
            armed = True
            yaw, down = await flight.arm_and_takeoff(altitude, baseline)
            print(f"{name}: took off on GPS", flush=True)
            hand = HandOver(link, runtime, down, HoldSettings(hold_s=hold_s, lost_grace_s=fault.get("grace", 0.)),
                            result, CAMERA_FRD)
            end = route_offsets("line", LEG_M, yaw)[0]
            await flight.fly_leg(1, (0., 0.), end, yaw, down, altitude)
            result["phase"] = "vision hold"

            def begin():
                started.append(clock())
                recorder.add("events", dict(t=clock(), event="vision_hold"))
                print(f"{name}: holding on vision", flush=True)

            if laps:
                lap = [(0, -3), (-4, -3), (-4, 3), (0, 3), (0, 0)]
                path, seconds, stops = route_path([(0, 0), *lap * laps], .5, 4.)
                hand.path = path
                hand.settings = HoldSettings(hold_s=seconds, lost_grace_s=fault.get("grace", 0.))
            holding = asyncio.create_task(hand.hold(begin))
            tasks.append(holding)
            if "gps_jump" in fault:
                async def jump():
                    await until(lambda: started, 90, "The hold never began")
                    for at, degrees in zip(fault["gps_jump"], (.0003, 0.)):
                        while clock() < started[0] + at:
                            await asyncio.sleep(.02)
                        await link.system.param.set_param_float("SIM_GPS1_GLTCH_X", degrees)
                        recorder.add("events", dict(t=clock(), event=f"gps_offset_{degrees}"))
                tasks.append(asyncio.create_task(jump()))
            if slam and "kill_slam" in fault:
                async def kill():
                    await until(lambda: started, 90, "The hold never began")
                    while clock() < started[0] + fault["kill_slam"]:
                        await asyncio.sleep(.05)
                    for child in list(pool._processes.values()):
                        child.kill()
                    recorder.add("events", dict(t=clock(), event="slam_killed"))
                tasks.append(asyncio.create_task(kill()))
            if "stop_at" in fault:
                while not holding.done() and not (started and clock() >= started[0] + fault["stop_at"]):
                    await asyncio.sleep(.02)
                if holding.done():
                    holding.result()
                # The whole Pi program dies: no vision and no more commands.
                for job in (holding, flow_task):
                    job.cancel()
                result.update(phase="Pi stopped", pi_stopped_s=clock())
                await until(lambda: grounded(link), 240, "The FC did not land by itself")
                result.update(landed_and_disarmed=True, landed_s=clock())
                armed = False
            else:
                try:
                    await holding
                except VisionLost as error:
                    print(f"{name}: {error} Back on GPS.", flush=True)
                result["hold_end_s"] = result["vision_started_s"] + result["held_s"]
                await asyncio.sleep(3)
                await flight.land()
                armed = False
            for job in tasks:
                # A reported vision loss is handled above, so only unexpected failures stop here.
                if job is not holding and job.done() and not job.cancelled() and job.exception():
                    raise job.exception()
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"
            print(f"{name}: {result['error']}", flush=True)
        finally:
            if armed and not grounded(link):
                try:
                    await link.command(21)
                    await until(lambda: grounded(link), 120, "Landing was not confirmed")
                    result["emergency_landed"] = True
                except Exception as error:
                    result["landing_error"] = str(error)
            if slam and "kill_slam" not in fault:
                try:
                    result["slam_map"] = await asyncio.wait_for(asyncio.wrap_future(pool.submit(save_map, folder)), 30)
                except Exception as error:
                    result["slam_map_error"] = repr(error)
            for job in tasks:
                job.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            result.update(runtime=runtime.summary(), real_time_factor=simulator.real_time_factor(), status_text=link.status_text)
    if laps and "vision_started_s" in result and "hold_end_s" in result:
        judge_route(result, folder, stops, path, result["vision_started_s"])
        result["passed"] = bool(result.get("landed_and_disarmed") and "error" not in result
                                and result["route"]["largest_corner_m"] <= LIMIT_M)
    else:
        judge(name, fault, result, folder, hold_s)
    return result


def route_path(corners, speed, pause):
    """Metres from the start at each second: straight legs with a pause at every corner."""
    legs, t = [], pause
    for a, b in zip(corners, corners[1:]):
        a, b = np.array(a, float), np.array(b, float)
        seconds = np.linalg.norm(b - a) / speed
        legs.append((t, seconds, a, b))
        t += seconds + pause

    def at(now):
        place = np.array(corners[0], float)
        for begin, seconds, a, b in legs:
            if now >= begin:
                place = a + (b - a) * min(1., (now - begin) / seconds)
        return place
    return at, t, [begin + seconds + pause for begin, seconds, _, _ in legs]


def judge_route(result, folder, stops, path, clock_start):
    """How far the drone really was from each corner, and the estimate from the truth."""
    truth = np.array([(r["t"], r["n"], r["e"]) for r in map(json.loads, (folder / "truth.jsonl").read_text().splitlines())])
    true = lambda t: np.array([np.interp(t, truth[:, 0], truth[:, k]) for k in (1, 2)])
    start = true(clock_start)
    corners = [float(np.linalg.norm(true(clock_start + s) - start - path(s))) for s in stops
               if clock_start + s <= result.get("hold_end_s", 0) + .1]
    rows = [json.loads(line) for line in (folder / "session/flow.jsonl").read_text().splitlines()]
    rows = [r for r in rows if clock_start <= r["seconds"] <= result.get("hold_end_s", 0) and r["quality"] >= 0]
    seen = np.array([(r["north_m"], r["east_m"]) for r in rows])
    real = np.array([true(r["seconds"]) for r in rows])
    error = np.linalg.norm((seen - seen[0]) - (real - real[0]), axis=1)
    result["route"] = dict(corners=len(stops), corner_errors_m=corners, largest_corner_m=max(corners, default=None),
                           estimate_error_m=dict(largest=float(error.max()), typical=float(np.median(error))))


def judge(name, fault, result, folder, hold_s):
    truth = [json.loads(line) for line in (folder / "truth.jsonl").read_text().splitlines()]
    points = [(r["t"], r["n"], r["e"]) for r in truth]
    begin = result.get("vision_started_s")
    landed = result.get("landed_and_disarmed", False) and "error" not in result
    if begin is None:
        return
    if "stop_at" in fault:
        result["true_drift_before_stop"] = drift(points, begin, result["pi_stopped_s"])
        result["true_drift_until_landed"] = drift(points, begin, result.get("landed_s", points[-1][0]))
        result["passed"] = bool(landed)
    else:
        score = result["true_drift"] = drift(points, begin, result["hold_end_s"])
        if name == "loss_long":
            result["passed"] = bool(landed and result.get("returned_to_gps_after_loss") and score["max_m"] <= LIMIT_M)
        else:
            result["passed"] = bool(landed and result["held_s"] >= hold_s and score["max_m"] <= LIMIT_M)
    heights = [r["up"] for r in truth if begin + 2 < r["t"] < begin + 15]
    flow = [json.loads(line) for line in (folder / "session/flow.jsonl").read_text().splitlines()]
    flow = [r for r in flow if begin <= r["seconds"] <= result.get("hold_end_s", 0)]
    known = np.array([(r["seconds"], r["height_m"]) for r in flow if r["height_m"]]).reshape(-1, 2)
    up = np.interp(known[:, 0], [r["t"] for r in truth], [r["up"] for r in truth])
    low = min(r["up"] for r in truth)
    result["height"] = dict(known=len(known) / max(1, len(flow)), true_lowest=float(min(up - low, default=0)), true_highest=float(max(up - low, default=0)),
                            resets=flow[-1]["resets"] - flow[0]["resets"] if flow else None,
                            # The camera is .08 m below the FC, which rests .195 m above the ground.
                            error_typical=float(np.median(abs(known[:, 1] - (up - low + .115)))) if len(known) else None,
                            error_95=float(np.percentile(abs(known[:, 1] - (up - low + .115)), 95)) if len(known) else None)
    result["true_height_m"] = float(np.median(heights)) if heights else None


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", default=["clean"], help=f"Any of {', '.join(CASES)}")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--hold-s", type=float, default=60.)
    parser.add_argument("--laps", type=int, default=0, help="fly this many 20 m loops on vision instead of a hold")
    parser.add_argument("--height", type=float, default=ALTITUDE)
    parser.add_argument("--map-encoders", type=Path, help="also match a map, with the networks in this folder")
    parser.add_argument("--map", type=Path, help="folder from build_ground_map.py, used instead of a copy of the ground")
    parser.add_argument("--slam", action="store_true", help="correct flow with a map drawn during the flight")
    args = parser.parse_args()
    if args.slam and args.map_encoders:
        parser.error("Use either --slam or --map-encoders")
    if args.map and not args.map_encoders:
        parser.error("--map also needs --map-encoders")
    if sys.platform != "linux" or set(args.cases) - set(CASES):
        parser.error(f"Run in the Ubuntu VM with cases from: {', '.join(CASES)}")
    output = ROOT / "output" / f"flow_hold_{datetime.now():%Y%m%d_%H%M%S}"
    output.mkdir(parents=True)
    results = []
    for case in args.cases:
        for run in range(args.repeat):
            label = f"{case}_{run + 1}"
            with TemporaryDirectory(prefix="flow-hold-") as temporary:
                folder = Path(temporary) / label
                folder.mkdir()
                binary = firmware_binary(folder)
                try:
                    result = await fly(case, CASES[case], binary, folder, args.hold_s,
                                       args.map_encoders and args.map_encoders.resolve(), args.laps,
                                       args.map and args.map.resolve(), args.slam, args.height)
                except Exception as error:
                    result = dict(case=case, passed=False, error=f"{type(error).__name__}: {error}")
                (folder / "result.json").write_text(json.dumps(result, indent=2, default=str))
                shutil.copytree(folder, output / label, ignore=shutil.ignore_patterns(
                    "arducopter", "eeprom.bin", "ground.png", "terrain", "world.sdf"))
            results.append(result)
            shown = result.get("true_drift") or result.get("true_drift_until_landed") or {}
            print(f"{'PASS' if result['passed'] else 'FAIL'} {label}: true drift {shown.get('max_m')} m, "
                  f"held {result.get('held_s')} s, route {result.get('route')} height {result.get('height')} {result.get('error', '')}", flush=True)
            (output / "summary.json").write_text(json.dumps(results, indent=2, default=str))
    print(output)
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
