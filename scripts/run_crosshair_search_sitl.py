"""Simulation only: search an unknown 8 x 8 m area for a crosshair, with SLAM drawing the map.

The drone takes off on GPS in the middle of the area, hands over to vision and searches it in lanes. When
several photos agree on a crosshair it flies there and hovers. Then it goes back to GPS and lands. The place
of the crosshair is random. It goes to ground.json for scoring and is never passed to the flight code.
"""
import argparse
import asyncio
from contextlib import ExitStack
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_flow_hold_sitl as sim     # First: it sets the environment for the message libraries.
import cv2
import numpy as np

from localnav.crosshair import crosshair_image
from localnav.crosshair_search import CrosshairSearch, SearchRuntime, lanes
from localnav.flow_hold import HandOver, HoldSettings
from localnav.flow_pipeline import PipelineConfig
from localnav.flow_runtime import STREAMS as FLOW_STREAMS, Recorder, check_vision_parameters
from localnav.mavlink import Link
from localnav.slam_runtime import SlamPipeline, map_photo, save_map, slam_process
from localnav.x500_guided import FIELDS, STREAMS, Flight, stable_preflight
from localnav.x500_preflight import FIRMWARE, X500_EKF, firmware_version, observe, read_parameters
from run_x500_sitl import firmware_binary

SIDE_M, HFOV, GROUND_M, LIMIT_S = 8., 66., 12., 300.
CASES = {
    **{f"find_{seed}": dict(seed=seed) for seed in range(1, 7)},
    "map_all": dict(seed=11, map_all=True),      # Finishes the whole map, then returns to the crosshair.
    "none": dict(seed=12, crosshair=False),
    "decoys": dict(seed=13, crosshair=False, decoys=True),
}


def draw_ground(path, *, seed, crosshair=True, decoys=False, side=SIDE_M, **_):
    """New asphalt for every seed, with the sheets laid on it at random places and headings."""
    sim.ground_texture(path, seed=100 + seed)
    image = cv2.imread(str(path))
    rng, per_metre = np.random.default_rng(seed), image.shape[0] / GROUND_M

    def lay(sheet, wide):
        n, e = rng.uniform(-side / 2 + .3, side / 2 - .3, 2)
        turn, scale = rng.uniform(0, 360), wide * per_metre / sheet.shape[0]
        m = cv2.getRotationMatrix2D(((sheet.shape[1] - 1) / 2, (sheet.shape[0] - 1) / 2), turn, scale)
        m[:, 2] += (np.array([GROUND_M / 2 + e, GROUND_M / 2 - n]) * per_metre - .5
                    - np.array([(sheet.shape[1] - 1) / 2, (sheet.shape[0] - 1) / 2]))
        size = image.shape[1::-1]
        mask = cv2.warpAffine(np.ones(sheet.shape, np.float32), m, size)[..., None]
        drawn = cv2.warpAffine(sheet.astype(np.float32), m, size, flags=cv2.INTER_AREA)[..., None]
        image[:] = np.clip(image * (1 - mask) + drawn * mask * .95, 0, 255)
        return dict(north_m=float(n), east_m=float(e), turn_deg=float(turn))

    truth = dict(crosshair=lay(crosshair_image(400), .3) if crosshair else None, decoys=[])
    if decoys:
        square = np.full((400, 400), 255, np.uint8)
        lines = square.copy()
        lines[150:250] = 0
        for sheet, wide in ((square, .3), (lines, .3), (crosshair_image(400), .6), (255 - crosshair_image(400), .3)):
            truth["decoys"].append(lay(sheet, wide))
    cv2.imwrite(str(path), image)
    (path.parent / "ground.json").write_text(json.dumps(truth, indent=2))


async def fly(name, case, binary, folder):
    result = dict(case=name, engine="Gazebo Iris, ArduCopter SITL", phase="start", legs=[], passed=False, states=[])
    tasks, armed = [], False
    with ExitStack() as stack:
        sim.start_gazebo(folder, stack, lambda path: draw_ground(path, **case))
        sim.start_arducopter(binary, folder, stack)
        simulator = sim.Simulator(folder / "truth.jsonl")
        stack.callback(simulator.close)
        await sim.until(lambda: simulator.time is not None, 30, "No Gazebo pose messages")
        clock = simulator.clock
        config = PipelineConfig(hfov_deg=HFOV, camera_frd=sim.CAMERA_FRD, range_frd=sim.RANGE_FRD, use_pressure=True)
        recorder = Recorder(folder / "session", clock(), dict(case=name, simulation=True))
        stack.callback(recorder.close)
        pool = slam_process(config=config)
        stack.callback(pool.shutdown, wait=False, cancel_futures=True)
        runtime = SearchRuntime(SlamPipeline(config), lambda *photo: pool.submit(map_photo, *photo), every_s=.4,
                                recorder=recorder, clock=clock)
        hand = None

        real = sim.real_sensors(simulator, np.random.default_rng(5))

        def receive(message, fields, _):
            now, fields = clock(), real(message, fields)
            runtime.receive(message, fields, now)
            if hand:
                hand.receive(message, fields, now)

        link = Link(server_port=50058, message_callback=receive)
        stack.callback(link.close)
        loop = asyncio.get_running_loop()

        def image(pixels, stamp, received, sequence):
            jpeg = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
            frame = dict(sequence=sequence, sensor_timestamp_ns=round(stamp * 1e9), jpeg=jpeg,
                         host_received_monotonic_ns=round(received * 1e9))
            loop.call_soon_threadsafe(runtime.add_frame, frame)

        try:
            tasks.append(asyncio.create_task(sim.radio()))
            await link.connect(f"udpin://127.0.0.1:{sim.UDP_PORT}", request_streams=False)
            await observe(link, tuple((dict(STREAMS) | dict(FLOW_STREAMS) | {32: 20, 242: 1}).items()))
            tasks.append(asyncio.create_task(sim.blow(link, "rough", clock)))
            await sim.until(lambda: "AUTOPILOT_VERSION" in link.latest, 10, "The FC did not report its firmware")
            result["firmware"] = firmware_version(link.latest.get("AUTOPILOT_VERSION", (0, {}))[1])
            if result["firmware"] != FIRMWARE:
                raise RuntimeError(f"Expected ArduCopter {FIRMWARE}, found {result['firmware']}")
            await check_vision_parameters(link, sim.CAMERA_FRD)
            runtime.send = link.send
            simulator.on_image = image
            tasks.append(asyncio.create_task(runtime.run()))
            parameters = await read_parameters(link, (*X500_EKF, "GPS1_TYPE", "GPS_HDOP_GOOD", "ARMING_SKIPCHK"))
            await sim.until(lambda: (link.fresh("GPS_RAW_INT", 3) or {}).get("fix_type", 0) >= 3, 90, "No simulated GPS fix")
            result["phase"] = "preflight"
            await sim.until(lambda: link.fresh("HEARTBEAT", 3) is not None, 10, "No heartbeat")
            await link.command(176, [1, 4, 0, 0, 0, 0, 0])
            baseline = await stable_preflight(link, parameters, timeout=150)
            writer = csv.DictWriter(stack.enter_context((folder / "flight.csv").open("w", newline="")), fieldnames=FIELDS)
            writer.writeheader()
            flight = Flight(link, parameters, writer, result, on_armed=lambda: recorder.add("events", dict(t=clock(), event="armed")))
            armed = True
            yaw, down = await flight.arm_and_takeoff(sim.ALTITUDE, baseline)
            print(f"{name}: took off on GPS", flush=True)
            hand = HandOver(link, runtime, down, HoldSettings(hold_s=LIMIT_S), result, sim.CAMERA_FRD)
            result["phase"] = "vision search"

            def state(new, place):
                row = dict(t=clock(), state=new, place=None if place is None else [float(v) for v in place])
                result["states"].append(row)
                recorder.add("events", dict(row, event="search"))
                print(f"{name}: {new} {row['place'] or ''}", flush=True)
                hand.finish = new in ("DONE", "MISSING")

            c, s = math.cos(yaw), math.sin(yaw)
            search = CrosshairSearch([(f * c - r * s, f * s + r * c) for f, r in lanes(SIDE_M, sim.ALTITUDE, HFOV)],
                                     map_all=case.get("map_all", False), on_state=state)
            runtime.on_place = search.seen

            def path(seconds):
                aim = search.path(seconds)
                recorder.add("events", dict(t=clock(), event="aim", north_m=float(aim[0]), east_m=float(aim[1])))
                return aim

            hand.path = path

            def begin():
                runtime.origin = np.array(result["hold_target_ne_m"]) - runtime.output.offset
                result["origin_ne_m"] = runtime.origin.tolist()
                recorder.add("events", dict(t=clock(), event="vision_hold"))
                print(f"{name}: searching on vision", flush=True)

            await hand.hold(begin)
            result["hold_end_s"] = result["vision_started_s"] + result["held_s"]
            await asyncio.sleep(3)
            await flight.land()
            armed = False
            for job in tasks:
                if job.done() and not job.cancelled() and job.exception():
                    raise job.exception()
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"
            print(f"{name}: {result['error']}", flush=True)
        finally:
            if armed and not sim.grounded(link):
                try:
                    await link.command(21)
                    await sim.until(lambda: sim.grounded(link), 120, "Landing was not confirmed")
                    result["emergency_landed"] = True
                except Exception as error:
                    result["landing_error"] = str(error)
            try:
                result["slam_map"] = await asyncio.wait_for(asyncio.wrap_future(pool.submit(save_map, folder)), 30)
            except Exception as error:
                result["slam_map_error"] = repr(error)
            for job in tasks:
                job.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            result.update(runtime=runtime.summary(), real_time_factor=simulator.real_time_factor(), status_text=link.status_text)
    judge(result, folder, case)
    return result


def judge(result, folder, case):
    """Scores with Gazebo's true positions."""
    if "hold_end_s" not in result:
        return
    rows = np.array([(r["t"], r["n"], r["e"], r["up"]) for r in map(json.loads, (folder / "truth.jsonl").read_text().splitlines())])
    true = lambda t: np.array([np.interp(t, rows[:, 0], rows[:, k]) for k in (1, 2)])
    begin, end = result["vision_started_s"], result["hold_end_s"]
    flow = [r for r in map(json.loads, (folder / "session/flow.jsonl").read_text().splitlines())
            if begin <= r["seconds"] <= end and r["quality"] >= 0]
    seen = np.array([(r["north_m"], r["east_m"]) for r in flow])
    real = np.array([true(r["seconds"]) for r in flow])
    error = np.linalg.norm((seen - seen[0]) - (real - real[0]), axis=1)
    moment = {row["state"]: row for row in result["states"]}
    score = result["score"] = dict(estimate_error_m=dict(typical=float(np.median(error)), largest=float(error.max())),
                                   flown_m=float(np.linalg.norm(np.diff(real[::10], axis=0), axis=1).sum()), seconds=end - begin)
    landed = bool(result.get("landed_and_disarmed") and "error" not in result)
    spot = json.loads((folder / "ground.json").read_text())["crosshair"]
    if not spot:
        result["passed"] = bool(landed and "MISSING" in moment and "FOUND" not in moment and error.max() <= sim.LIMIT_M)
        return
    if "OVER" not in moment:
        return
    spot = np.array([spot["north_m"], spot["east_m"]])
    settled = rows[(rows[:, 0] >= moment["OVER"]["t"] + 2) & (rows[:, 0] <= end)]
    away = np.linalg.norm(settled[:, 1:3] - spot, axis=1)
    score.update(found_after_s=moment["FOUND"]["t"] - begin, hover_from_crosshair_m=dict(typical=float(np.median(away)), largest=float(away.max())),
                 place_error_m=float(np.linalg.norm(moment["DONE"]["place"] + true(begin) - spot)) if "DONE" in moment else None,
                 landed_from_crosshair_m=float(np.linalg.norm(rows[-1, 1:3] - spot)))
    result["passed"] = bool(landed and "DONE" in moment and away.max() <= sim.LIMIT_M)


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", default=["find_1"], help=f"Any of {', '.join(CASES)}")
    args = parser.parse_args()
    if sys.platform != "linux" or set(args.cases) - set(CASES):
        parser.error(f"Run in the Ubuntu VM with cases from: {', '.join(CASES)}")
    output = ROOT / "output" / f"crosshair_search_{datetime.now():%Y%m%d_%H%M%S}"
    output.mkdir(parents=True)
    results = []
    for name in args.cases:
        with TemporaryDirectory(prefix="crosshair-search-") as temporary:
            folder = Path(temporary) / name
            folder.mkdir()
            try:
                result = await fly(name, CASES[name], firmware_binary(folder), folder)
            except Exception as error:
                result = dict(case=name, passed=False, error=f"{type(error).__name__}: {error}")
            (folder / "result.json").write_text(json.dumps(result, indent=2, default=str))
            shutil.copytree(folder, output / name, ignore=shutil.ignore_patterns("arducopter", "eeprom.bin", "ground.png", "terrain", "world.sdf"))
        results.append(result)
        print(f"{'PASS' if result['passed'] else 'FAIL'} {name}: {json.dumps(result.get('score'))} {result.get('error', '')}", flush=True)
        (output / "summary.json").write_text(json.dumps(results, indent=2, default=str))
    print(output)
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
