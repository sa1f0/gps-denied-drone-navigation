"""GPS-free GUIDED hover and local waypoints, exclusively via MAVSDK."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import time
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION","python")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from localnav.mavlink import Link, position_target
from localnav.runtime import VisionRuntime


async def wait_until(predicate,timeout,message):
    end = time.monotonic()+timeout
    while time.monotonic()<end:
        if predicate():
            return
        await asyncio.sleep(.1)
    raise RuntimeError(message)


async def run(args):
    Path("output").mkdir(exist_ok=True)
    config = json.loads(Path("config/cameras.json").read_text())[args.camera].copy()
    if args.source:
        config["source"] = args.source
    link = Link()
    vision = None
    vision_task = None
    armed = False
    result = {"passed":False,"waypoints":[],"known_pad_bootstrap":args.known_pad_bootstrap}
    try:
        await link.connect(args.address)
        await link.verify_parameters()
        vision = VisionRuntime(link,config,args.known_pad_bootstrap,matcher=args.matcher)
        await link.origin(vision.spec["ekf_origin"])
        vision_task = asyncio.create_task(vision.run())
        await wait_until(lambda:link.fresh("LOCAL_POSITION_NED") is not None,30,"EKF local position unavailable")
        origin = vision.spec["ekf_origin"]
        # LOCAL_POSITION_NED can arrive before EKF3's origin becomes available
        # to AHRS. Keep the launch prior streaming while normal startup settles.
        home_deadline = time.monotonic()+30
        while True:
            if vision_task.done():
                vision_task.result()
            try:
                # Initial EKF construction can clear an origin sent too early.
                await link.origin(origin)
                await link.home(origin)
                break
            except RuntimeError:
                if time.monotonic() >= home_deadline:
                    raise
                await asyncio.sleep(1)
        await link.command(401)  # run and report normal prearm checks
        await wait_until(lambda:bool((link.fresh("SYS_STATUS",2) or {}).get(
            "onboard_control_sensors_health",0)&(1<<28)),30,"Normal prearm checks did not become healthy")
        await link.command(176,[1,4,0,0,0,0,0])  # ArduCopter GUIDED, not PX4 Offboard
        await link.command(400,[1,0,0,0,0,0,0])  # normal arming checks apply
        armed = True
        await link.command(22,[0,0,0,0,0,0,args.altitude])
        await wait_until(vision.healthy,35,"No fresh visual lock after takeoff")
        # Verify actual altitude reached before entering the waypoint sequence.
        await wait_until(lambda:link.fresh("LOCAL_POSITION_NED") is not None and
                         abs(link.fresh("LOCAL_POSITION_NED")["z"]+args.altitude)<.5,
                         30,"Takeoff altitude not reached")
        for n,e in ((0.,0.),(2.,0.),(2.,2.),(0.,2.),(0.,0.)):
            start = time.monotonic()
            stable_since = None
            loss_since = None
            hold_ne = None
            while time.monotonic()-start < 40:
                if vision_task.done():
                    vision_task.result()
                if not vision.healthy():
                    loss_since = loss_since or time.monotonic()
                    if time.monotonic()-loss_since>1.:
                        raise RuntimeError("Visual estimate stale for 1 second; terminating mission and landing")
                    if hold_ne:
                        await link.send("SET_POSITION_TARGET_LOCAL_NED",position_target(*hold_ne,-args.altitude))
                    stable_since = None
                    await asyncio.sleep(.1)
                    continue
                loss_since = None
                await link.send("SET_POSITION_TARGET_LOCAL_NED",position_target(n,e,-args.altitude))
                position = link.fresh("LOCAL_POSITION_NED")
                if position:
                    hold_ne = (position["x"],position["y"])
                distance = ((position["x"]-n)**2+(position["y"]-e)**2)**.5 if position else 100.
                if distance<.5 and abs(position["z"]+args.altitude)<.5:
                    stable_since = stable_since or time.monotonic()
                    if time.monotonic()-stable_since>3:
                        result["waypoints"].append({"target_ne":[n,e],"error_m":distance,
                            "time":time.monotonic(),"ekf_ne":[position["x"],position["y"]],
                            "down":position["z"]})
                        print("Waypoint reached",n,e,flush=True)
                        break
                else:
                    stable_since = None
                await asyncio.sleep(.1)
            else:
                raise RuntimeError("Waypoint timeout")
        result["passed"] = True
    except Exception as exc:
        result["error"] = str(exc)
        print("Mission stopped:",exc,flush=True)
    finally:
        if armed:
            try:
                await link.command(21)  # LAND keeps barometric vertical control on vision loss
                await wait_until(lambda:(link.fresh("HEARTBEAT",2) or {}).get("base_mode",128)&128 == 0,
                                 45,"Landing/disarm confirmation timed out")
                result["landed_disarmed"] = True
            except Exception as exc:
                result["landed_disarmed"] = False
                result["landing_error"] = str(exc)
                result["passed"] = False
        if vision_task:
            vision_task.cancel()
            await asyncio.gather(vision_task,return_exceptions=True)
        if vision:
            result["visual_measurements"] = vision.visual_count
            vision.close()
        link.close()
        result["parameters"] = link.parameters
        result["status_text"] = link.status_text
        Path("output/sitl_mission.json").write_text(json.dumps(result,indent=2))
    if not result["passed"]:
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--address",default="udpin://0.0.0.0:14555")
    p.add_argument("--camera",choices=["pi_cam3","oak_d"],default="pi_cam3")
    p.add_argument("--source",choices=["gazebo","v4l2","oak"])
    p.add_argument("--altitude",type=float,default=5.)
    p.add_argument("--matcher",choices=["original","verified"],default="original",help="Which map matcher to fly")
    p.add_argument("--known-pad-bootstrap",action="store_true",help="Use the surveyed origin only for initial vertical takeoff in SITL")
    args = p.parse_args()
    if args.address.startswith("serial://"):
        p.error("This arming mission is verified for SITL only. Use bin/localnav doctor/barometer/shadow for hardware validation.")
    if not 3 <= args.altitude <= 7:
        p.error("20 m map milestone supports 3..7 m altitude")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
