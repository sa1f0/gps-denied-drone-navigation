"""Companion diagnostics and shadow vision. These commands never arm or guide."""
import argparse
import asyncio
import csv
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import time
import cv2
import numpy as np
from .mavlink import Link


PARAMETERS = ("AHRS_EKF_TYPE","EK3_ENABLE","EK2_ENABLE","EK3_SRC1_POSXY","EK3_SRC1_VELXY",
    "EK3_SRC1_POSZ","EK3_SRC1_VELZ","EK3_SRC1_YAW","VISO_TYPE","GPS1_TYPE","GPS2_TYPE",
    "GPS_TYPE","GPS_TYPE2","ARMING_CHECK","ARMING_SKIPCHK","SERIAL0_PROTOCOL","SYSID_THISMAV")
PRESSURES = (("SCALED_PRESSURE",29),("SCALED_PRESSURE2",137),("SCALED_PRESSURE3",143))


def version_string(fields):
    value = fields.get("flight_sw_version")
    return None if value is None else f"{value>>24}.{(value>>16)&255}.{(value>>8)&255} (type {value&255})"


def relative_height(pressure,reference):
    if not all(math.isfinite(x) and x>0 for x in (pressure,reference)):
        raise ValueError("Barometric pressure must be finite and positive")
    return 44330*(1-(pressure/reference)**.190295)


def profile_for(args):
    profile = json.loads(Path(args.profile).read_text()) if Path(args.profile).exists() else {}
    address = args.address or profile.get("address")
    if not address or "REPLACE" in address:
        raise ValueError("Specify --address serial:///dev/serial/by-id/YOUR_FC:115200")
    return profile,address


async def request_extra(link):
    for _,message_id in PRESSURES[1:]:
        try:
            await link.command(511,[message_id,100000,0,0,0,0,0],timeout=3)
        except (RuntimeError,asyncio.TimeoutError):
            pass  # A board may have only one barometer.
    try:
        await link.command(512,[148,0,0,0,0,0,0],timeout=3)
    except (RuntimeError,asyncio.TimeoutError):
        pass


async def doctor(link,directory,seconds):
    await request_extra(link)
    parameters = {}
    for name in PARAMETERS:
        try:
            parameters[name] = await asyncio.wait_for(link.system.param.get_param_int(name),3)
        except Exception:
            parameters[name] = None
    await asyncio.sleep(seconds)
    telemetry_age = {name:time.monotonic()-timestamp for name,(timestamp,_) in link.latest.items()}
    snapshot = {name:fields for name,(_,fields) in link.latest.items() if name in
        ("AUTOPILOT_VERSION","HEARTBEAT","SYS_STATUS","EKF_STATUS_REPORT","LOCAL_POSITION_NED",
         "GPS_GLOBAL_ORIGIN","HOME_POSITION",*[name for name,_ in PRESSURES])}
    result = {"utc":datetime.now(timezone.utc).isoformat(),"firmware":version_string(
        snapshot.get("AUTOPILOT_VERSION",{})),"parameters":parameters,"telemetry":snapshot,
        "status_text":link.status_text,"armed_by_this_tool":False,"navigation_injected":False}
    result["telemetry_age_s"] = {name:telemetry_age[name] for name in snapshot}
    health = snapshot.get("SYS_STATUS",{})
    result["barometer_reported_healthy"] = bool(health.get("onboard_control_sensors_health",0)&8)
    result["normal_prearm_reported_healthy"] = bool(health.get("onboard_control_sensors_health",0)&(1<<28))
    (directory/"doctor.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


async def barometer(link,directory,seconds,warmup):
    await request_extra(link)
    print(f"Keep the vehicle still; warming up for {warmup:g} seconds",flush=True)
    await asyncio.sleep(warmup)
    references,values,last_message = {},{},{}
    start = time.monotonic()
    path = directory/"barometer.csv"
    columns = ("elapsed_s","message","receive_monotonic_s","pressure_hpa","temperature_c",
               "relative_height_m","ekf_down_m","sensor_health","armed")
    with path.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        while time.monotonic()-start<seconds:
            now = time.monotonic()
            for name,_ in PRESSURES:
                item = link.latest.get(name)
                if not item or now-item[0]>.5 or last_message.get(name)==item[0]:
                    continue
                last_message[name] = item[0]
                pressure = float(item[1]["press_abs"])
                if not math.isfinite(pressure) or pressure<=0:
                    continue
                references.setdefault(name,pressure)
                height = relative_height(pressure,references[name])
                values.setdefault(name,[]).append(height)
                position = link.fresh("LOCAL_POSITION_NED") or {}
                health = link.fresh("SYS_STATUS") or {}
                heartbeat = link.fresh("HEARTBEAT",2) or {}
                writer.writerow({"elapsed_s":now-start,"message":name,"receive_monotonic_s":item[0],
                    "pressure_hpa":pressure,"temperature_c":None if item[1]["temperature"]==32767 else item[1]["temperature"]/100,
                    "relative_height_m":height,"ekf_down_m":position.get("z"),
                    "sensor_health":health.get("onboard_control_sensors_health"),
                    "armed":bool(heartbeat.get("base_mode",0)&128)})
            stream.flush()
            await asyncio.sleep(.05)
    if not values:
        raise RuntimeError("No fresh barometer data; inspect firmware, sensor and MAVLink transport")
    summary = {name:{"samples":len(rows),"range_m":float(np.ptp(rows)),
                    "stddev_m":float(np.std(rows)),"end_minus_start_m":rows[-1]-rows[0]}
               for name,rows in values.items()}
    summary["interpretation"] = "Not an automatic pass/fail. Compare stationary and measured-height trials separately."
    (directory/"barometer_summary.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)


async def shadow(link,profile,directory,seconds):
    from .runtime import VisionRuntime
    camera = json.loads(Path("config/cameras.json").read_text())[profile.get("camera_profile","pi_cam3")].copy()
    camera.update(profile.get("camera_overrides",{}))
    if camera["source"] == "gazebo":
        raise ValueError("Choose picamera2, oak, v4l2 or gstreamer in the companion profile")
    if not camera.get("calibration"):
        raise ValueError("Shadow geolocation requires measured intrinsics/distortion for this exact capture mode")
    lever = camera.get("lever_frd_m")
    if not isinstance(lever,list) or len(lever)!=3 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in lever):
        raise ValueError("Measure camera lever_frd_m relative to the flight-controller origin")
    heartbeat = link.fresh("HEARTBEAT",2)
    if not heartbeat or heartbeat.get("base_mode",0)&128:
        raise ValueError("Start shadow mode with the drone disarmed and still on its measured launch plane")
    launch_height = profile.get("launch_height_m")
    if not isinstance(launch_height,(int,float)) or not 0<launch_height<5:
        raise ValueError("Measure initial flight-controller height above the flat map plane and set launch_height_m")
    vision = VisionRuntime(link,camera,launch_height=launch_height,map_path=profile["map"],
        index_dir=profile["index"],drone_encoder=profile["drone_encoder"],output_dir=directory,publish=False,
        matcher=profile.get("matcher","original"))
    task = asyncio.create_task(vision.run())
    start = time.monotonic()
    last_sequence,last_saved = -1,0.
    frames = directory/"frames"
    frames.mkdir(exist_ok=True)
    try:
        with (directory/"telemetry.jsonl").open("w") as telemetry:
            while time.monotonic()-start<seconds:
                if task.done():
                    task.result()
                now = time.monotonic()
                telemetry.write(json.dumps({"time":now,"messages":{name:link.latest.get(name) for name in
                    ("ATTITUDE","SCALED_PRESSURE","LOCAL_POSITION_NED","HEARTBEAT","GLOBAL_POSITION_INT")}})+"\n")
                telemetry.flush()
                frame = vision.source.read_latest()
                if frame and frame.sequence!=last_sequence and now-last_saved>=1:
                    filename = f"{frame.sequence:08d}_{frame.received:.6f}.jpg"
                    cv2.imwrite(str(frames/filename),frame.image)
                    last_sequence,last_saved = frame.sequence,now
                await asyncio.sleep(.1)
    finally:
        task.cancel()
        await asyncio.gather(task,return_exceptions=True)
        count = vision.visual_count
        vision.close()
        (directory/"shadow_summary.json").write_text(json.dumps({"visual_measurements":count,
            "armed_by_this_tool":False,"navigation_injected":False,
            "timestamps":"host receipt times; not calibrated sensor exposure times"},indent=2))
    if not count:
        raise RuntimeError("No accepted visual positions. Recordings are preserved for diagnosis.")
    print(f"Recorded {count} visual positions without sending them to the flight controller",flush=True)


async def run(args):
    profile,address = profile_for(args)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    directory = Path(profile.get("output_dir","output/hardware"))/f"{stamp}_{args.command}"
    directory.mkdir(parents=True,exist_ok=True)
    (directory/"session.json").write_text(json.dumps({"profile":profile,"address":address,
        "command":args.command,"seconds":args.seconds,"warmup":getattr(args,"warmup",None)},indent=2))
    print("Recording to",directory,flush=True)
    link = Link(profile.get("system_id",1),profile.get("component_id",1),
                args.server_port or profile.get("server_port",50051))
    try:
        await link.connect(address)
        if args.command == "doctor":
            await doctor(link,directory,args.seconds)
        elif args.command == "barometer":
            await barometer(link,directory,args.seconds,args.warmup)
        else:
            await shadow(link,profile,directory,args.seconds)
    except Exception as exc:
        (directory/"error.json").write_text(json.dumps({"error":repr(exc),"status_text":link.status_text},indent=2))
        raise
    finally:
        link.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command",required=True)
    for name in ("doctor","barometer","shadow"):
        sub = commands.add_parser(name)
        sub.add_argument("--profile",default="config/companion.json")
        sub.add_argument("--address",help="MAVSDK connection URL; overrides profile")
        sub.add_argument("--server-port",type=int,help="Use another local gRPC port for an isolated test")
        sub.add_argument("--seconds",type=float,default=10 if name=="doctor" else 120)
        if name=="barometer":
            sub.add_argument("--warmup",type=float,default=60)
    args = p.parse_args()
    if not 1<=args.seconds<=3600 or getattr(args,"warmup",0)<0:
        p.error("Use 1..3600 seconds and a nonnegative warmup")
    try:
        asyncio.run(run(args))
    except (ValueError,RuntimeError,asyncio.TimeoutError) as exc:
        p.exit(1,f"{exc}\n")


if __name__ == "__main__":
    main()
