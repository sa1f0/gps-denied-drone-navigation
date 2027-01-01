"""ArduPilot messages through MAVSDK MavlinkDirect only."""
import asyncio
import json
import math
import time


def odometry_fields(north, east, down, attitude, sigma, timestamp, reset=0, quality=90):
    roll, pitch, yaw = attitude
    cr,sr,cp,sp,cy,sy = math.cos(roll/2),math.sin(roll/2),math.cos(pitch/2),math.sin(pitch/2),math.cos(yaw/2),math.sin(yaw/2)
    q = [cr*cp*cy+sr*sp*sy, sr*cp*cy-cr*sp*sy, cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy]
    covariance = [0.]*21
    for index in (0,6,11):
        covariance[index] = sigma*sigma
    for index in (15,18,20):
        covariance[index] = math.radians(10)**2
    return {"time_usec": int(timestamp*1e6), "frame_id":20, "child_frame_id":12,
            "x":float(north), "y":float(east), "z":float(down), "q":q,
            "vx":0.,"vy":0.,"vz":0.,"rollspeed":0.,"pitchspeed":0.,"yawspeed":0.,
            "pose_covariance":covariance, "velocity_covariance":[0.]*21,
            "reset_counter":reset%256,"estimator_type":2,"quality":quality}


def position_target(north,east,down,yaw=None):
    if not all(math.isfinite(x) for x in (north,east,down)):
        raise ValueError("Nonfinite waypoint")
    return {"time_boot_ms":0,"target_system":1,"target_component":1,"coordinate_frame":1,
            "type_mask":3576 if yaw is None else 2552,"x":north,"y":east,"z":down,"vx":0.,"vy":0.,"vz":0.,
            "afx":0.,"afy":0.,"afz":0.,"yaw":0. if yaw is None else yaw,"yaw_rate":0.}


class Link:
    def __init__(self,system_id=1,component_id=1,server_port=50051,message_callback=None):
        self.system_id = system_id
        self.component_id = component_id
        self.server_port = server_port
        self.system = None
        self.latest = {}
        self.command_lock = asyncio.Lock()
        self.pending = {}
        self.reader = None
        self.status_text = []
        self.parameters = {}
        self.message_callback = message_callback

    async def connect(self, address, request_streams=True):
        from mavsdk import System
        self.system = System(port=self.server_port,sysid=245,compid=191)
        await asyncio.wait_for(self.system.connect(system_address=address),30)
        async def connected():
            async for state in self.system.core.connection_state():
                if state.is_connected:
                    return
        await asyncio.wait_for(connected(),30)
        self.reader = asyncio.create_task(self._read())
        # Request fresh telemetry. Configure the physical serial port for MAVLink 2.
        for message_id in ((0,1,30,29,32,49,193) if request_streams else ()):
            try:
                await self.command(511,[message_id,100000,0,0,0,0,0])
            except RuntimeError as exc:
                print("Message interval request:",exc,flush=True)

    async def _read(self):
        async for message in self.system.mavlink_direct.message(""):
            if message.system_id != self.system_id or message.component_id != self.component_id:
                continue
            fields = json.loads(message.fields_json)
            received_ns = time.monotonic_ns()
            self.latest[message.message_name] = (received_ns/1e9, fields)
            if self.message_callback:
                self.message_callback(message.message_name, fields, received_ns)
            if message.message_name == "COMMAND_ACK":
                if fields.get("target_system", 0) not in (0, 245) or fields.get("target_component", 0) not in (0, 191):
                    continue
                future = self.pending.get(int(fields["command"]))
                if future and not future.done() and int(fields["result"]) != 5:
                    future.set_result(int(fields["result"]))
            elif message.message_name == "STATUSTEXT":
                self.status_text.append(fields.get("text"))
                print("AP:",fields.get("text"),flush=True)

    async def send(self,name,fields):
        from mavsdk.mavlink_direct import MavlinkMessage
        await self.system.mavlink_direct.send_message(MavlinkMessage(
            name,245,191,self.system_id,self.component_id,json.dumps(fields,allow_nan=False)))

    async def command(self,command,params=None,timeout=8.,integer=None):
        params = params or [0.]*7
        async with self.command_lock:
            future = asyncio.get_running_loop().create_future()
            self.pending[command] = future
            try:
                fields = {"target_system":self.system_id,"target_component":self.component_id,"command":command,
                          **{f"param{i+1}":v for i,v in enumerate(params[:4] if integer else params)}}
                if integer:
                    fields.update(integer)
                else:
                    fields["confirmation"] = 0
                await self.send("COMMAND_INT" if integer else "COMMAND_LONG",fields)
                result = await asyncio.wait_for(future,timeout)
                if result != 0:
                    await asyncio.sleep(.4)  # allow accompanying prearm failure text to arrive
                    raise RuntimeError(f"Command {command} rejected: MAV_RESULT {result}")
            finally:
                self.pending.pop(command,None)

    def fresh(self,name,age=.5):
        item = self.latest.get(name)
        return item[1] if item and time.monotonic()-item[0] < age else None

    async def origin(self,spec):
        await self.send("SET_GPS_GLOBAL_ORIGIN",{"target_system":self.system_id,
            "latitude":int(spec["latitude_deg"]*1e7),"longitude":int(spec["longitude_deg"]*1e7),
            "altitude":int(spec["altitude_m"]*1000),"time_usec":int(time.monotonic()*1e6)})

    async def home(self,spec):
        # Explicit absolute frame avoids COMMAND_LONG conversion to a relative
        # altitude frame, which cannot initialize an as-yet unset home.
        await self.command(179,integer={"frame":0,"current":0,"autocontinue":0,
            "x":int(spec["latitude_deg"]*1e7),"y":int(spec["longitude_deg"]*1e7),
            "z":spec["altitude_m"]})

    async def verify_parameters(self):
        critical = {"AHRS_EKF_TYPE":3,"EK3_ENABLE":1,"EK2_ENABLE":0,"EK3_SRC1_POSXY":6,
            "EK3_SRC1_VELXY":0,"EK3_SRC1_POSZ":1,"EK3_SRC1_VELZ":0,"EK3_SRC1_YAW":1,"VISO_TYPE":3}
        for name, expected in critical.items():
            actual = await self.system.param.get_param_int(name)
            self.parameters[name] = actual
            if actual != expected:
                raise RuntimeError(f"{name}={actual}; restart SITL with {name}={expected}")
        for modern, legacy in (("GPS1_TYPE","GPS_TYPE"),("GPS2_TYPE","GPS_TYPE2")):
            try:
                value = await self.system.param.get_param_int(modern)
                self.parameters[modern] = value
            except Exception:
                value = await self.system.param.get_param_int(legacy)
                self.parameters[legacy] = value
            if value != 0:
                raise RuntimeError("GPS must be disabled before this GNSS-denied run")

    def close(self):
        if self.reader:
            self.reader.cancel()
        if self.system:
            self.system._stop_mavsdk_server()
