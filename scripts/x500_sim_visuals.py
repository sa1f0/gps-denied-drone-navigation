"""Collect actual Gazebo RGB streams for a standalone visual replay."""

import asyncio
import json
import math
import time

import cv2
import numpy as np

from localnav.camera import Camera


class GazeboViews:
    def __init__(self, folder, link):
        self.folder = folder
        self.frames = folder / "views"
        self.frames.mkdir()
        self.link = link
        profile = {"source": "gazebo", "width": 640, "height": 480}
        self.down = Camera({**profile, "topic": "/localnav/camera"})
        try:
            self.side = Camera({**profile, "topic": "/localnav/observer"})
        except Exception:
            self.down.close()
            raise
        self.rows = []
        self.start = time.monotonic()

    async def record(self):
        previous = None
        while True:
            side, down = self.side.read_latest(), self.down.read_latest()
            if side and down and (side.sequence, down.sequence) != previous:
                previous = (side.sequence, down.sequence)
                self.save(side.image, down.image)
            await asyncio.sleep(0.5)

    def save(self, side, down):
        truth = self.link.fresh("SIM_STATE", 1.0) or {}
        heartbeat = self.link.fresh("HEARTBEAT", 3.2) or {}
        state = self.link.fresh("EXTENDED_SYS_STATE", 1.5) or {}
        roll, pitch = [math.degrees(truth[axis]) if truth.get(axis) is not None and math.isfinite(truth[axis])
                       else None for axis in ("roll", "pitch")]
        body = np.hstack((side, down))
        header = np.zeros((40, body.shape[1], 3), dtype=np.uint8)
        cv2.putText(header, "Ground camera", (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 1, cv2.LINE_AA)
        cv2.putText(header, "Onboard downward camera", (654, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 245), 1, cv2.LINE_AA)
        frame = np.vstack((header, body))
        filename = f"{len(self.rows):04d}.jpg"
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return
        data = encoded.tobytes()
        (self.frames / filename).write_bytes(data)
        partial = self.folder / "latest.jpg.tmp"
        partial.write_bytes(data)
        partial.replace(self.folder / "latest.jpg")
        self.rows.append({"file": filename, "seconds": round(time.monotonic() - self.start, 2),
                          "roll": roll, "pitch": pitch, "mode": heartbeat.get("custom_mode"),
                          "in_air": state.get("landed_state") == 2,
                          "armed": bool(heartbeat.get("base_mode", 0) & 128)})

    def close(self):
        self.down.close()
        self.side.close()
        if not self.rows:
            return None
        timing = [row for row in self.rows if row["in_air"] and row["roll"] is not None and row["pitch"] is not None]
        max_tilt = max((max(abs(row["roll"]), abs(row["pitch"])) for row in timing), default=None)
        (self.folder / "replay.html").write_text(REPLAY.replace("__FRAMES__", json.dumps(self.rows, allow_nan=False)),
                                                 encoding="utf-8")
        return {"frames": len(self.rows), "peak_abs_roll_or_pitch_in_air_deg": max_tilt,
                "in_air_attitude_samples": len(timing), "replay": "replay.html"}


REPLAY = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>X500 Gazebo replay</title><style>
body{max-width:1150px;margin:20px auto;padding:0 14px;background:#141c25;color:#eef4f8;font:16px system-ui}
img{width:100%;background:#090d13;display:block;margin:14px 0;border-radius:6px}
input{width:min(65vw,680px)}button{padding:7px 13px}a{color:#a9dfff}
</style><h1>Gazebo camera replay</h1><img alt="Rendered Gazebo ground and onboard camera views" id="frame">
<button id="play">Play</button> <input type="range" min="0" value="0" id="seek" aria-label="Replay frame">
<p id="status"></p><p><a id="image">Open full-size frame</a> · <a href="result.json">Run results</a></p>
<script>
const frames=__FRAMES__, seek=document.getElementById('seek'), img=document.getElementById('frame'),
play=document.getElementById('play'), modes={4:'GUIDED',5:'LOITER',9:'LAND'};
let timer;
seek.max=frames.length-1;
const armedAt=frames.findIndex(f=>f.armed);
seek.value=Math.max(0,armedAt-6);
function draw(){
  const f=frames[+seek.value], url='views/'+f.file;
  img.src=url; document.getElementById('image').href=url;
  const angle=v=>v==null?'—':v.toFixed(1)+'°';
  document.getElementById('status').textContent=f.seconds.toFixed(1)+' s · '+(modes[f.mode]??'Waiting')+
    ' · '+(f.armed?'Armed':'Disarmed')+' · Gazebo true roll '+angle(f.roll)+' · pitch '+angle(f.pitch);
}
function stop(){clearInterval(timer);timer=null;play.textContent='Play';}
play.onclick=()=>{if(timer){stop();return;}if(+seek.value>=+seek.max){seek.value=0;draw();}
  play.textContent='Pause';timer=setInterval(()=>{if(+seek.value>=+seek.max){stop();return;}
  seek.value=+seek.value+1;draw();},500);};
seek.oninput=draw;draw();
</script></html>"""
