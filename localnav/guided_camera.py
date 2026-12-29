"""Optional recorder and local HUD playback for the X500 lab."""

import asyncio
import csv
import json
import shutil
import signal
import time

from .x500_preflight import stream_timing


class GuidedCamera:
    def __init__(self, folder, focus=None):
        self.file = folder / "onboard.mp4"
        self.log = folder / "camera.log"
        self.focus = focus
        self.process = None
        self.started = None

    async def start(self):
        recorder = shutil.which("rpicam-vid")
        if not recorder:
            raise RuntimeError("rpicam-vid is unavailable. Use the camera tools first or turn off recording.")
        if shutil.disk_usage(self.file.parent).free < 100_000_000:
            raise RuntimeError("Free at least 100 MB on the Pi before recording.")
        args = ["nice", "-n", "10", recorder, "--nopreview", "--codec", "libav", "--libav-format", "mp4",
                "--width", "640", "--height", "480", "--framerate", "15", "--bitrate", "1200000",
                "--timeout", "180000", "--verbose", "2", "--output", str(self.file)]
        if self.focus is not None:
            args += ["--autofocus-mode", "manual", "--lens-position", str(self.focus)]
        else:
            args += ["--autofocus-mode", "auto"]
        with self.log.open("wb") as log:
            self.process = await asyncio.create_subprocess_exec(
                *args, stdin=asyncio.subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        deadline = time.monotonic() + 8
        tail = b""
        with self.log.open("rb") as log:
            while time.monotonic() < deadline and self.process.returncode is None:
                chunk = tail + log.read(64 * 1024)
                if b"Viewfinder frame 0\n" in chunk:
                    self.started = time.monotonic()
                    return
                tail = chunk[-40:]
                await asyncio.sleep(0.08)
        raise RuntimeError("The camera did not confirm its first frame. Check camera.log or turn off recording.")

    async def close(self):
        if self.process is None:
            return None
        was_running = self.process.returncode is None
        if was_running:
            try:
                self.process.send_signal(signal.SIGINT)
                await asyncio.wait_for(self.process.wait(), timeout=5)
            except ProcessLookupError:
                await self.process.wait()
            except asyncio.TimeoutError:
                try:
                    self.process.kill()
                except ProcessLookupError:
                    pass
                await self.process.wait()
        return {"returncode": self.process.returncode, "running_at_stop": was_running,
                "video_saved": self.process.returncode == 0 and self.file.is_file() and self.file.stat().st_size > 1024}


async def measure_link(link, check):
    arrivals = set()
    tick_lag = 0.0
    started = time.monotonic()
    for index in range(61):
        target = started + index * 0.05
        await asyncio.sleep(max(0, target - time.monotonic()))
        tick_lag = max(tick_lag, time.monotonic() - target)
        check()
        stamp, _ = link.latest.get("ATTITUDE", (0, None))
        if stamp >= started:
            arrivals.add(round(stamp * 1e9))
    return {**stream_timing(sorted(arrivals)), "max_scheduler_lag_ms": round(tick_lag * 1000, 1)}


def load_ok(timing, baseline):
    return (timing["messages"] >= 16 and timing["received_hz"] is not None and timing["received_hz"] >= 5
            and timing["max_gap_ms"] <= max(300, (baseline["max_gap_ms"] or 0) * 1.5)
            and timing["max_scheduler_lag_ms"] <= 100)


def write_hud(folder, alignment):
    keys = ("seconds", "mode", "armed", "height_m", "ground_speed_m_s", "climb_m_s", "roll_deg", "pitch_deg",
            "yaw_deg", "gps_fix", "satellites", "cross_track_m", "leg", "phase")
    telemetry = folder / "trajectory.csv"
    if telemetry.is_file():
        with telemetry.open(newline="", encoding="utf-8") as stream:
            rows = [[row[key] for key in keys] for row in csv.DictReader(stream)]
    else:
        rows = []
    data = json.dumps({"rows": rows, "alignment": alignment}, allow_nan=False).replace("<", "\\u003c")
    (folder / "hud.html").write_text(HUD.replace("__REPLAY_DATA__", data), encoding="utf-8")


HUD = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>X500 Flight HUD</title>
<style>
body{background:#111820;color:#e8eff5;font:16px system-ui;margin:0}main{max-width:960px;margin:auto;padding:24px 16px}
h1{font-size:1.45rem;margin:0 0 12px}a{color:#89d9ff}.view{position:relative;background:#080d12;border-radius:8px;overflow:hidden}
video{width:100%;display:block}.overlay{position:absolute;top:0;left:0;right:0;bottom:44px;pointer-events:none;display:grid;place-items:center}
.reticle{color:#75fdc4;text-shadow:0 1px 3px #000;font-size:30px}.mode{position:absolute;top:12px;left:12px;background:#111820e5;border-radius:5px;padding:8px 12px}
.panel{display:flex;gap:10px;flex-wrap:wrap;margin-top:12px}.readout{padding:10px;background:#222e3a;border-radius:6px;min-width:78px}
.readout span{display:block;color:#adbecd;font-size:.82rem}.readout strong{font-variant-numeric:tabular-nums}
input{width:72px}p{line-height:1.45}
</style><main>
<h1>X500 onboard flight replay</h1>
<div class="view"><video id="video" controls playsinline preload="metadata" src="onboard.mp4"></video>
<div class="overlay"><div class="reticle" aria-hidden="true">+</div><div class="mode" id="mode">Telemetry unavailable</div></div></div>
<div class="panel">
<div class="readout"><span>Height</span><strong id="alt">—</strong></div>
<div class="readout"><span>Ground speed</span><strong id="speed">—</strong></div>
<div class="readout"><span>Climb</span><strong id="climb">—</strong></div>
<div class="readout"><span>Roll / pitch</span><strong id="attitude">—</strong></div>
<div class="readout"><span>Heading</span><strong id="heading">—</strong></div>
<div class="readout"><span>GPS</span><strong id="gps">—</strong></div>
<div class="readout"><span>Cross-track</span><strong id="drift">—</strong></div>
</div>
<p><label>Sync adjustment <input id="offset" type="number" step="0.1" value="0"> seconds</label>.
Video timing is approximate. Adjust against visible liftoff if needed.</p>
<p id="status"></p><p><a href="drift.html">Path and drift report</a> · <a href="onboard.mp4">Onboard MP4</a></p>
</main>
<script id="replay" type="application/json">__REPLAY_DATA__</script>
<script>
const data=JSON.parse(document.getElementById('replay').textContent), video=document.getElementById('video'),
offset=document.getElementById('offset'), rows=data.rows, labels={0:'STABILIZE',2:'ALTHOLD',3:'AUTO',4:'GUIDED',5:'LOITER',9:'LAND'};
const put=(id,text)=>document.getElementById(id).textContent=text;
const unit=(value,suffix,places=1)=>value!==undefined && value!=='' && Number.isFinite(+value)?(+value).toFixed(places)+suffix:'—';
function draw(){
  const clock=video.currentTime + (data.alignment ?? 0) + (+offset.value || 0);
  let left=0,right=rows.length;
  while(left<right){const mid=(left+right)>>1;if(+rows[mid][0]<=clock)left=mid+1;else right=mid;}
  const row=rows[left-1], sample=row && clock-+row[0]<=0.65 ? row : [];
  const [,mode,armed,alt,speed,climb,roll,pitch,yaw,fix,sats,drift,leg,phase]=sample;
  put('mode',mode ? (labels[mode]||mode)+' · '+(armed==='True'?'ARMED':'DISARMED')+(leg?' · LEG '+leg:phase?' · '+phase.toUpperCase():'') : 'Telemetry unavailable');
  put('alt',unit(alt,' m'));put('speed',unit(speed,' m/s'));put('climb',unit(climb,' m/s'));
  put('heading',unit(yaw,'°',0));put('attitude',roll?unit(roll,'°',0)+' / '+unit(pitch,'°',0):'—');
  put('gps',fix?fix+' fix / '+(sats||'—')+' sat':'—');put('drift',unit(drift,' m',2));
}
for(const name of ['timeupdate','loadeddata','seeked'])video.addEventListener(name,draw);
video.addEventListener('error',()=>put('status','The video could not be played. Keep the MP4 next to this HTML file.'));
offset.addEventListener('input',draw);draw();
</script></html>"""
