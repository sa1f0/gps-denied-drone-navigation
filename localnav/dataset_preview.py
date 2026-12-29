"""Localhost-only, read-only preview. Use an SSH tunnel from the laptop."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

PAGE = br'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Camera + FC recorder</title><style>
body{font:16px/1.5 system-ui;background:#101923;color:#e5edf4;margin:0;padding:20px}
h1{font-size:24px}main{display:grid;grid-template-columns:minmax(300px,2fr) minmax(280px,1fr);gap:20px}
section{background:#1b2936;padding:16px;border-radius:10px}img{width:100%;min-height:180px;object-fit:contain}
pre{white-space:pre-wrap;overflow-wrap:anywhere}small{color:#bccbd9}.warn{color:#ffd38a}
@media(max-width:800px){main{display:block}section{margin-bottom:15px}}</style>
<h1>Camera + flight-controller recorder</h1><p class="warn">Observation only. FC pose may use Here3 GPS. Frame attachments use host receipt times, not verified exposure/IMU synchronization.</p>
<main><section><img id="image" alt="Waiting for a camera frame; telemetry-only sessions have no image"><p id="camera"></p><p id="status"></p></section>
<section><h2>Live measurements</h2><pre id="numbers">Connecting...</pre><small>Angles: degrees. Heights: metres. Local position: NED at the FC origin, not the visual-map origin.</small></section></main>
<details><summary>Message ages, health and recording details</summary><pre id="details"></pre></details>
<script>
const show=(x)=>x==null?'unavailable':JSON.stringify(x,null,2);
async function update(){try{const r=await fetch('/state',{cache:'no-store'});if(!r.ok)throw Error(r.status);const s=await r.json();
document.getElementById('status').textContent=s.status+' | Saved frames: '+s.frames_saved+' | '+s.mode;
const age=s.camera_age_ms,m=s.camera_metadata||{};document.getElementById('camera').textContent=age==null?'No camera frame yet':('Last image age: '+Math.round(age)+' ms'+(age>1000?' - STALE':'')+' | Exposure: '+(m.ExposureTime==null?'unknown':(m.ExposureTime/1000).toFixed(2)+' ms')+' | Lens position: '+(m.LensPosition==null?'unknown':m.LensPosition));
const d=s.derived||{};document.getElementById('numbers').textContent='Attitude\n'+show(d.attitude_deg)+'\n\nFC local NED\n'+show(d.local_ned)+'\n\nFC height up\n'+show(d.ekf_height_up_m)+'\n\nFC relative altitude\n'+show(d.fc_relative_altitude_m)+'\n\nPressure-relative heights\n'+show(d.barometers)+'\n\nRangefinders (slant distance)\n'+show(d.ranges);
document.getElementById('details').textContent=JSON.stringify(s,null,2);
}catch(e){document.getElementById('status').textContent='Preview disconnected: '+e.message}}
setInterval(update,1000);update();setInterval(()=>{document.getElementById('image').src='/frame.jpg?t='+Date.now()},500);
</script>'''


class Preview:
    def __init__(self, port):
        self.lock = threading.Lock()
        self.state = {}
        self.jpeg = None
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                path = self.path.split('?', 1)[0]
                with owner.lock:
                    if path == '/':
                        body, mime, status = PAGE, 'text/html; charset=utf-8', 200
                    elif path == '/state':
                        body, mime, status = json.dumps(owner.state, allow_nan=False).encode(), 'application/json', 200
                    elif path == '/frame.jpg' and owner.jpeg:
                        body, mime, status = owner.jpeg, 'image/jpeg', 200
                    else:
                        body, mime, status = b'Not available', 'text/plain', 404
                self.send_response(status)
                self.send_header('Content-Type', mime)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
        self.port = self.server.server_port
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def update(self, state, jpeg=None):
        with self.lock:
            self.state = state
            if jpeg is not None:
                self.jpeg = jpeg

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
