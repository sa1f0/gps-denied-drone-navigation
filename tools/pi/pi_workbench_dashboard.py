"""Serve the Pi benchmark and training status on this PC's loopback interface."""

import os
import argparse
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shlex
import subprocess
import threading
import time
from urllib.request import urlopen
import webbrowser


ROOT = Path(__file__).resolve().parents[2]
PAGE = Path(__file__).with_suffix('.html')
DEFAULT_RUN = 'pi_workbench_20261129'


def load(path):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return None


class Monitor:
    def __init__(self, args):
        self.args = args
        self.folder = args.folder
        self.snapshot = self.folder/'pi_status.json'
        self.pi = load(self.snapshot)
        self.connection = 'Saved results' if self.pi else 'Connecting'
        self.cached = self.pi is not None

    def refresh(self):
        command = f'cat -- {shlex.quote(self.args.remote_status)}'
        argv = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=4']
        if self.args.key.is_file():
            argv += ['-i', str(self.args.key)]
        argv += [self.args.target, command]
        while True:
            try:
                result = subprocess.run(argv, capture_output=True, text=True, timeout=7, check=True,
                                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                self.pi = json.loads(result.stdout)
                self.connection = 'Pi online'
                self.cached = False
                target = self.folder/'pi_status.partial'
                target.write_text(json.dumps(self.pi, indent=2)+'\n', encoding='utf-8')
                target.replace(self.snapshot)
            except (subprocess.SubprocessError, OSError, ValueError):
                self.connection = 'Pi offline · saved results' if self.pi else 'Pi unavailable'
                self.cached = self.pi is not None
            time.sleep(15)

    def response(self):
        comparison = load(self.folder/'model_eval/comparison.json')
        if comparison:
            for model in ('resnet50', 'compact'):
                for dataset in ('field', 'hk'):
                    comparison[model][dataset].pop('rows', None)
        return dict(connection=self.connection, cached=self.cached, pi=self.pi,
                    model=load(self.folder/'compact_model/status.json'), comparison=comparison,
                    follow_up=load(self.folder/'integration_checks.json'),
                    report=(self.folder/'REPORT.html').is_file(),
                    plot=(self.folder/'thermal_profile.png').is_file())


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, monitor, **kwargs):
        self.monitor = monitor
        super().__init__(*args, **kwargs)

    def do_GET(self):
        if self.path == '/':
            self.reply(PAGE.read_bytes(), 'text/html; charset=utf-8')
        elif self.path == '/api/status':
            body = json.dumps(self.monitor.response(), allow_nan=False).encode('utf-8')
            self.reply(body, 'application/json; charset=utf-8')
        elif self.path == '/report' and (self.monitor.folder/'REPORT.html').is_file():
            self.reply((self.monitor.folder/'REPORT.html').read_bytes(), 'text/html; charset=utf-8')
        elif self.path in ('/thermal', '/thermal_profile.png') and (self.monitor.folder/'thermal_profile.png').is_file():
            self.reply((self.monitor.folder/'thermal_profile.png').read_bytes(), 'image/png')
        else:
            self.send_error(404)

    def reply(self, body, mime):
        self.send_response(200)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *_):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=ROOT/'output/real_flights'/DEFAULT_RUN)
    parser.add_argument('--target', default=os.environ.get('X500_PI', 'pi@raspberrypi.local'))
    parser.add_argument('--key', type=Path, default=Path(os.environ.get('X500_PI_KEY', Path.home()/'.ssh/x500_pi')))
    parser.add_argument('--remote-status', default=f'geolocalization-dev/output/{DEFAULT_RUN}/overnight/status.json')
    parser.add_argument('--port', type=int, default=8796)
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args()
    if args.target.startswith('-'):
        parser.error('Use a user@host SSH target.')
    args.folder.mkdir(parents=True, exist_ok=True)
    monitor = Monitor(args)
    url = f'http://127.0.0.1:{args.port}/'
    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), partial(Handler, monitor=monitor))
    except OSError:
        if args.open:
            with urlopen(url+'api/status', timeout=2) as response:
                if 'connection' in json.load(response):
                    webbrowser.open(url)
                    return
        raise
    threading.Thread(target=monitor.refresh, daemon=True).start()
    if args.open:
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
    with server:
        server.serve_forever()


if __name__ == '__main__':
    main()
