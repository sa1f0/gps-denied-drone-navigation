"""Start the local labeler in the background and open it in the default browser."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

ROOT=Path(__file__).resolve().parents[2]


def health(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/grid-labeler/health",timeout=.5) as r:
            value=json.load(r)
            if value.get("service")=="grid-labeler" and value.get("version",0)>=3 and Path(value.get("root","")).resolve()==ROOT:
                return value
    except (OSError,ValueError):pass
    return None


def open_labeler(no_browser=False,task='reference'):
    for port in range(8766,8776):
        status=health(port)
        if status:
            break
        with socket.socket() as probe:
            try:probe.bind(("127.0.0.1",port))
            except OSError:continue
        flags=0
        if os.name=="nt":
            flags=subprocess.CREATE_NO_WINDOW|subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP
        log=ROOT/"output/grid_20261105/label_server.log"
        log.parent.mkdir(parents=True,exist_ok=True)
        command=[sys.executable,str(ROOT/"tools/grid/serve_grid_review.py"),"--port",str(port)]
        with log.open("ab") as output:
            options=dict(cwd=str(ROOT),stdin=subprocess.DEVNULL,stdout=output,stderr=output,close_fds=True)
            try:
                subprocess.Popen(command,creationflags=flags|(subprocess.CREATE_BREAKAWAY_FROM_JOB if os.name=="nt" else 0),**options)
            except OSError:
                subprocess.Popen(command,creationflags=flags,**options)
        for _ in range(60):
            status=health(port)
            if status:break
            time.sleep(.15)
        if status:break
    else:raise RuntimeError("No free local port for the labeling page")
    if not status:raise RuntimeError(f"Could not start the labeler. Details: {log}")
    if not status["ready"]:raise RuntimeError(f"Some extracted assets are missing: {status}")
    canonical=f"http://127.0.0.1:{port}/label"
    url=f"http://127.0.0.1:{port}/experiments/grid_20261105/labeler.html?task=xy" if task=='xy' else canonical
    (ROOT/"experiments/grid_20261105/label_server.json").write_text(json.dumps(dict(url=canonical,version=3)),encoding="utf-8")
    if not no_browser:
        if not webbrowser.open(url,new=2):raise RuntimeError(f"The server is ready. Open {url}")
    return dict(url=url,frames=status["frame_count"],references=status["reference_count"],browser_requested=not no_browser)


def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--no-browser",action="store_true");q.add_argument('--task',choices=('reference','xy'),default='reference')
    a=q.parse_args()
    try:print(json.dumps(open_labeler(a.no_browser,task=a.task),indent=2));return 0
    except (OSError,RuntimeError) as e:print(str(e),file=sys.stderr);return 1


if __name__=="__main__":raise SystemExit(main())
