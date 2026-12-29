"""Read-only lab environment inventory; no flight-controller connection."""
import argparse
from datetime import datetime,timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def command(args):
    executable=shutil.which(args[0])
    if not executable:return {'available':False}
    try:
        r=subprocess.run([executable,*args[1:]],capture_output=True,text=True,timeout=10)
        return dict(available=True,returncode=r.returncode,stdout=r.stdout[-12000:],stderr=r.stderr[-4000:])
    except (OSError,subprocess.TimeoutExpired) as error:return dict(available=True,error=str(error))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    versions={}
    for name in ('numpy','opencv-python','onnxruntime','mavsdk','picamera2'):
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.output.exists():p.error('Inventory file already exists; choose a new output name')
    usage=shutil.disk_usage(a.output.parent)
    data=dict(created_utc=datetime.now(timezone.utc).isoformat(),system=platform.system(),release=platform.release(),
        architecture=platform.machine(),python=sys.version,package_versions=versions,
        disk_bytes=dict(total=usage.total,free=usage.free),flight_controller_connected_by_this_tool=False,
        diagnostics={name:command(args) for name,args in {
            'camera_list':['rpicam-hello','--list-cameras'],'temperature':['vcgencmd','measure_temp'],
            'throttling_flags':['vcgencmd','get_throttled']}.items()})
    a.output.write_text(json.dumps(data,indent=2));print('Inventory saved to',a.output)


if __name__=='__main__':main()
