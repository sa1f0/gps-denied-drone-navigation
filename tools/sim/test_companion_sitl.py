"""Isolated diagnostic integration test; does not touch the active Gazebo vehicle."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[2]
    work = root/"output/companion_sitl_test"
    work.mkdir(parents=True,exist_ok=True)
    env = {**os.environ,"PYTHONPATH":str(root)}
    binary = Path.home()/"ardupilot/build/sitl/bin/arducopter"
    with (work/"sitl.log").open("w") as log:
        child = subprocess.Popen([str(binary),"--model","quad","--speedup","1","-I1",
            "--serial0=udpclient:127.0.0.1:14556","--home=-35.363262,149.165237,584,0",
            "--defaults",str(Path.home()/"ardupilot/Tools/autotest/default_params/copter.parm")],
            cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        for command,extra in (("doctor",[]),("barometer",["--warmup","0"])):
            subprocess.run([sys.executable,"-m","localnav.companion",command,
                "--address","udpin://0.0.0.0:14556","--server-port","50053","--seconds","3",*extra],
                cwd=root,env=env,check=True,timeout=120)
        print("Companion diagnostic integration passed; isolated vehicle never armed",flush=True)
    finally:
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL)
                child.wait()


if __name__ == "__main__":
    main()
