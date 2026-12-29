"""Launch only this project's two simulator processes in the existing VM."""
import json
import os
from pathlib import Path
import subprocess


def main():
    root = Path(__file__).resolve().parents[2]
    os.chdir(root)
    output = root / "output"
    output.mkdir(exist_ok=True)
    for asset in (Path.home()/"ardupilot/build/sitl/bin/arducopter",
                  Path.home()/"ardupilot_gazebo/build/libArduPilotPlugin.so"):
        if not asset.is_file():
            raise FileNotFoundError(asset)
    children = {}
    for name, script, args in (("gazebo","scripts/start_gazebo.sh",["-s"]),
                                ("arducopter","scripts/start_sitl.sh",[])):
        with (output / (name+".log")).open("w") as log:
            child = subprocess.Popen(["bash",script,*args],stdout=log,stderr=subprocess.STDOUT,
                                     start_new_session=True)
        children[name] = child.pid
    (output / "simulator_pids.json").write_text(json.dumps(children))
    with (output / "truth_recorder.log").open("w") as log:
        truth = subprocess.Popen(["python3","tools/sim/vm_truth_recorder.py"],stdout=log,stderr=subprocess.STDOUT,
                                 start_new_session=True)
    children["truth_recorder"] = truth.pid
    (output / "simulator_pids.json").write_text(json.dumps(children))
    print(children)


if __name__ == "__main__":
    main()
