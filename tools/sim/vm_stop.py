"""Stop only simulator processes recorded by this project's launcher."""
import json
import os
from pathlib import Path
import signal
import time


def main():
    path = Path("output/simulator_pids.json")
    if not path.exists():
        return
    stopped = []
    for name,pid in json.loads(path.read_text()).items():
        try:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0",b" ").decode()
            if ("local_test_zone.sdf" not in command and "config/ekf3_external_nav.parm" not in command
                    and "tools/sim/vm_truth_recorder.py" not in command):
                print("PID no longer belongs to this simulation:",name,pid)
                continue
            os.killpg(os.getpgid(pid),signal.SIGTERM)
            stopped.append(pid)
            print("Stopped",name,pid)
        except (ProcessLookupError,FileNotFoundError):
            pass
    end = time.monotonic()+5
    while time.monotonic()<end and any(Path(f"/proc/{pid}/cmdline").exists() and
            Path(f"/proc/{pid}/cmdline").read_bytes() for pid in stopped):
        time.sleep(.1)
    for pid in stopped:
        try:
            if Path(f"/proc/{pid}/cmdline").read_bytes():
                os.killpg(os.getpgid(pid),signal.SIGKILL)
        except (FileNotFoundError,ProcessLookupError):
            pass
    time.sleep(.2)


if __name__ == "__main__":
    main()
