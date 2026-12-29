"""Temporary shared-folder command runner for this development session.

Run inside the already-open Linux VM; stop with Ctrl+C when development ends.
No network listener, passwords, or permanent service is installed.
"""
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    root = Path(__file__).resolve().parents[2]
    queue = root / "output" / "vm_bridge"
    queue.mkdir(parents=True, exist_ok=True)
    print(f"VM command bridge ready: {queue}", flush=True)
    ready = queue / "ready.json"
    next_ready = 0
    try:
        while True:
            if time.monotonic() >= next_ready:
                partial = ready.with_suffix(".tmp")
                partial.write_text(json.dumps({"pid": os.getpid(), "cwd": str(root)}))
                partial.replace(ready)
                next_ready = time.monotonic() + 3
            for request in sorted(queue.glob("*.request.json")):
                result = request.with_name(request.name.replace(".request.json", ".result.json"))
                if result.exists():
                    continue
                task = json.loads(request.read_text())
                log = result.with_suffix(".log")
                started = time.time()
                print(f"Running {request.stem}", flush=True)
                with log.open("w") as stream:
                    try:
                        child = subprocess.run(task["argv"], cwd=task.get("cwd", str(root)),
                                               stdout=stream, stderr=subprocess.STDOUT,
                                               timeout=task.get("timeout", 1800),
                                               env={**os.environ, **task.get("env", {})})
                        code = child.returncode
                    except Exception as exc:
                        stream.write(repr(exc))
                        code = -1
                temporary = result.with_suffix(".tmp")
                temporary.write_text(json.dumps({"returncode": code, "seconds": time.time()-started,
                                                  "log": str(log)}))
                temporary.replace(result)
            time.sleep(0.25)
    finally:
        (queue / "ready.json").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
