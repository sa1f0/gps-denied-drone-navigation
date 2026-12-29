"""Remove only this project's abandoned companion-server processes after a timeout."""
import os
from pathlib import Path
import signal


def main():
    for path in Path("/proc").iterdir():
        if not path.name.isdigit():
            continue
        try:
            args = (path / "cmdline").read_bytes().split(b"\0")
            if not args or b"mavsdk_server" not in args[0]:
                continue
            def option(name):
                return args[args.index(name)+1] if name in args else None
            if option(b"--sysid")==b"245" and option(b"--compid")==b"191" and any(
                    b"127.0.0.1:5760" in arg or b"0.0.0.0:14555" in arg for arg in args):
                os.kill(int(path.name),signal.SIGTERM)
                print("Stopped abandoned localnav MAVSDK server",path.name)
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            pass


if __name__ == "__main__":
    main()
