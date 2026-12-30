"""SSH transport for the Ground Station. The UI and remote worker share no terminal."""

import base64
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import stat
import time
from zipfile import ZipFile

import paramiko


RESULT_KIND = frozenset(("guided", "preflight", "datasets", "lab_focus", "lab_camera", "hardware", "maps"))
STAMP = re.compile(r"[0-9]{8}_[0-9]{6}_[0-9]{6}|[0-9]{8}T[0-9]{6}_[0-9]{6}Z_(?:doctor|barometer)")
SAFE_FILE = re.compile(r"[A-Za-z0-9_.-]{1,160}")


class TrustOnce(paramiko.MissingHostKeyPolicy):
    def __init__(self, ask):
        self.ask = ask

    def missing_host_key(self, client, hostname, key):
        fingerprint = base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip("=")
        if not self.ask(hostname, key.get_name(), f"SHA256:{fingerprint}"):
            raise paramiko.SSHException("The Pi host key was declined.")
        client.get_host_keys().add(hostname, key.get_name(), key)


class StationLink:
    def __init__(self, payload, state_dir, ask):
        self.client = None
        self.payload = payload
        self.state_dir = state_dir
        self.ask = ask
        self.root = self.staging = None

    def connect(self, host, username, project, key=None, password=None):
        if not re.fullmatch(r"[A-Za-z0-9_.:-]+", host) or not re.fullmatch(r"[a-zA-Z0-9_-]+", username):
            raise ValueError("Enter the Pi hostname or IP address and SSH username.")
        directory = PurePosixPath(project)
        if not project or directory.is_absolute() or ".." in directory.parts or project.startswith("~"):
            raise ValueError("Enter the Pi project folder relative to its home directory.")
        self.close()
        client = paramiko.SSHClient()
        system_hosts = Path.home() / ".ssh" / "known_hosts"
        app_hosts = self.state_dir / "known_hosts"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        for known in (system_hosts, app_hosts):
            if known.is_file():
                client.load_host_keys(str(known))
        client.set_missing_host_key_policy(TrustOnce(self.ask))
        try:
            client.connect(host, username=username, key_filename=key or None, password=password or None,
                           timeout=6, banner_timeout=8, auth_timeout=8, look_for_keys=not password,
                           allow_agent=not password)
            client.get_transport().set_keepalive(15)
            client.save_host_keys(str(app_hosts))
            with client.open_sftp() as sftp:
                home = PurePosixPath(sftp.normalize("."))
                root = home / directory
                python = root / ".venv/bin/python"
                try:
                    sftp.stat(str(python))
                except OSError as error:
                    raise RuntimeError(f"Pi runtime missing at {python}. Enter the existing project folder.") from error
                staging = self.deploy(sftp, home)
            self.root, self.staging, self.client = root, staging, client
        except Exception:
            client.close()
            raise

    @staticmethod
    def mkdir(sftp, path):
        try:
            sftp.mkdir(str(path))
        except OSError:
            if not stat.S_ISDIR(sftp.stat(str(path)).st_mode):
                raise

    def deploy(self, sftp, home):
        digest = hashlib.sha256(self.payload.read_bytes()).hexdigest()[:16]
        parent = home / ".x500-gcs"
        directory = parent / digest
        self.mkdir(sftp, parent)
        self.mkdir(sftp, directory)
        try:
            if sftp.stat(str(directory / ".ready")):
                return directory
        except OSError:
            pass
        with ZipFile(self.payload) as archive:
            for name in archive.namelist():
                path = PurePosixPath(name)
                if path.is_absolute() or ".." in path.parts or not 2 <= len(path.parts) <= 4:
                    raise RuntimeError("Invalid Pi archive entry.")
                for folder in reversed(path.parents[:-1]):
                    self.mkdir(sftp, directory / folder)
                destination = directory / path
                partial = str(destination) + ".tmp"
                with sftp.file(partial, "wb") as stream:
                    stream.write(archive.read(name))
                sftp.posix_rename(partial, str(destination))
        with sftp.file(str(directory / ".ready"), "w") as stream:
            stream.write(digest)
        return directory

    def command(self, arguments):
        command = " ".join(shlex.quote(str(arg)) for arg in
                           (self.root / ".venv/bin/python", "-u", self.staging / "tools/station/x500_gcs_agent.py", *arguments))
        return f"cd {shlex.quote(str(self.root))} && {command}"

    def run(self, arguments, emit, commands):
        with self.client.get_transport().open_session(timeout=8) as channel:
            channel.settimeout(5)
            channel.exec_command(self.command(arguments))
            pending = {"stdout": b"", "stderr": b""}
            while True:
                for name, ready, receive in (("stdout", channel.recv_ready, channel.recv),
                                              ("stderr", channel.recv_stderr_ready, channel.recv_stderr)):
                    while ready():
                        pending[name] += receive(65536)
                        lines = pending[name].split(b"\n")
                        pending[name] = lines.pop()
                        for line in lines:
                            self.parse(line, emit)
                if channel.exit_status_ready():
                    for data in pending.values():
                        if data:
                            self.parse(data, emit)
                    return channel.recv_exit_status()
                while not commands.empty():
                    channel.sendall((commands.get_nowait() + "\n").encode("ascii"))
                time.sleep(0.08)

    @staticmethod
    def parse(line, emit):
        text = line.decode("utf-8", "replace").strip()
        if text.startswith("@X500 "):
            try:
                event = json.loads(text[6:])
            except json.JSONDecodeError:
                pass
            else:
                if isinstance(event, dict) and isinstance(event.get("kind"), str):
                    emit(event)
                    return
        if text:
            emit({"kind": "log", "text": text})

    def list_sessions(self):
        rows = []
        with self.client.open_sftp() as sftp:
            for kind in sorted(RESULT_KIND):
                path = self.root / "output" / kind
                try:
                    for entry in sftp.listdir_attr(str(path)):
                        if stat.S_ISDIR(entry.st_mode) and STAMP.fullmatch(entry.filename):
                            rows.append((entry.st_mtime, kind, entry.filename))
                except OSError:
                    continue
        return [(kind, name) for _, kind, name in sorted(rows, reverse=True)]

    def download(self, kind, name, local, progress):
        if kind not in RESULT_KIND or not STAMP.fullmatch(name):
            raise ValueError("Select a session in the list.")
        destination = local / kind / name
        with self.client.open_sftp() as sftp:
            def visit(path, target, depth):
                if depth > 5:
                    raise RuntimeError("Unexpected session folder structure.")
                target.mkdir(parents=True, exist_ok=True)
                for entry in sftp.listdir_attr(str(path)):
                    basename = entry.filename
                    if basename in (".", "..") or not SAFE_FILE.fullmatch(basename):
                        continue
                    if stat.S_ISDIR(entry.st_mode):
                        visit(path / basename, target / basename, depth + 1)
                    elif stat.S_ISREG(entry.st_mode):
                        progress(basename)
                        final = target / basename
                        part = final.with_name(final.name + ".partial")
                        sftp.get(str(path / basename), str(part))
                        part.replace(final)

            visit(self.root / "output" / kind / name, destination, 0)
        return destination

    def close(self):
        if self.client:
            self.client.close()
        self.client = None
