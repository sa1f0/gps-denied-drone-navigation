"""Update the Pixhawk's firmware and set it up from the Pi, over its USB cable.

Three parts, each on its own: the official ArduCopter build is written through the Pixhawk's bootloader, the
settings this project needs are written and read back, and the stick takeover script is copied to its SD card.

The bootloader itself is never overwritten. If writing stops halfway, the Pixhawk has no flight program but
still answers, and the same update can simply be started again.
"""
import asyncio
import base64
import hashlib
from datetime import datetime
import json
import math
from pathlib import Path
import re
import time
from urllib.request import Request, urlopen
import zlib

from .flow_runtime import QUALITY_MIN, VISION_PARAMETERS
from .x500_preflight import FIRMWARE, FIRMWARE_COMMIT, X500_EKF

BOARDS = {"Pixhawk6X": 53, "Pixhawk6X-bdshot": 53}      # Name on the Pixhawk: board number of its bootloader.
# SHA-256 of the official file we checked. The bdshot build has only the other checks.
FINGERPRINTS = {"Pixhawk6X": "9a8ecc4a0f00111319e42609b7428b4b45e8ed7084a4f73f13aab3ff44157a58"}
SITE = "https://firmware.ardupilot.org/Copter"
SCRIPT = Path(__file__).resolve().parents[1] / "tools/pixhawk/stick_takeover.lua"
SCRIPT_FOLDER = "/APM/scripts"
BOOTLOADER = re.compile(r"[-_]BL(\b|[-_])|PX4[-_ ]BL")

# Bootloader protocol, from ArduPilot's Tools/AP_Bootloader/bl_protocol.cpp.
INSYNC, OK, FAILED, INVALID, END = 0x12, 0x10, 0x11, 0x13, b"\x20"
SYNC, DEVICE, ERASE, PROGRAM, CHECKSUM, BOOT = b"\x21", b"\x22", b"\x23", b"\x27", b"\x29", b"\x30"
REVISION, BOARD, ROOM = 1, 2, 4
CHUNK = 252


class SetupError(RuntimeError):
    pass


# Firmware file -------------------------------------------------------------------------


def firmware_url(board, version=FIRMWARE):
    return f"{SITE}/stable-{version}/{board}/arducopter.apj"


def read_firmware(content, board, version=FIRMWARE, commit=FIRMWARE_COMMIT):
    """The program inside an .apj file. Raises unless it is exactly the build we want for this board."""
    try:
        about = json.loads(content)
        image = zlib.decompress(base64.b64decode(about["image"], validate=True))
        size, number, identity = int(about["image_size"]), int(about["board_id"]), str(about["git_identity"])
    except (ValueError, KeyError, TypeError, zlib.error) as error:
        raise SetupError("The firmware file is damaged. Nothing was changed.") from error
    if number != BOARDS[board]:
        raise SetupError(f"This firmware is for board {number}, not for a {board}. Nothing was changed.")
    if not identity.startswith(commit):
        raise SetupError(f"This firmware is build {identity[:8]}, not the tested build {commit}. Nothing was changed.")
    if size != len(image) or not 500_000 < size or about.get("extf_image_size"):
        raise SetupError("The firmware file doesn't have the expected size. Nothing was changed.")
    if f"ArduCopter V{version}".encode() not in image:
        raise SetupError(f"This file isn't ArduCopter {version}. Nothing was changed.")
    return image + b"\xff" * (-len(image) % 4)


def check_file(content, board):
    image, known = read_firmware(content, board), FINGERPRINTS.get(board)
    if known and hashlib.sha256(content).hexdigest() != known:
        raise SetupError("This is not the exact firmware file we checked. Nothing was changed.")
    return image


def get_firmware(folder, board, download=None):
    """The checked program for this board. The file is kept, so the next update works without internet."""
    path = Path(folder) / f"{board}-{FIRMWARE}-{FIRMWARE_COMMIT}.apj"
    if path.is_file():
        try:
            return check_file(path.read_bytes(), board)
        except SetupError:
            pass                              # An unfinished copy. Get it again.
    try:
        content = (download or fetch)(firmware_url(board))
    except OSError as error:
        raise SetupError(f"The Pi couldn't download the firmware ({error}). Connect it to the internet. Nothing was changed.") from error
    image = check_file(content, board)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_bytes(content)
    part.replace(path)
    return image


def fetch(url):
    with urlopen(Request(url, headers={"User-Agent": "python"}), timeout=30) as answer:
        return answer.read(20_000_000)


def checksum(data, room):
    """As the bootloader counts it: over the whole program area, with empty flash reading as 0xFF."""
    return zlib.crc32(b"\xff" * (room - len(data)), zlib.crc32(data, 0xFFFFFFFF)) ^ 0xFFFFFFFF


# Bootloader ----------------------------------------------------------------------------


class Bootloader:
    """Talks to the bootloader through a pyserial port."""

    def __init__(self, port):
        self.port = port

    def _read(self, count, timeout):
        end, data = time.monotonic() + timeout, b""
        while len(data) < count:
            left = end - time.monotonic()
            if left <= 0:
                raise SetupError("The Pixhawk's bootloader stopped answering.")
            self.port.timeout = min(left, .5)
            data += self.port.read(count - len(data))
        return data

    def _ask(self, message, answer=0, timeout=2.):
        self.port.write(message + END)
        data = self._read(answer, timeout) if answer else b""
        sync, status = self._read(2, timeout)
        if sync != INSYNC or status != OK:
            raise SetupError({FAILED: "The Pixhawk reported a failed write.", INVALID: "The Pixhawk refused a step."}.get(status, "The Pixhawk's bootloader gave a wrong answer."))
        return data

    def sync(self, tries=8):
        for left in reversed(range(tries)):
            try:
                self.port.reset_input_buffer()
                return self._ask(SYNC, timeout=.5)
            except SetupError:
                if not left:
                    raise

    def about(self, what):
        return int.from_bytes(self._ask(DEVICE + bytes([what]), 4), "little")

    def write(self, image, board_number, progress=lambda part, share: None):
        """Erase, write and check. Only returns once the Pixhawk's own checksum matches."""
        self.sync()
        revision, number, room = self.about(REVISION), self.about(BOARD), self.about(ROOM)
        if not 4 <= revision <= 5:
            raise SetupError(f"Unknown bootloader version {revision}. Update this Pixhawk with QGroundControl.")
        if number != board_number:
            raise SetupError(f"The bootloader says this is board {number}, not {board_number}. Nothing was written.")
        if len(image) > room:
            raise SetupError("The firmware doesn't fit on this Pixhawk. Nothing was written.")
        progress("Erasing", 0.)
        self._ask(ERASE, timeout=60.)
        for start in range(0, len(image), CHUNK):
            part = image[start:start + CHUNK]
            self._ask(PROGRAM + bytes([len(part)]) + part, timeout=5.)
            if start % (CHUNK * 100) == 0:
                progress("Writing", start / len(image))
        progress("Checking", 1.)
        found = int.from_bytes(self._ask(CHECKSUM, 4, timeout=20.), "little")
        if found != checksum(image, room):
            raise SetupError("What arrived on the Pixhawk is not what was sent.")

    def start(self):
        """Start the new flight program. The port may vanish before the answer comes."""
        try:
            self._ask(BOOT, timeout=1.)
        except (SetupError, OSError):
            pass


class Usb:
    """Finds the Pixhawk again after it restarts, by the USB socket it is plugged into."""

    def __init__(self, names=Path("/dev/serial/by-id"), system=Path("/sys/class/tty")):
        self.names, self.system = names, system

    def socket(self, path):
        """Such as 1-1.2. None if the port is gone or not USB."""
        try:
            place = (self.system / Path(path).resolve(strict=True).name / "device").resolve(strict=True)
        except OSError:
            return None
        return next((p.name for p in (place, *place.parents) if re.fullmatch(r"\d+-[\d.]+", p.name)), None)

    def ports(self):
        return sorted(self.names.glob("*")) if self.names.is_dir() else []

    def bootloader(self, socket=None):
        """The port of a waiting bootloader, on one USB socket or on any."""
        return next((p for p in self.ports() if BOOTLOADER.search(p.name) and (found := self.socket(p)) and socket in (None, found)), None)

    def flight(self, socket):
        return next((p for p in self.ports() if not BOOTLOADER.search(p.name) and self.socket(p) == socket), None)

    def open(self, path):
        import serial
        return serial.Serial(str(path), 115200, timeout=.5, write_timeout=5, exclusive=True)


def install(usb, socket, image, board_number, progress, tries=3, wait_s=30.):
    """Wait for the bootloader and write the program. Tries again from the start if something goes wrong."""
    for left in reversed(range(tries)):
        end = time.monotonic() + wait_s
        while not (path := usb.bootloader(socket)):
            if time.monotonic() > end:
                raise SetupError("The Pixhawk's bootloader didn't appear. Unplug its USB cable, plug it in again and look again.")
            time.sleep(.2)
        try:
            time.sleep(.3)                    # The system may still be setting the new port up.
            port = usb.open(path)
            try:
                bootloader = Bootloader(port)
                bootloader.write(image, board_number, progress)
                bootloader.start()
                return
            finally:
                port.close()
        except (SetupError, OSError) as error:
            hopeless = isinstance(error, SetupError) and any(w in str(error) for w in ("Nothing was written", "Unknown bootloader"))
            if hopeless or not left:
                raise SetupError(str(error)) from error
            progress(f"Trying again ({error})", 0.)
            time.sleep(1)


# Settings ------------------------------------------------------------------------------


def wanted_settings(values, camera_frd=(0., 0., 0.)):
    """What this project needs and the Pixhawk doesn't have yet, by group: {group: [(name, now, needed, why)]}.

    Settings that depend on your parts, such as the height sensor, battery, motors and calibrations, are not touched.
    """
    basic = [(n, v, "Frame and GPS as on the X500") for n, v in X500_EKF.items()] + [("ARMING_SKIPCHK", 0, "All checks before arming")]
    basic += [(n, 1, why) for n, why in (("FS_THR_ENABLE", "Return to launch if the transmitter is lost"), ("FS_EKF_ACTION", "Land if the position is lost")) if not values.get(n)]
    vision = [(n, v, "Position from the camera") for n, v in VISION_PARAMETERS.items()] + [("VISO_QUAL_MIN", QUALITY_MIN, "Ignore bad vision")]
    vision += [(f"VISO_POS_{axis}", float(place), "Where the camera sits, from Setup") for axis, place in zip("XYZ", camera_frd)]
    vision += [("EK3_SRC_OPTIONS", 0, "Never mix GPS and vision"), ("VISO_DELAY_MS", 0, "The Pi sends the delay"),
               ("VISO_POS_M_NSE", .1, "Trust in the camera"), ("VISO_VEL_M_NSE", .1, "Trust in the camera")]
    script = [("SCR_ENABLE", 1, "Lets the Pixhawk run scripts")]
    same = lambda a, b: a is not None and math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-5)
    return {group: [(n, values.get(n), v, why) for n, v, why in rows if not same(values.get(n), v)]
            for group, rows in (("safety", basic), ("script", script), ("vision", vision))}


def script_version(path=SCRIPT):
    return int(re.search(r'"VERSION",\s*(\d+)', path.read_text(encoding="utf-8")).group(1))


async def write_settings(parameters, rows, allowed, note):
    """Write and read back. Switches that make other settings appear go first. Returns what was written."""
    first = ("SCR_ENABLE", "VISO_TYPE", "EK3_ENABLE", "AHRS_EKF_TYPE")
    done = {}
    for name, _, value, _ in sorted(rows, key=lambda r: r[0] not in first):
        allowed()
        if name not in parameters.types:
            await parameters.read([name])     # It may have appeared only now.
        note(name)
        done[name] = await parameters.write(name, value)
    return done


async def copy_script(link, folder=SCRIPT_FOLDER, path=SCRIPT):
    """Put the stick takeover script on the SD card, and compare it afterwards."""
    ftp = link.system.ftp
    try:
        await asyncio.wait_for(ftp.create_directory(folder), 10)
    except Exception:
        pass                                  # It usually exists already. If not, the upload says so.

    async def upload():
        async for _ in ftp.upload(str(path), folder):
            pass
    try:
        await asyncio.wait_for(upload(), 60)
        same = await asyncio.wait_for(ftp.are_files_identical(str(path), f"{folder}/{path.name}"), 20)
    except Exception as error:
        raise SetupError(f"The script couldn't be copied. Is an SD card in the Pixhawk? ({error or type(error).__name__})") from error
    if not same:
        raise SetupError("The script on the SD card is not the same as ours. Run this again.")


# Who is it -----------------------------------------------------------------------------


async def board_name(link, wait_s=3.):
    """The Pixhawk writes its own board name into its start message. None if it doesn't."""
    start = len(link.status_text)
    end = time.monotonic() + wait_s
    try:
        await link.command(42428, [0.] * 7, timeout=2)
    except (RuntimeError, asyncio.TimeoutError):
        pass
    while time.monotonic() < end:
        for text in link.status_text[start:]:
            match = re.fullmatch(r"(\S+) [0-9A-F]{8} [0-9A-F]{8} [0-9A-F]{8}", (text or "").strip())
            if match:
                return match.group(1)
        await asyncio.sleep(.1)
    return None


def keep_backup(output, values, firmware, board):
    """Every setting before the update, and what an interrupted update needs to go on."""
    folder = Path(output) / "pixhawk_settings"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"before_update_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    path.write_text(json.dumps(dict(saved=f"{datetime.now():%Y-%m-%d %H:%M}", firmware=firmware, board=board, values=values), indent=1, sort_keys=True), encoding="utf-8")
    (folder / "unfinished_update.json").write_text(json.dumps(dict(board=board, backup=path.name)), encoding="utf-8")
    return path


def unfinished(output):
    folder = Path(output) / "pixhawk_settings"
    try:
        found = json.loads((folder / "unfinished_update.json").read_text(encoding="utf-8"))
        found["values"] = json.loads((folder / found["backup"]).read_text(encoding="utf-8"))["values"]
        return found if found["board"] in BOARDS else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def finished(output):
    (Path(output) / "pixhawk_settings/unfinished_update.json").unlink(missing_ok=True)
