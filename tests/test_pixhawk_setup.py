"""The Pixhawk updater, against a made-up bootloader that follows ArduPilot's bl_protocol.cpp."""
import asyncio
import base64
import hashlib
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock
import zlib

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from localnav import flight_modes, pixhawk_setup as setup
from localnav.flow_station import Station
from localnav.x500_preflight import FIRMWARE, FIRMWARE_COMMIT
from test_quick_check import GOOD, FakeLink

ROOM = 1920 * 1024


def program(size=600_002, version=FIRMWARE):
    return (b"start" + f"ArduCopter V{version} ".encode() + random.Random(1).randbytes(size))[:size]


def apj(image=None, **changes):
    image = program() if image is None else image
    return json.dumps(dict(board_id=53, git_identity=FIRMWARE_COMMIT, image_size=len(image), extf_image_size=0,
                           image=base64.b64encode(zlib.compress(image)).decode()) | changes).encode()


def slow_checksum(data):
    """crc32_small from ArduPilot, one bit at a time."""
    value = 0
    for byte in data:
        value ^= byte
        for _ in range(8):
            value = (value >> 1) ^ (0xEDB88320 if value & 1 else 0)
    return value


class Board:
    """One Pixhawk. `faults` happen once each: (how many bytes were written, what goes wrong)."""

    def __init__(self, number=53, room=ROOM, revision=5, faults=()):
        self.number, self.room, self.revision, self.faults = number, room, revision, list(faults)
        self.flash, self.where, self.running, self.erased, self.openings = b"old program", "flight", True, 0, 0


class BootloaderPort:
    """The serial port. It answers byte for byte like the bootloader does."""

    def __init__(self, board):
        self.board, self.out, self.timeout, self.synced, self.asked, self.address = board, b"garbage", .1, False, set(), None
        self.closed, self.data = False, bytearray()
        board.openings += 1

    def reset_input_buffer(self):
        self.out = b""

    def read(self, count):
        if self.closed:
            raise OSError("gone")
        part, self.out = self.out[:count], self.out[count:]
        return part

    def close(self):
        self.closed = True

    def write(self, message):
        b, good, bad, failed = self.board, b"\x12\x10", b"\x12\x13", b"\x12\x11"
        code, body, end = message[0], message[1:-1], message[-1]
        assert end == 0x20
        ready = self.synced and {1, 2, 4} <= self.asked
        if code == 0x21:
            self.synced = True
            self.out += good
        elif code == 0x22:
            self.asked.add(body[0])
            self.out += {1: b.revision, 2: b.number, 4: b.room}[body[0]].to_bytes(4, "little") + good
        elif code == 0x23:
            if not ready:
                self.out += bad
                return
            b.flash, b.erased, self.address = None, b.erased + 1, 0
            self.data = bytearray()
            self.out += good
        elif code == 0x27:
            size, part = body[0], body[1:]
            if not ready or self.address is None or size % 4 or size != len(part) or self.address + size > b.room:
                self.out += bad
                return
            if b.faults and self.address >= b.faults[0][0]:
                fault = b.faults.pop(0)[1]
                if fault == "unplugged":
                    self.closed = True
                    raise OSError("device disconnected")
                if fault == "silent":
                    return
                if fault == "failed":
                    self.out += failed
                    return
                part = bytes([part[0] ^ 1]) + part[1:]          # A flipped bit that nobody noticed.
            self.data += part
            self.address += size
            self.out += good
        elif code == 0x29:
            b.flash = bytes(self.data)
            self.out += setup.checksum(b.flash, b.room).to_bytes(4, "little") + good
        elif code == 0x30:
            b.where = "flight"
            self.closed = True
            raise OSError("device disconnected")                 # The port vanishes when it starts.


class FakeUsb:
    def __init__(self, board):
        self.board = board

    def socket(self, path):
        return "1-1" if "/dev/" in str(path).replace("\\", "/") else None

    def bootloader(self, socket=None):
        return Path("/dev/serial/by-id/usb-Holybro_PX4_BL_FMU_v6X.x_0-if00") if self.board.where == "bootloader" else None

    def flight(self, socket):
        return Path("/dev/serial/by-id/usb-ArduPilot_Pixhawk6X_1-if00") if self.board.where == "flight" and self.board.flash else None

    def open(self, path):
        return BootloaderPort(self.board)


def quick(function):
    """The same without the waiting."""
    return mock.patch.object(setup.time, "sleep", lambda s: None)(function)


class FirmwareTest(unittest.TestCase):
    def test_checksum_is_ardupilots(self):
        data = random.Random(2).randbytes(1000)
        self.assertEqual(setup.checksum(data, 1600), slow_checksum(data + b"\xff" * 600))
        self.assertEqual(setup.checksum(data, 1000), slow_checksum(data))

    def test_only_the_right_file_is_accepted(self):
        image = setup.read_firmware(apj(), "Pixhawk6X")
        self.assertEqual((image[:600_002], len(image) % 4), (program(), 0))
        content = apj()
        wrong = dict(board=apj(board_id=9), build=apj(git_identity="fb773567"), size=apj(image_size=600_000), external=apj(extf_image_size=5), version=apj(program(version="4.7.2")),
                     tiny=apj(program(size=5000)), cut=content[:len(content) // 2], empty=b"", page=b"<html>Not found</html>", other=b"[]")
        for name, file in wrong.items():
            with self.subTest(name), self.assertRaisesRegex(setup.SetupError, "Nothing was changed"):
                setup.read_firmware(file, "Pixhawk6X")

    def test_only_the_file_we_checked(self):
        with TemporaryDirectory() as folder:
            with self.assertRaisesRegex(setup.SetupError, "exact firmware file"):
                setup.get_firmware(folder, "Pixhawk6X", lambda url: apj())
            self.assertEqual(list(Path(folder).iterdir()), [])
            with mock.patch.object(setup, "FINGERPRINTS", {"Pixhawk6X": hashlib.sha256(apj()).hexdigest()}):
                self.assertEqual(setup.get_firmware(folder, "Pixhawk6X", lambda url: apj())[:20], program()[:20])

    def test_the_file_is_kept_and_a_broken_one_is_replaced(self):
        with TemporaryDirectory() as folder:
            asked = []
            download = lambda url: asked.append(url) or apj()
            setup.get_firmware(folder, "Pixhawk6X-bdshot", download)
            setup.get_firmware(folder, "Pixhawk6X-bdshot", download)
            self.assertEqual(asked, [f"https://firmware.ardupilot.org/Copter/stable-{FIRMWARE}/Pixhawk6X-bdshot/arducopter.apj"])
            next(Path(folder).glob("*.apj")).write_bytes(b"half a file")
            setup.get_firmware(folder, "Pixhawk6X-bdshot", download)
            self.assertEqual(len(asked), 2)
            with self.assertRaisesRegex(setup.SetupError, "internet"):
                setup.get_firmware(folder, "Pixhawk6X", mock.Mock(side_effect=OSError("no route")))


class BootloaderTest(unittest.TestCase):
    def install(self, board, image=None):
        board.where, seen = "bootloader", []
        image = setup.read_firmware(apj(), "Pixhawk6X") if image is None else image
        setup.install(FakeUsb(board), "1-1", image, 53, lambda words, share: seen.append(words), wait_s=.5)
        return image, seen

    @quick
    def test_it_writes_checks_and_starts(self):
        board = Board()
        image, seen = self.install(board)
        self.assertEqual((board.flash, board.where, board.erased), (image, "flight", 1))
        self.assertEqual([seen[0], seen[-1]], ["Erasing", "Checking"])

    @quick
    def test_every_fault_is_noticed_and_repaired(self):
        for fault in ("unplugged", "failed", "flipped"):
            with self.subTest(fault):
                board = Board(faults=[(300_000, fault)])
                image, seen = self.install(board)
                self.assertEqual((board.flash, board.erased), (image, 2))
                self.assertTrue(any("Trying again" in s for s in seen))

    @quick
    def test_it_gives_up_but_can_be_started_again(self):
        board = Board(faults=[(0, "failed")] * 3)
        with self.assertRaises(setup.SetupError):
            self.install(board)
        self.assertEqual(board.where, "bootloader")
        image, _ = self.install(board)
        self.assertEqual(board.flash, image)

    @quick
    def test_nothing_is_erased_on_the_wrong_board(self):
        for board in (Board(number=9), Board(room=100_000), Board(revision=7)):
            with self.assertRaises(setup.SetupError):
                self.install(board)
            self.assertEqual((board.erased, board.flash, board.openings), (0, b"old program", 1))

    def test_a_silent_bootloader_ends(self):
        port = BootloaderPort(Board())
        port.out = b""
        port.write = lambda message: None
        with self.assertRaisesRegex(setup.SetupError, "stopped answering"):
            setup.Bootloader(port)._ask(setup.SYNC, timeout=.05)

    def test_names(self):
        for name in ("usb-Holybro_PX4_BL_FMU_v6X.x_0-if00", "usb-ArduPilot_Pixhawk6X-BL_1234-if00"):
            self.assertTrue(setup.BOOTLOADER.search(name))
        for name in ("usb-ArduPilot_Pixhawk6X_2E003C-if00", "usb-ArduPilot_Pixhawk6X-bdshot_2E003C-if02"):
            self.assertFalse(setup.BOOTLOADER.search(name))


class SettingsTest(unittest.TestCase):
    def test_a_ready_drone_needs_nothing(self):
        ready = GOOD | dict(SCR_ENABLE=1, EK3_SRC_OPTIONS=0, VISO_DELAY_MS=0, VISO_POS_M_NSE=.1, VISO_VEL_M_NSE=.1)
        self.assertEqual(setup.wanted_settings(ready), dict(safety=[], script=[], vision=[]))

    def test_your_own_failsafe_choice_stays(self):
        found = setup.wanted_settings(GOOD | dict(FS_THR_ENABLE=3, FS_EKF_ACTION=2))
        self.assertEqual(found["safety"], [])
        found = setup.wanted_settings(GOOD | dict(FS_THR_ENABLE=0, ARMING_SKIPCHK=1, VISO_TYPE=0), (0., 0., .08))
        self.assertEqual([r[0] for r in found["safety"]], ["ARMING_SKIPCHK", "FS_THR_ENABLE"])
        self.assertIn(("VISO_POS_Z", 0., .08), [r[:3] for r in found["vision"]])

    def test_script_version(self):
        self.assertEqual(setup.script_version(), 2)


class Pixhawk(FakeLink):
    """A whole Pixhawk: messages, settings, restart, and the SD card."""

    def __init__(self, world):
        super().__init__(world["values"])
        self.world, self.values = world, world["values"]
        self.system = mock.Mock(ftp=self)
        old = world["board"].flash == b"old program"
        if old:
            self.put("AUTOPILOT_VERSION", flight_sw_version=4 << 24 | 7 << 16 | 2 << 8 | 255, flight_custom_version=list(b"fb773567"))
        if world["armed"]:
            self.put("HEARTBEAT", base_mode=128)
        if world["card"] and self.values.get("SCR_ENABLE"):
            self.values["STKT_VERSION"] = 2.

    async def connect(self, address, request_streams=True):
        self.world["addresses"].append(address)

    async def command(self, number, params=None, **_):
        await super().command(number)
        if number == 42428:
            self.status_text += ["ArduCopter V4.7.2 (fb773567)", f"{self.world['name']} 0030003C 33325117 38363434"]
        if number == 246:
            self.world["restarts"].append(params[0])
            if params[0] == 3:
                self.world["board"].where = "bootloader"

    async def send(self, name, fields):
        if name == "PARAM_SET":
            self.sent.append(name)
            self.values[fields["param_id"]] = fields["param_value"]
            self.receive("PARAM_VALUE", dict(param_id=fields["param_id"], param_value=fields["param_value"], param_type=9, param_index=65535, param_count=9))
        elif name.startswith("PARAM") and (fields.get("param_index", 0) >= 0 or fields.get("param_id") in self.values):
            await super().send(name, fields)

    async def create_directory(self, _):
        raise RuntimeError("It exists")

    async def upload(self, path, folder):
        self.world["card"] = Path(path).read_bytes()
        yield None

    async def are_files_identical(self, path, _):
        return self.world["card"] == Path(path).read_bytes()


class WholeUpdateTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.world = dict(values={**GOOD, "SCR_ENABLE": 0., "FS_EKF_ACTION": 0., "VISO_TYPE": 0.}, board=Board(), name="Pixhawk6X", armed=False, card=None, restarts=[], addresses=[])
        self.world["values"].pop("STKT_VERSION")
        self.events = []
        sleep = asyncio.sleep
        for patch in (mock.patch.object(setup.time, "sleep", lambda s: None), mock.patch("localnav.flow_station.asyncio.sleep", lambda s: sleep(min(s, .01))),
                      mock.patch("localnav.flow_station.observe", mock.AsyncMock()), mock.patch("localnav.flow_station.read_parameters", mock.AsyncMock(return_value=dict(VISO_TYPE=0))),
                      mock.patch.object(setup, "fetch", lambda url: apj()), mock.patch.object(setup, "FINGERPRINTS", {})):
            patch.start()
            self.addCleanup(patch.stop)
        self.station = self.make_station()
        await self.station.handle(dict(do="fc", address="serial:///dev/serial/by-id/usb-ArduPilot_Pixhawk6X_1-if00:115200"))

    def make_station(self):
        def make_link(message_callback):
            link = Pixhawk(self.world)
            link.receive = lambda name, fields: message_callback(name, fields, 0)
            return link
        return Station(lambda kind, **f: self.events.append(dict(kind=kind, **f)), Path(self.folder.name), make_link=make_link, need_pilot=False, usb=FakeUsb(self.world["board"]))

    def last(self, kind):
        return next((e for e in reversed(self.events) if e["kind"] == kind), None)

    async def go(self, **chosen):
        await self.station.handle(dict(do="setup_look"))
        plan = self.last("setup_plan")
        self.assertIsNotNone(plan, self.last("error"))
        await self.station.handle(dict(do="setup_go", token=plan["token"], **chosen))
        return plan, self.last("setup_done")

    async def test_everything_at_once(self):
        before = dict(self.world["values"])
        plan, done = await self.go(firmware=True, groups=["safety", "script"])
        self.assertTrue(done["ok"], done)
        self.assertEqual(plan["firmware"], dict(now="4.7.2", to=FIRMWARE, needed=True, problem=None))
        self.assertEqual(self.world["board"].flash, setup.read_firmware(apj(), "Pixhawk6X"))
        self.assertEqual(self.world["restarts"], [3, 1])
        now = self.world["values"]
        self.assertEqual((now["SCR_ENABLE"], now["FS_EKF_ACTION"], now["VISO_TYPE"], now["STKT_VERSION"]), (1, 1, 0, 2))
        self.assertEqual({n for n in now if now[n] != before.get(n)}, {"SCR_ENABLE", "FS_EKF_ACTION", "STKT_VERSION"})
        kept = json.loads(next(Path(self.folder.name).glob("pixhawk_settings/before_update_*.json")).read_text())
        self.assertEqual(kept["values"], before)
        self.assertIsNone(setup.unfinished(self.folder.name))

    async def test_looking_changes_nothing(self):
        before = dict(self.world["values"])
        await self.station.handle(dict(do="setup_look"))
        self.assertEqual((self.world["values"], self.world["restarts"], self.world["card"]), (before, [], None))
        self.assertNotIn("PARAM_SET", self.station.link.sent)

    async def test_it_needs_the_token_once_and_a_choice(self):
        await self.station.handle(dict(do="setup_go", token="guess", firmware=True))
        self.assertIn("again first", self.last("error")["text"])
        plan, _ = await self.go(groups=[])
        self.assertIn("Nothing was chosen", self.last("error")["text"])
        await self.station.handle(dict(do="setup_go", token=plan["token"], firmware=True))
        self.assertIn("again first", self.last("error")["text"])
        self.assertEqual(self.world["restarts"], [])

    async def test_never_while_armed(self):
        await self.station.handle(dict(do="setup_look"))
        plan = self.last("setup_plan")
        self.station.link.put("HEARTBEAT", base_mode=128)
        await self.station.handle(dict(do="setup_go", token=plan["token"], firmware=True, groups=["safety"]))
        self.assertFalse(self.last("setup_done")["ok"])
        self.assertIn("armed", self.last("setup_done")["text"])
        self.assertEqual((self.world["restarts"], self.world["board"].erased), ([], 0))
        self.events.clear()
        await self.station.handle(dict(do="setup_look"))
        self.assertIsNone(self.last("setup_plan"))

    async def test_another_board_is_not_updated(self):
        self.world["name"] = "CubeOrange"
        plan, _ = await self.go(firmware=True)
        self.assertIn("CubeOrange", plan["firmware"]["problem"])
        self.assertIn("can't update", self.last("error")["text"])
        self.assertEqual(self.world["restarts"], [])

    async def test_an_interrupted_update_goes_on_later(self):
        self.world["board"].faults = [(0, "failed")] * 3
        _, done = await self.go(firmware=True)
        self.assertFalse(done["ok"])
        self.assertIsNone(self.station.link)
        self.station = self.make_station()                # Even after the Pi restarted.
        plan, done = await self.go(firmware=True)
        self.assertTrue(plan["rescue"] and done["ok"], done)
        self.assertEqual(self.world["board"].where, "flight")

    async def test_the_update_ends_even_if_the_laptop_leaves(self):
        await self.station.handle(dict(do="setup_look"))
        job = asyncio.create_task(self.station.handle(dict(do="setup_go", token=self.last("setup_plan")["token"], firmware=True, groups=["script"])))
        while not self.world["restarts"]:
            await asyncio.sleep(.001)
        job.cancel()
        await self.station.close()
        self.assertTrue(self.last("setup_done")["ok"], self.last("setup_done"))
        self.assertEqual(self.world["board"].where, "flight")


if __name__ == "__main__":
    unittest.main()
