"""Check that every file the app sends to the Pi arrives, and that the Pi program can start from them."""
import importlib.util
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/station"))


def load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LocalFolder:
    """The part of an SFTP connection that the installer uses, on this computer's disk."""

    def mkdir(self, path):
        Path(path).mkdir()

    def stat(self, path):
        return Path(path).stat()

    def file(self, path, mode):
        return open(path, mode)

    def posix_rename(self, old, new):
        Path(old).replace(new)


try:
    import paramiko
except ImportError:
    paramiko = None


@unittest.skipUnless(paramiko, "needs paramiko")
class PayloadTest(unittest.TestCase):
    def test_every_file_arrives_and_the_pi_program_imports(self):
        from x500_gcs_transport import StationLink
        package = load("tools/packaging/package_x500_station.py")
        with TemporaryDirectory() as folder, mock.patch.object(package, "BUILD", Path(folder) / "build"):
            home = Path(folder) / "home"
            home.mkdir()
            staging = StationLink.deploy(SimpleNamespace(payload=package.payload(), mkdir=StationLink.mkdir), LocalFolder(), home)
            for name in package.PI:
                self.assertEqual((staging / name).read_bytes(), (ROOT / name).read_bytes(), name)
            code = f"import sys; sys.path.insert(0, {str(staging)!r}); import localnav.flow_station as f; print(f.__file__)"
            done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, cwd=folder)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("home", done.stdout)


if __name__ == "__main__":
    unittest.main()
