# Personal Pi runtime — verified 7 November 2026

Project directory: `/home/pi/geolocalization-dev`. Use its `.venv/bin/python`, not bare `python3`, for project commands. The host is Ubuntu 24.04.4 LTS ARM64 with Camera Module 3. This records the tested host, not a universal fresh-OS installation recipe.

## Daily connection

From Windows PowerShell:

```powershell
ssh pi@raspberrypi.local
```

If the name does not resolve, use the Pi's current IPv4 address from `hostname -I`. The observed home address was `192.168.1.50`. Both devices must be on a network permitting local connections. A phone hotspot changes the address; hostname resolution and client-to-client connectivity depend on the hotspot. See `PI_HOME_AND_LAB_CONNECTION.md`.

Inside the SSH session:

```bash
cd ~/geolocalization-dev
.venv/bin/python -m localnav.companion doctor --help
```

## Verified components and measurements

- Working CLI camera tools were already compiled under `/usr/local`; libcamera source/build lives in `/home/pi/libcamera` and rpicam-apps in `/home/pi/rpicam-apps`. These were preserved.
- Picamera2 0.3.39 and the pinned MAVSDK 3.17.4 runtime were added to the project virtual environment. See `deploy/pi_runtime_versions.txt` on the Pi for local package versions. Global OpenCV 4.6.0 and NumPy 1.26.4 were reused through system-site-packages.
- `local_libcamera_build.pth` in the venv points to `/home/pi/libcamera/build/src/py`. It loads real compiled libcamera bindings; initially `import libcamera` from the home directory merely found the source-folder namespace and did not establish usable bindings.
- `local_kms_build.pth` points to `/home/pi/geolocalization-dev/.deps/kmsxx/build/py`. Picamera2 imports these display bindings even when our recorder does not open a preview.
- KMS source: https://github.com/tomba/kmsxx, commit `e0d593d298a3590d306bdf850cf0295d078fbf73`. Built using `meson setup .deps/kmsxx/build .deps/kmsxx -Dpykms=enabled -Dutils=false -Dlibutils=false -Domap=disabled`, then `ninja -C .deps/kmsxx/build -j2`. This is sufficient for the tested headless capture; GUI/display previews were not tested.
- Original drone encoder: median 735.7 ms per saved-image inference with two CPU threads, ten measured runs after warm-up. Valid normalized 512-dimensional output. No localization accuracy conclusion follows.
- Python capture: 92 images with 92 sensor timestamps, 1280x720, requested 20 fps, median interval 49.987 ms. Five-second smoke test only. No IMU synchronization or flight validation.

Keep both build trees: the current runtime references them. No system camera stack or boot configuration was replaced. An interrupted venv was preserved separately after a reported restart; use `.venv`, not `.venv_interrupted_20261107`.

## Tomorrow's first USB check

With propellers removed, correct independent power and the FC connected by a data-capable USB cable:

```bash
ls -l /dev/serial/by-id/
```

Use the actual path to run:

```bash
.venv/bin/python -m localnav.companion doctor --address 'serial:///dev/serial/by-id/ACTUAL_DEVICE:115200' --seconds 10
```

Replace `ACTUAL_DEVICE`; confirm the connection speed against the real firmware/link. Resolve serial group permissions if needed rather than running the entire stack as root. The diagnostic reads parameters and requests telemetry; it does not arm, guide or inject external navigation. The installed configuration intentionally leaves focus, calibration, camera lever arm, map and actual serial connection unresolved. The smoke-test focus value must not be treated as a camera calibration.

The next engineering tasks are collecting real FC measurements, choosing and measuring the camera mounting geometry, calibrating the exact camera mode and focus, and establishing camera/IMU timing. The Pi is ready for these bench tasks, not autonomous flight.
