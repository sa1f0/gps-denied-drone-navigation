> Use the [preflight card](preflight_card.md) on the day. The package examples below are older and are not verified settings for a particular controller.

# Hardware experiment and companion package

The Gazebo mission passed; physical flight has not been validated. The intended next step is to identify the custom flight controller's exact ArduCopter version/build, verify the sensors and camera, and measure visual localization without letting it guide the aircraft. The package contains USB diagnostics, barometer logging, camera rectification, a Pi Camera 3 Picamera2 adapter, OAK-D RGB/v4l2 adapters, physical map tiling, and the existing SITL mission. Hardware auto-arming is not enabled by this release.

## Identify the custom board first

Obtain the firmware version, target/build name, board schematic or pinout, installed barometer type(s), parameter backup and a DataFlash log. A stable old release does not guarantee EKF3 or external-navigation support was compiled into a custom target. `doctor.json` records AUTOPILOT_VERSION, relevant available parameters, health telemetry and status messages. Parameter availability alone does not prove a message is being fused; subsequently verify external-nav reception and EKF innovations in flight-controller logs.

For the existing configuration, EKF3 takes external XY position (`EK3_SRC1_POSXY=6`), no external velocity (`VELXY=0`), barometric Z (`POSZ=1`), no external vertical velocity (`VELZ=0`), and compass yaw (`YAW=1`). `VISO_TYPE=3` selects the ODOMETRY interface. Current documentation permits these source combinations and requires external estimates at least 4 Hz. Parameter names, feature availability and initialization must be checked against the exact older firmware. [ArduPilot external navigation](https://ardupilot.org/dev/docs/mavlink-nongps-position-estimation.html).

## Why SITL armed without a GPS fix

The mission provided another valid position source. It disabled GPS receivers, started external position updates, explicitly set the geographic EKF origin/home, reasserted the origin after initialization, waited for normal prearm health, and sent a normal arm command with no force-arm value. It did not disable arming checks. The known launch-pad prior provided initial XY before image matching became possible, then stopped permanently after the first camera fix.

A geographic origin is the transform between the local map and Earth coordinates; it is not a stream of GPS measurements. Use the actual field map's coordinates and altitude reference on hardware. The current Canberra-origin constants and invented 20 m texture scale belong to SITL.

Keep normal prearm checks active and diagnose the specific STATUSTEXT failure. A functioning external position source can satisfy navigation requirements without GPS, but calibration, sensor health, home/origin, compass, RC and any configured fence still matter. The exact custom firmware may differ. [ArduPilot prearm checks](https://ardupilot.org/copter/docs/common-prearm-safety-checks.html).

## Prepare the real map and grid

Use an orthorectified, north-up map with measured scale. Top-down perspective alone does not establish metric accuracy. A GeoTIFF plus CRS/control points is preferable; for PNG/JPEG, supply surveyed east-west/north-south extent or verified meters per pixel. Reproject/orthorectify rotated maps before using this utility. Its flag confirms orientation; it does not perform reprojection.

Start with a physically identified 20 x 20 m patch. At 5 m above flat ground and 66 degrees horizontal FOV, the camera footprint is approximately 6.5 m wide; a 10 x 10 m tile with 50% overlap is a reasonable initial experiment, then measure retrieval at boundaries. Overlap prevents the query from being split entirely across disjoint tile edges. Each tile has a pixel transform, physical NE bounds and an embedding. No street/building resizing is used to manufacture scale.

From the extracted package root:

```bash
.venv/bin/python tools/field/prepare_field_map.py /path/to/north_up_map.png \
  --width-m 20 --height-m 20 --north-up --output maps/field
.venv/bin/python tools/retrieval/build_local_index.py --map maps/field/map.json \
  --output maps/field/index --tile-width-m 10 --tile-height-m 10 --overlap 0.5
```

Replace 20 with the surveyed dimensions. Alternatively use `--gsd-m`. For later flight initialization add `--latitude`, `--longitude`, `--altitude-msl`, all describing the map center/plane; do not guess the height datum. Initial standalone shadow matching does not need an EKF geographic origin. Large galleries cache SIFT descriptors for every tile, so measure memory/startup time and initially crop a bounded zone rather than loading the entire licensed site onto a small board.

## Camera and fixture

Mount the camera pointing straight down with known image orientation and unobstructed view. This implementation assumes a rigid nadir optical axis; a gimbal or arbitrary mounting rotation requires another transform. Measure camera center relative to the flight-controller navigation origin in FRD meters (forward, right, down). The runtime already corrects that lever arm; avoid applying it again through VISO offsets.

Calibrate intrinsics/distortion at the exact resolution, sensor crop and focus setting that will be used. Save a pinhole calibration JSON with `model`, `image_size` `[width,height]`, `camera_matrix` (3 x 3) and `distortion` (OpenCV coefficients). The adapter rectifies frames and derives the rectified FOV. A different capture size is rejected. Measure calibration reprojection residuals and inspect coverage at image edges. Focus should remain fixed during the experiment; Pi Camera 3 uses Picamera2 manual focus. The example 0.2-dioptre setting is a starting value for a 5 m subject, requiring inspection/calibration, not a validated value for your module. [Picamera2 manual](https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf).

A 3D printed bracket is reasonable after selecting the frame, companion and cooler. Use positive retention with screws/standoffs, ventilation/cooler clearance, USB/CSI strain relief, propeller clearance and access to the SD card. Keep the added mass near the center of gravity and away from the compass/barometer. Avoid a flexible camera mount that changes its calibrated pose under vibration. Flight-controller isolation must still address airframe vibration. Inspect image blur on the actual airframe.

Provide a separately rated regulator for the companion and attached camera, with wiring/fusing appropriate to the battery. Check voltage dips, reboot/undervoltage flags and thermal throttling under sustained inference. Pi 4/5 supply budgets differ; Pi 5 peripheral current can be restricted with a lower-current supply. Check the actual manufacturer's guidance and measured load. Do not power a Pi from an unspecified flight-controller telemetry rail. [Raspberry Pi power documentation](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html#power-supply), [ArduPilot companion wiring](https://ardupilot.org/dev/docs/raspberry-pi-via-mavlink.html).

## Install and connect by USB

Transfer `output/deployment/localnav_companion.zip` to a 64-bit companion, extract it, then:

```bash
cd localnav
bash deploy/install_companion.sh
ls -l /dev/serial/by-id/
```

The install requires Python 3.10+. An old Jetson OS may not meet that requirement; resolve its OS/Python/ARM-wheel compatibility before relying on this package. Dependencies are installed on the companion, rather than copying the Windows environment. Pi OS Picamera2/libcamera should be installed using the supported OS packages; the venv includes system site packages. OAK RGB additionally needs the project's DepthAI v2 extra (`.venv/bin/python -m pip install -e '.[oak]'`). Hardware adapters are implemented but have not been exercised on your camera.

Edit `config/companion.json` from the example. Set its USB address to `serial:///dev/serial/by-id/YOUR_FC:115200` (or the confirmed baud rate), system ID, real map/index paths, chosen camera, calibration path, measured FRD lever arm and initial FC height above the map plane. Pi Camera 3 uses `source=picamera2`; OAK uses `source=oak`; a USB capture camera uses `source=v4l2` and its stable device path. Choose a data-capable USB cable and secure it mechanically. Give the login user serial permissions (usually the `dialout` group, with re-login), and let one process own the serial device; use a separate telemetry link for the GCS if needed.

USB is normally SERIAL0 in ArduPilot; check its MAVLink 2 protocol for this custom board. MAVSDK accepts serial device URLs. UART/TELEM wiring uses another logical serial port and its own baud setting; USB does not mean TELEM2 parameters apply. [ArduPilot serial mapping](https://ardupilot.org/copter/docs/common-serial-options.html), [MAVSDK serial connections](https://mavsdk.mavlink.io/main/en/cpp/guide/connections.html).

Before using shadow mode, capture the calibration target at diverse orientations and image locations with the final flight camera mode/focus. Keep the target large and sharp enough at that focus distance. The dimensions below are examples; specify the actual internal corner count and measured square size:

```bash
.venv/bin/python tools/camera/capture_camera.py --seconds 60 --every 2
.venv/bin/python tools/camera/calibrate_camera.py calibration/images \
  --columns 9 --rows 6 --square-m 0.10 --output calibration/camera.json
```

Set `camera_overrides.calibration` to `calibration/camera.json`. Check residuals and undistorted imagery; ten images alone do not prove adequate target coverage or calibration quality.

## Barometer verification

With propellers removed for bench handling, power the real flight controller as it will be powered in flight. First inspect the sensor mounting, venting and wiring. Allow it to settle, then record a stationary trial with the Pi/camera off and another with inference running. Compare pressure-derived relative altitude, temperature, health and any multiple barometers. Repeat with a measured vertical lift (for example, 1 m up, hold, return) while the vehicle remains disarmed; verify altitude rises and returns. Stationary noise/drift must be measured separately from intentional movement. The tool does not declare an automatic sensor pass.

```bash
bash bin/localnav doctor
bash bin/localnav barometer --warmup 60 --seconds 120
```

Sessions are timestamped under `output/hardware`. Pressure, temperature and relative height are saved to CSV, with statistics in JSON. A displayed absolute altitude or a negative relative reading alone is not proof of failure. Evaluate step response, repeatability, drift, sensor health and disagreement with an independent height reference.

After normal airframe checks, have the pilot validate short manually controlled AltHold flights before visual guidance. Compare DataFlash BARO/CTUN altitude, commanded height and an independent height reference. Prop wash, changing pressure, sunlight and enclosure effects can disturb height control; use appropriate light shielding and a ventilated placement, rather than sealing the pressure sensor. A props-off bench test cannot reproduce rotor airflow. Log field terrain height separately: a barometer measures pressure-derived relative altitude, not height above changing terrain. [ArduPilot AltHold diagnosis](https://ardupilot.org/copter/docs/altholdmode.html).

## Validate vision without control, then progress to guidance

```bash
bash bin/localnav shadow --seconds 300
```

Start disarmed/still at the measured initial height, before takeoff. This command logs rectified query frames (about 1 per second), attitude/pressure/position telemetry and accepted visual positions. It does not publish ODOMETRY, set origin/home, arm, take off or send waypoints. GPS can remain enabled for the pilot's initial reference flight, with its position recorded solely for evaluation. Use separate RTK/surveyed truth for precision and align it to the visual-map frame. Camera timestamps currently represent host receipt; exposure-time synchronization/latency must be measured before control acceptance.

Check independent query retrieval, incorrect accepted fixes, error at grid boundaries, blur, tilt, featureless terrain, altitude bias, dropouts, ≥4 Hz fresh estimates, CPU temperature and power. Then perform a props-off external-nav injection/arming integration test on the identified firmware, with the real map origin and normal arming checks, followed by a supervised bounded hover with pilot takeover and tested estimator-loss behavior. That hardware flight/injection launcher is a subsequent firmware-specific step; the provided auto-arming mission remains SITL-only. Keep software startup distinct from the operator's flight-start action. No mission is started automatically at boot.

For the current simulator mission use `bash scripts/run_verified_sitl.sh` in the prepared VM. Starting an experiment on the companion is simply running the selected command over SSH/local terminal; Wi-Fi transports the operator's request, while USB carries MAVLink and the flight controller closes its control loops.
