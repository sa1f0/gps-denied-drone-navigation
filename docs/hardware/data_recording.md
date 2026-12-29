# Camera + flight-controller recording

## What to do first

Open the updated `OPEN_LAB_MENU.cmd` on your laptop. It connects by SSH and forwards the live-view port. On the Pi menu:

| Option | Purpose |
|---|---|
| 7 | FC monitor and raw telemetry recording, without a camera |
| 8 | Camera frames + FC telemetry + live view |
| 9 | Camera-only recording/live view at home, without the FC |

Use `OPEN_LIVE_VIEW.cmd` to open the browser at `http://127.0.0.1:8788` while a recording is running. There is no live image in option 7. The page is read-only: it cannot arm, fly, set parameters or stop recording. The menu's sessions last two minutes. Ctrl+C ends the recorder and preserves a partial session, although it may also close the menu. For a different duration use the commands below.

The FC remains configured as it is. **Here3 is connected to the FC and may feed its estimator.** We log its GNSS messages and read the FC's configured EKF/GPS sources. Neither the recorder nor the dashboard disables GPS. FC pose in this dataset is not evidence of GPS-denied operation and is not independent ground truth.

## What you see

- Live camera image, saved-frame count and image age. The browser refreshes the displayed image at up to 2 Hz; this is not the camera's recording rate.
- FC roll, pitch and yaw in degrees, using ATTITUDE or a quaternion fallback.
- Reported local NED position/velocity and height-up (`-z`). This uses the FC's local origin, not your 8x8 map's origin. Missing position is displayed as unavailable.
- FC relative altitude when GLOBAL_POSITION_INT is delivered, separately labelled.
- Individual pressure readings in hPa and pressure-derived relative heights. Five seconds of stationary data supplies a median baseline, with at least five samples required per pressure stream. This is a baseline collection period, not a guarantee that the sensor has warmed up. Use a longer `--warmup` when needed.
- Rangefinder slant range and orientation when DISTANCE_SENSOR messages are present. It is not automatically tilt-corrected camera height above ground.
- Expand the browser details for message ages/staleness, health bits, GNSS fix status, configured EKF sources, queue drops and stream-request results.

Stale values are excluded from the derived display and frame values. Original samples remain in the raw log and frame attachments with their age and stale flag. Default freshness is 300 ms for fast measurements and at least two seconds for slow status messages.

The numbered pressure streams are **MAVLink streams**, not proven labels for particular physical barometers. We still need the FC's sensor identities/DataFlash logs to establish which stream represents the onboard sensor or external GY-91 sensor.

## First experiment with the actual Pixhawk 6X

1. Remove propellers for the bench setup. Connect the FC to the Pi with a data-capable USB cable. Check the real firmware version, serial permissions and device path. One process should own the serial device; do not have QGroundControl compete for that same USB device.
2. Start option 7. Keep the vehicle stationary during the pressure baseline period. Check that attitude changes sensibly when you gently rotate the whole vehicle. Treat unavailable local position as a result to investigate, not a zero position.
3. Record a stationary pressure trial. In a separate trial, lift through measured heights, hold, return, and note event times/distances. Keep the first baseline stationary. Compare drift and repeatability, not just whether a value moves in the expected direction.
4. Start option 8 after the camera is mounted and focus checked. Save a trial while stationary, then a trial with gentle measured movement. Record the camera mounting orientation/offset, focus, exact capture mode, actual height and lighting in the lab notes.
5. Copy the complete session folder to the laptop using the existing results button. Export the FC's own DataFlash logs and parameters separately. Keep originals and a second backup.

No real FC link has yet been verified with this new recorder. Unsupported messages or missing sensors are recorded explicitly. A requested stream rate, accepted command or healthy bit does not establish sensor accuracy.

## Dataset files

Each run creates a new folder under `output/datasets/`:

| File | Contents |
|---|---|
| `session.json` | Arguments, host clock pair, supplied notes, saved companion profile, origin and synchronization caveats |
| `telemetry.jsonl` | Every message delivered by the FC subscription, original fields/units and host receive times |
| `frames/000000.jpg` etc. | Saved camera images |
| `frames.jsonl` | One row per saved image: sensor metadata, camera times, preceding telemetry samples/ages and derived monitoring values |
| `camera_configuration.json` | Actual camera configuration/properties, when camera is enabled |
| `monitor.jsonl` | Approximately 1 Hz monitoring snapshots |
| `diagnostics.json` | Read-back EKF/GPS/rangefinder parameters, firmware message, pressure baselines, requested and observed message rates |
| `summary.json` | Completion/errors, frame counts, timestamp diagnostics, queue drops and reboot events |

Inspect `summary.json`, not just whether JPEGs exist. Potential reboots/time backsteps detected by a large backwards jump in a message's FC boot time invalidate the pressure baseline; start a new session. Stream ages measure host delivery age and do not expose a sensor's internal delay. Observed message rates are not guaranteed IMU sampling rates.

## What “attached to a frame” means

For each frame, we select the latest telemetry message whose **Pi receipt time is no later than the frame's Pi receipt time**. Multiple rangefinder IDs remain separate. There is no pose interpolation and no extrapolation through missing data.

We retain three time domains:

1. Pi monotonic and wall-clock receive timestamps.
2. Camera `SensorTimestamp` and exposure metadata in their original camera time basis.
3. FC `time_boot_ms` / `time_usec`, wherever provided, in their original fields and units.

These clocks are **not calibrated against one another**. The script does not claim exposure-time pose alignment or perform TIMESYNC. Variable camera/USB/telemetry delay remains. Consequently `time_alignment_verified` and `vio_ready` remain false, even for a completed run.

This data supports debugging, mapping experiments and subsequent synchronization work. VIO still needs verified camera intrinsics, rigid camera-to-IMU geometry, sufficiently high-rate identifiable IMU samples, and clock/delay calibration. Keep DataFlash logs; ordinary attitude telemetry is not a replacement for that IMU dataset.

## Direct commands on the Pi

From the project folder, FC-only recording:

```bash
cd ~/geolocalization-dev
.venv/bin/python tools/pi/record_flight_dataset.py \
  --address 'serial:///dev/serial/by-id/ACTUAL_FC:115200' \
  --warmup 10 --seconds 120 --notes 'Stationary bench trial, Here3 attached'
```

Add `--camera --lens-position YOUR_CHECKED_VALUE` for linked recording. Confirm the actual device and baud rate; do not paste placeholders literally. The camera defaults to the tested 1280x720 at 20 fps. Select a new output directory per run if using `--output`.

At home without an FC:

```bash
.venv/bin/python tools/pi/record_flight_dataset.py \
  --camera-only --lens-position YOUR_CHECKED_VALUE --seconds 120
```

That mode records no simulated FC data; telemetry is unavailable throughout.

If connecting manually from Windows instead of the kit button, establish the tunnel:

```powershell
ssh -L 127.0.0.1:8788:127.0.0.1:8788 pi@raspberrypi.local
```

Keep it open, start the recorder in that terminal, then open `http://127.0.0.1:8788` in your laptop browser. The Pi server binds only to its own localhost, with no public Wi-Fi port exposed. If the local port is occupied, close the earlier tunnel or use a different local port, such as `8789:127.0.0.1:8788`, and browse port 8789.

`--passive` avoids requesting stream rates, `--skip-parameters` avoids parameter reads, and `--no-preview` avoids the web server. System/component IDs can be supplied when they differ from the default 1/1. Request failures are retained; actual observed delivery rates matter more than the requested rates. Shared-link ground-station requests may change them.

## Implementation sources

- MAVLink fields/units: https://mavlink.io/en/messages/common.html
- MAVSDK MavlinkDirect: https://mavsdk.mavlink.io/main/en/cpp/api_reference/classmavsdk_1_1MavlinkDirect.html
- ArduPilot external navigation: https://ardupilot.org/dev/docs/mavlink-nongps-position-estimation.html
- Picamera2: https://github.com/raspberrypi/picamera2
