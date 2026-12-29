# Simulation: flying on camera position in Gazebo

Part of [GPS-denied drone navigation](../../README.md). The first milestone, from October 2026: fly a mapped area with GPS switched off. All of this is simulation.

This workspace now contains an ArduCopter/Gazebo Harmonic/MAVSDK-Python integration. The simulation target is a GPS-disabled, barometer-controlled 5 m hover followed by a 2 m square in local NED coordinates. Flight completion must be established by `output/sitl_mission.json` and simulator telemetry; passing the image benchmark alone is insufficient.

On 2026-10-10, a fresh launch in the existing VirtualBox VM completed all five 3-second waypoint holds and landed/disarmed with `GPS1_TYPE=0` and `GPS2_TYPE=0`. Independent Gazebo truth confirmed a 0.20 m horizontal visual-error p95, 7.51 Hz visual updates, and a maximum 0.38 m waypoint error. The largest visual gap was 0.41 seconds. This run used ArduCopter 4.6.3, Gazebo Harmonic 8.10.0, the Pi camera simulation profile, and the explicit known launch-pad prior. Evidence is in `output/sitl_mission.json`, `output/sitl_accuracy.json`, and `output/sitl_flight.png`.

## Start the simulation

Inside the existing Ubuntu VM, mount the shared repository at `/mnt/geolocalization`. Run the reproducible verification mission:

```bash
cd /mnt/geolocalization
bash scripts/run_verified_sitl.sh
```

This resets this project's simulated vehicle to the known launch location, starts Gazebo/SITL and a separate truth recorder, runs the mission, and verifies image rate, localization error, and actual waypoint errors against truth. It leaves the disarmed simulator running for inspection. Stop its processes with `python3 tools/sim/vm_stop.py`.

For manual operation, use three terminals:

```bash
cd /mnt/geolocalization
bash scripts/start_gazebo.sh
```

```bash
cd /mnt/geolocalization
bash scripts/start_sitl.sh
```

```bash
cd /mnt/geolocalization
source scripts/sitl_env.sh
python3 scripts/run_sitl_mission.py --known-pad-bootstrap
```

The first two scripts default to `$HOME/ardupilot` and `$HOME/ardupilot_gazebo`; override `ARDUPILOT_DIR` and `ARDUPILOT_GAZEBO_DIR` if needed. `tools/sim/vm_prepare.sh` installs/builds missing components in this VM. It leaves existing PX4 and ROS installations in place. No ROS packages are imported or launched by the new runtime.

`--known-pad-bootstrap` supplies a declared surveyed position of `(0,0)` while the camera is too close to the ground to register. It ends after the first actual camera fix, after 45 seconds, or above 3 m. This is a launch prior, not simulated position telemetry. Horizontal navigation requires fresh camera-based fixes. A deployment requiring unknown-location initialization must validate ground-level matching or use an independent initialization procedure.

The mission verifies GPS is disabled and the EKF source parameters are correct, sets an EKF geographic origin as bookkeeping, enters ArduCopter GUIDED, arms with normal checks, climbs to 5 m, holds each square waypoint for 3 seconds, and lands. The geographic origin does not provide a GPS measurement. The visual map has a fixed origin at its center, image right is east, image up is north, and down is negative above the ground.

The companion listens on `udpin://0.0.0.0:14555`; SITL sends MAVLink to localhost port 14555. Startup reasserts the declared map origin after EKF initialization and waits for normal prearm health. No arming checks are disabled.

## Assets and camera setup

The ground picture is not in the repository because it came from Esri satellite imagery. Make your own first with the first command below, from any detailed image you may use. Our runs used a campus overhead image scaled to 20 x 20 m. That assigned scale is **not surveyed georeferencing**. It is suitable for checking the integration but does not establish field accuracy or performance over crops.

```bash
python3 tools/sim/generate_ground_texture.py YOUR_ORTHOMOSAIC.png --width-m 20 --height-m 20
python3 tools/retrieval/export_encoders.py
python3 tools/retrieval/build_local_index.py
python3 tools/sim/configure_camera.py pi_cam3
```

The ground generator makes a collision box and a flat visual plane with a single UV mapping; it also writes an explicit two-triangle DAE mesh for later mesh work. The mission uses Gazebo's native plane because its texture rendering was verified in this VM. The launcher resolves the albedo path for the current host. Scale and pixel-to-meter mapping are saved together. Regenerate the FAISS index whenever the map or encoders change. Both encoders must come from the same checkpoint; this project uses separate drone and satellite branches. The live input is RGB, PIL bilinear resized to 256 x 256, and ImageNet-normalized.

Camera profiles are in `config/cameras.json`. The simulated Pi profile is 66 degrees horizontal FOV at 640 x 480. On hardware, use the calibrated FOV/intrinsics for the **actual crop/readout mode**, correct distortion upstream, and measure the camera lever arm. The 1920 x 1080 native stream and a 4:3 simulator stream have different vertical coverage. The OAK-D RGB adapter is implemented for DepthAI v2; the nominal 69-degree setting is a placeholder requiring variant-specific calibration. Depth fusion is deliberately rejected until aligned range calibration and ground-clearance checks are implemented.

## Estimation and control

Macro retrieval returns up to five candidates from a persisted 512-d normalized FAISS cosine index. SIFT uses a 0.80 ratio followed by RANSAC; acceptance additionally requires spatial coverage, enough inliers, reprojection bounds, plausible footprint scale, map bounds, and agreement between independently matched candidates. LK image tracking supplies fresh image-based measurements between slower map registrations. Stale frames and tracking loss are rejected. Accepted position is sent as MAVLink ODOMETRY via MAVSDK MavlinkDirect; guidance uses SET_POSITION_TARGET_LOCAL_NED independently.

Map homography output is in **map pixels** and uses the fixed physical map scale. The dynamic formula `2 * AGL * tan(HFOV/2) / frame_width` measures **camera pixels** and is used for footprint validation. A nadir planar approximation and telemetry tilt correction remove the camera ray offset and lever arm. This approximation does not support DEM terrain or nonplanar structures. Barometer pressure gives relative altitude above the launch plane in the flat world; it cannot measure changing terrain height.

EKF barometric Z is zero at the initial vehicle height. The 5 m target is a 5 m climb above that height, about 5.2 m above the map plane in this Iris setup. Camera footprint calculations add the declared 0.2 m initial vehicle height. The evaluator subtracts Gazebo's settled launch height when comparing its altitude with EKF Z.

The first milestone fuses external XY position, barometric Z, and compass yaw. External velocity fusion is off because the system has no independently validated velocity stream. External yaw fusion is off because telemetry attitude is not an independent visual yaw estimate. `VISO_TYPE=3` follows current ArduPilot ODOMETRY guidance. Firmware-specific parameter files use `EK3_*`; the default 4.6.3 file uses `GPS1_TYPE`, while the separate legacy 4.5 file uses `GPS_TYPE`.

## Verify

For the physical experiment, see `docs/hardware/hardware_validation.md`. A portable source/assets bundle is built by `python3 tools/packaging/package_companion.py`. On the companion, install it with `bash deploy/install_companion.sh`, edit `config/companion.json`, and run `bash bin/localnav doctor`, `barometer`, or `shadow`. These hardware commands do not arm or guide the aircraft. The auto-arming mission is currently verified for SITL only; serial hardware URLs are rejected by that script until a firmware-specific flight integration is prepared.

```bash
python3 -m unittest discover -s tests -v
python3 tools/retrieval/benchmark_local_map.py
python3 tools/retrieval/evaluate_retrieval.py
python3 tools/sim/vm_camera_probe.py
```

`output/retrieval_hk.json` is measured on existing labeled HK queries. `output/local_map_benchmark.json` is a same-texture synthetic integration test and must not be described as independent accuracy validation. `output/vision.jsonl` contains actual vision timestamps, positions, scale checks, and uncertainty. `output/sitl_mission.json` contains waypoint and landing outcomes. Production readiness also requires independent truth, failure injection, measured fresh estimate rates, latency/dropout limits, camera calibration, and companion hardware measurements. See `docs/results/architecture_audit.md` and `docs/simulation/data_needed.md`.

The verification command exits successfully only when all five waypoint truth errors and altitude disagreements are below 0.5 m, visual horizontal p95 is below 0.5 m, visual rate is at least 4 Hz, no visual gap exceeds 1 second, and the mission confirms landing/disarm. The truth recorder is a separate evaluator; the controller never reads its output.
