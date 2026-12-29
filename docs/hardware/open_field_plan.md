# X500 open-field square, yaw and map-correction test

Keep Here3 GPS available for the collection flight. The existing square provides a steady-heading motion baseline. A separate turn isolates yaw. The Ground Station analyzes the copied recordings offline and scores the visual estimates against logged raw Here3 positions and, when supplied, independent measured positions.

## Lay out the map first

1. **Measure an 8 × 8 m starter patch** on reasonably flat ground. Put the origin at the lower-left corner in your field sketch. Measure both axes and record which way the aircraft's nose points at launch. Treat the sketch as local coordinates. The existing square follows the launch heading, so align the nose with the sketch's +Y line if you want its nominal corners to match the diagram.
2. **Place distinct, matte ground markers** at measured positions. The nine numbered positions below are an example. Label each with a unique visual ID or pattern and record its center and corner coordinates. Square tags with a measured side length can help check map registration. Measure and photograph their actual locations if you move any of them. Use flat, secured materials and leave clear space for takeoff, landing and pilot takeover beyond the mapped patch.
3. **Add trackable texture between the markers.** From the intended camera height, each image along the route should contain spread-out corners, dark/light boundaries and irregular detail. Place different patterns in the spaces between landmarks if the grass looks uniform. Check both the center and edges of the camera image. Avoid one repeating checkerboard or identical crosses over the whole patch. That makes distant places look alike and can produce a plausible match in the wrong location.
4. **Size the landmarks for the highest capture.** With the standard 66° lens and a 640 px-wide analysis image, a feature roughly 0.4 m wide at 5 m, 0.8 m at 10 m or 1.2 m at 15 m spans about 40 pixels in a level frame. Use those sizes as a starting point, with a distinct asymmetric design and several separated corners per landmark. Have the pilot check a saved frame at the intended height. Short exposures and a rigid fixed-focus mount make the smaller details easier to track. [Raspberry Pi camera specifications](https://www.raspberrypi.com/documentation/accessories/camera.html)

```text
  Local Y ↑    8 m × 8 m starter map

     8  ┌───────────────────────────┐
     7  │   #7        #8        #9   │
     5  │         B ─────→ C        │
     4  │   #4    ↑   #5   ↓   #6   │
     3  │         A ←───── D        │
     1  │   #1        #2        #3   │
     0  └───────────────────────────┘ → Local X
        0   1     3   4    5   7   8
```

The four route points in metres are A `(3,3)`, B `(3,5)`, C `(5,5)` and D `(5,3)`, then back to A. The nine locations give you measured landmarks for the starter patch. The replay uses continuous coordinates. At 15 m, the camera footprint is about 19.5 m across before accounting for the route, tilt or yaw. Widen the mapped area around the route and takeoff point for higher passes. Agree on the operational flight boundary with the pilot and the lab.

| Camera height above ground | Approximate image width at 66° | Starting map size for a short, centred test |
|---|---:|---:|
| 2 m | 2.6 m | 8 × 8 m |
| 5 m | 6.5 m | 15 × 15 m |
| 10 m | 13.0 m | 25 × 25 m |
| 15 m | 19.5 m | 30 × 30 m |

Use these map sizes as starting estimates for a short test in the centre. Include extra coverage for longer paths, camera tilt and yaw. Check the actual saved footage and its calibration. At 15 m, the frame will extend beyond a starter patch on every side.

### Collect the reference pictures separately

- Make a separate overlapping map pass with the same downward camera mount, resolution and fixed focus as the evaluated run. Photographs can be collected by hand with a rigid camera fixture at a measured height where practical. For replay, fix the camera to the body and record the clockwise angle from the nose to the top of the image. A stabilizing gimbal changes that angle and the camera tilt independently of the logged Pixhawk attitude.
- Aim for about **75% overlap** along and between passes as a starting capture target. For a measured footprint of 3 m × 2 m, this means spacings of about 0.75 m and 0.50 m respectively. Include the edges, identifiable control points and different view headings where the image matcher will need them.
- Keep original images and a map sketch marking the measured landmarks. Freeze the reference set before reviewing the square. Use only the separate square and turn recordings for evaluation. Measure some checkpoints that are held out from map fitting. Here3/Pixhawk estimates are useful for comparison, with independent measurements needed to establish actual error.

## Record the baseline

Use the current Ground Station package and its existing connection to `geolocalization-dev` on the Pi. Enter the measured fixed lens position on the **Flight deck**. Use the lab's normal preflight and checkout procedure and have the pilot keep the transmitter. The prior incident capture ends before the mode-change event. Review the Pixhawk `.BIN` and verify pilot takeover with the lab before returning to live GUIDED. [ArduPilot onboard log fields](https://ardupilot.org/copter/docs/logmessages.html)

| Pass | What to do | What it tells us |
|---|---|---|
| Props-off camera and yaw check | In **Bench and capture**, enable **Include disarmed images in Camera + FC**, then start **Camera + FC**. Hold still for the baseline. With the camera mount rigid and the lens pointed down over a textured patch, turn the fixture slowly left, hold, return, then turn right. Keep its position as steady as possible. Mark these times on the recorder clock. | Image rotation direction, yaw sign and approximate lag on a known motion. Also check focus and raw gyro delivery. |
| Square | Fly the four legs at one steady heading and height. Start with a pilot-controlled checkout and **Camera + FC**. For the existing supervised GPS-backed square, choose **Flight deck → Prepare yaw / IMU square**. Its 2 × 2 m route uses a height relative to launch and checks recording and telemetry load before asking for takeoff confirmation. | Translation between landmarks, drift on each leg and coverage through the corners. |
| Deliberate yaw | Record a separate pilot-flown **Camera + FC** pass with GPS available. If the pilot can hold over the textured patch safely, include a short stationary hold, slow left and right turns with pauses, and another hold. Note the recording times of those segments. | Rotation gets its own test interval. Holding heading on the square alone may produce too little yaw to validate the comparison. |
| Higher pass | With the pilot flying and **Camera + FC** recording, collect a separate constant-height pass at each approved height you can repeat. Start with the low pass and increase height only within the lab-approved field. Include a route across several distinct landmarks at each height. | How image coverage, detail, height estimates and map-fix frequency change between the 5–15 m recordings. |

Set the **Camera + FC** duration long enough for the pass and final hold. Leave the disarmed-image checkbox clear for a flight unless you need prelaunch images. **Prepare yaw / IMU square** saves prelaunch images and frames through mission exit. Keep at least five seconds stationary before takeoff for the pressure baseline. Record measured height above the surface separately from the flight deck’s height above launch. ST specifies up to 2 m for the VL53L0X, so use pressure-derived height or a measured constant height for those higher passes unless a different rangefinder has been checked at that distance. [VL53L0X datasheet](https://www.st.com/resource/en/datasheet/vl53l0x.pdf)

## Copy and check before leaving the field

1. Use **Files and logs → List Pi sessions → Copy selected**. Look under `guided` for the yaw / IMU square and `datasets` for the bench or pilot-flown passes. Copy each entire folder. Export the matching Pixhawk `.BIN` and parameter backup separately.
2. Check for `frames/`, `frames.jsonl`, `telemetry.jsonl`, `camera_configuration.json`, `session.json` and `summary.json`. The camera requests *1280 × 720 at 20 fps*. The yaw square requests *20 Hz attitude and quaternion, 25 Hz RAW_IMU, 10 Hz SCALED_IMU and 4 Hz GPS_RAW_INT*, plus range when configured. Camera + FC also requests 20 Hz attitude and 4 Hz GPS_RAW_INT. Check the observed rates and queue drops, and look for `frames_with_raw_gps_fix` and `frames_with_downward_range` in the capture summary. The replay counts receiver fixes once, even when the same fix is attached to several images.
3. Run the offline comparison below against the copied folder. Start with the props-off turn or a near-level turn interval, where body yaw and image rotation are easiest to compare. Send the comparison CSV and summary along with the raw data. `yaw_deg` is the Pixhawk's estimated heading. `body_z_rate_deg_s` is its reported body angular rate. `imu_zgyro_raw` is the original gyro field. The raw log retains all delivered accelerometer and gyro axes and the FC timing fields. [MAVLink inertial and attitude messages](https://mavlink.io/en/messages/common.html#ATTITUDE)

In PowerShell on the laptop, change `$session` to the downloaded session folder containing `frames.jsonl`. Go to the source project folder before running the checker.

```powershell
Set-Location 'C:\path\to\gps-denied-drone-navigation'
$session = 'C:\path\to\copied\yaw-square-session'
& "$env:USERPROFILE\anaconda3\python.exe" .\tools\check_x500_yaw_flow.py $session
```

Add `--start-s 12 --end-s 25` to compare a particular turn on the recorder clock. The tool prints the output directory containing `yaw_flow.csv` and `yaw_flow_summary.json`. It uses the existing optical-flow tracker, wraps heading differences at ±180°, and starts a new comparison after a timing or state gap. Positive body yaw should give image rotation of the opposite sign for the rigid, downward camera. Use a stationary turn to check this assumption before interpreting flight residuals. Missing and stale samples stay blank. The comparison uses Pi receipt timing. The recorded camera `SensorTimestamp` and Pixhawk clocks are available for later clock and delay calibration. [Picamera2 timing and metadata](https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf)

## Run the position replay

1. **Prepare the map.** In **Files and logs → Analyze field recording → Prepare map**, select a clean, separate reference image and enter its measured east–west and north–south dimensions. Confirm north up and east right for a ready-made orthophoto. For a single photo of flat ground, use a controls CSV with `u_px,v_px,north_m,east_m`. Use at least four measured points spread across the image, with north and east measured in metres from the map centre. Use the image size and pixel orientation as stored. Measure extra checkpoints to check alignment outside the points used to build the map. Keep `map.json` and `orthomosaic.png` together. Surveyed map-centre latitude and longitude enable absolute Here3 comparisons. A local map still gives relative GPS scoring and can be scored absolutely against an independent local reference.
2. **Pick one copied flight session.** Choose the folder containing `frames.jsonl`, select `map.json`, and add the camera calibration JSON if available. Choose `range` for a validated downward rangefinder, `pressure` for flat ground with a stationary pressure baseline, or `constant` and enter a measured AGL for a steady-height pass. The pressure option uses raw barometer pressure and the height of the parked camera. It can drift. Estimated Pixhawk position and GPS altitude are held out of the replay estimator.
3. **Use consistent axes and timing.** Enter the camera’s clockwise yaw offset relative to the nose. Enter a measured start north/east if you have it for the *first frame with usable height and attitude*. This permits a fair absolute comparison of the two flow-only paths. Use the stationary turn to check the clock offset before scoring a held-out pass. The default is zero additional offset and the replay labels its timing as approximate.
4. **Start with whole-map search.** The report shows uncompensated flow, attitude-compensated flow, and flow with map corrections. Each attempted match requires distributed RootSIFT correspondences, robust geometry, and a physically plausible planar camera pose. Two map poses must agree with the motion path before a correction is applied. A tracking or correction gap stays visible in the plots.
5. **Compare the larger-map search on the same frames.** Select `tiles` to check all overlapping windows, then select `cnn` to check just the highest ranked ones. For the 5–15 m recordings, start with 8, 16 and 24 m window widths. For a 2 m recording over the starter patch, try 4 and 6 m. Enter the same widths in both runs. For CNN search, select the project’s `onnx` folder containing `drone.onnx`, `sat.onnx` and their matching `export.json`. The app computes the reference features once per run. Try RANSAC and MAGSAC separately with the same search settings to compare their effect.
6. **Save the evidence.** Keep `index.html`, `trajectory.csv`, `summary.json` and the score CSVs together. The CSV records candidate windows and scores, fit outcomes, which source anchored the position, and how old that anchor is. The report gives time to first visual lock and per-frame timings measured on the replay computer.

For a PowerShell replay in the project folder, use the working Python environment for OpenCV and NumPy. This example uses a measured constant-height pass.

```powershell
python .\tools\review_x500_navigation.py "C:\path\to\copied-session" --map "C:\path\to\map.json" --height-source constant --agl-m 5
```

Add `--map-search cnn --tile-widths-m 8 16 24 --top-k 5 --robust-fit magsac` for the CNN comparison. The CLI uses the project’s `onnx` folder by default. Use `--map-search tiles` to check the same windows without ranking. The Windows app includes the ONNX runtime. Copy the project’s model files separately if using CNN search on another device.

## Decide where to spend the camera budget

1. **Run a Pi Camera Module 3 comparison first.** The older 10 November indoor recordings had median exposures of about 25–30 ms while armed. In daylight, open **Bench and capture → Camera only**. Compare one recording with **Exposure** blank and one requesting **2000 µs** at the same focus and with repeatable movement. Start with gain 1 and check brightness and the measured exposure in the capture metadata. Use **Camera + FC** for the matching telemetry captures. Log frame timing and dropped frames, then compare sharpness, surviving flow tracks and verified map fits. Recheck in the lighting you plan to use.
2. **If the image bends or smears even after testing the mount and exposure, borrow or demo a global-shutter camera.** Compare the same target at the same working distance and a similar field of view. A global shutter removes the row-by-row distortion. Short exposures still matter for motion blur, and stable mounting matters for vibration. The ELP AR0234 model on the BOM uses a 2.8–12 mm adjustable lens. Test the exact lens, Linux capture, sustained rate and manual exposure on the Pi before buying. The current field recorder uses Picamera2. A USB model needs a compatible capture and timestamp path. [ELP manufacturer specifications](https://www.elpcctv.com/elp-1200p-120fps-global-shutter-usb30-camera-high-speed-720p-200fps-with-manual-cs-2812mm-lens-p-736.html)
3. **If you need a lower-cost global-shutter trial, consider an OV9281 monochrome module.** Its 1280 × 800 images are suitable for testing grayscale SIFT and flow. Evaluate CNN matching separately if you change from color to monochrome. Confirm the exact model, lens, Pi 5 and OS support, and the delivered price before ordering. [Arducam OV9281 USB option](https://www.arducam.com/blog/product/arducam-100fps-global-shutter-usb-camera-board-1mp-ov9281-uvc-webcam-with-low-distortion-m12-lens-without-microphones/)
4. **Buy stereo or more compute when the data identifies that need.** The original OAK-D uses global shutter for the monochrome stereo pair and rolling shutter for its centre color camera. Its documented ideal stereo range is roughly 0.8–12 m. An Orin provides more inference headroom at higher power. Benchmark the Pi with your own data after you confirm good images and matching. [Luxonis OAK-D specifications](https://docs.luxonis.com/hardware/products/OAK-D) · [NVIDIA Orin Nano Super specifications](https://marketplace.nvidia.com/en-us/enterprise/robotics-edge/jetson-orin-nano-super-developer-kit/)

## Score the sub-5 m goal

- **Here3 is the first comparison.** Its standalone 3D fix specification is 2.5 m. A nearly 5 m disagreement can contain appreciable receiver error, and a 2 × 2 m route is small compared with that uncertainty. Record GPS fix type and reported horizontal accuracy. Use a larger measured route for repeatability where the pilot and site permit. [CubePilot Here3 manual](https://github.com/CubePilot/cubepilot-docs/blob/master/here-3/here-3-manual.md)
- **Use independent positions to establish accuracy.** Provide the CSV headers `seconds,north_m,east_m` with synchronized camera positions in the measured map coordinate system. Suitable options include a survey-grade reference or calibrated independent video observations. Compare error at matching timestamps across the methods. Report median, p95, worst error, coverage and the longest untracked span. Use `p95 < 5 m` with at least 90% coverage on the independent samples as a research target across separate passes. Any unexplained position jump deserves its own review before visual position is used for control.
- **Use the combination to test for improvement.** MAGSAC makes the individual image registration more robust to inconsistent correspondences. NaviLoc shows why checking consistency over the trajectory helps. Its authors reported 19.5 m mean error on their 50–150 m aerial-to-satellite benchmark. The replay tests a simpler version of trajectory consistency on a different, measured field map. [MAGSAC++](https://openaccess.thecvf.com/content_CVPR_2020/html/Barath_MAGSAC_a_Fast_Reliable_and_Accurate_Robust_Estimator_CVPR_2020_paper.html) · [NaviLoc](https://www.mdpi.com/2504-446x/10/2/97)

## Decide whether the collection is ready for revision

- The reference images cover the whole test footprint, and the separate square and turn folders contain sharp timed frames plus yaw and IMU samples across their useful intervals. As a collection target, aim for at least **90% of frames in each useful interval** to have fresh yaw and IMU. Inspect the actual gaps and recapture the affected segment if a leg or turn is missing.
- Check both yaw directions, the level stationary hold and all four legs. A turn comparison helps diagnose rotational compensation. A fixed-heading square is the main baseline for drift and location accuracy. Record an independent endpoint/position reference whenever possible, along with your measured landmarks.
- Compare three offline results on the held-out flight: image-only optical flow, rotation-compensated flow, and the same motion estimator corrected by accepted map matches. Examine drift against independent measurements, match failures, and the longest gaps without a trustworthy location. Keep the same test images and measurements when comparing revisions.

### What the simulation should verify

Treat takeoff to height, the LOITER hold, and subsequent GUIDED movement as a separate simulation test. The mode tells you what the controller is trying to do. The estimator logs tell you which measurements it used. Test map acquisition and loss of texture on recorded or simulated camera data and use independent simulator truth or measured positions to score the estimate. Keep the replay and its first-lock checks available when the mode sequence changes so that you can see which stage failed. [ArduPilot flight modes](https://ardupilot.org/copter/docs/flight-modes.html) · [ArduPilot optical flow and rangefinder checks](https://ardupilot.org/copter/docs/common-optical-flow-sensor-setup.html)

### Middleware decision

Keep MAVSDK for Pixhawk telemetry and use the existing recording format to replay the same images and measurements. ROS 2 can help if the project needs several independently running sensor nodes, standard coordinate transforms or `rosbag2` datasets. A ROS 2 timestamp synchronizer pairs measurements using their reported times. Camera and IMU clocks still need checking, and the vision algorithms still need benchmarking. [MAVSDK Python](https://mavsdk.mavlink.io/main/en/python/quickstart.html) · [ROS 2 message filters](https://github.com/ros2/message_filters/blob/rolling/doc/index.rst) · [rosbag2](https://github.com/ros2/rosbag2)
