> Written on 6 November 2026 and kept as a record. Labels name the intended reference photo. Frames without one are inside the grid with no visible crosshair. Earlier results below are historical diagnostics.

> Current scope (6 November 2026): work now uses labeler frames **365–452** only. Labels have been received. Start with **docs/results/grid_mapping_method_review.md** and **Open Selected Flight Review.cmd**; earlier full-video instructions below are retained for reproducibility.

# Step by step verification of the recorded grid flight and the X500

This guide turns the development proposal into a sequence of experiments. Start with the recording and nine photos. Move to the X500 only after the corresponding evidence is available. A successful offline localization result establishes one part of the framework; controlled flight also depends on estimator fusion, timing, sensors and loss handling.

## 1 Establish what the recording can tell us

The grid consists of nine tape markers at X and Y coordinates 0, 4 and 8 m. The lower-left marker is the origin. These are local axes; their compass orientation has not been measured. Z is up in the offline tools. ArduPilot's NED/FRD transforms are applied later, not guessed from the photographs.

The nine labeled photos show independent local patches around the markers. Their image centers are visibly different from the tape centers. A retrieved `p44` means the model prefers the reference photo around marker `(4,4)`. It does not establish that the camera was at `(4,4)`. One ground point in a photo cannot determine the entire image's metric mapping or the camera's pose.

The video has varying height and tilt, and long periods without a known reference patch. This is a test of two different capabilities: place matching when a reference is available, and motion estimation between references. The iPhone reference images and action-camera video also introduce a camera-domain change. A result on these local photographs is not a satellite-to-drone generalization result.

The original Windows Desktop copy failed its MP4 index checks. The replacement on drive E decodes successfully as HEVC, 3840 by 2160, approximately 59.94 fps and 240.98 seconds. The tools preserve the originals and write separate derived data. The valid input checksum is in the media audit. Keep the card or an intact archival copy; a drive letter may change later.

## 2 Reproduce the first offline pass

The supplied recording has already been processed. The commands below explain how the outputs were produced; you can watch the delivered results immediately. For another capture, create a separate experiment configuration and work directory so the original evidence stays intact.

Run commands from the repository root in PowerShell. This computer already has the required inference packages and project-local video/reconstruction dependencies. On another computer, install the project and its `video-verification` and `reconstruction` extras in an isolated Python environment. Do not copy a Windows Python environment onto a Pi.

The experiment settings are in `experiments/grid_20261105/project.json`. Set `video` to the intact recording if its location changes. The imported photos and their labels are in this experiment folder. `query_camera` remains null until a real calibration is available.

1. Audit the recording:

   ```powershell
   python tools/grid/verify_grid_video.py inspect
   ```

   Read `output/grid_20261105/media_audit.json`. The file must decode, have a valid container, and report the expected dimensions and duration. A filename and file size alone do not establish integrity.

2. Extract the first full-recording sample:

   ```powershell
   python tools/grid/verify_grid_video.py extract --fps 2
   ```

   The initial run saved 482 frames. Every selected frame is retained, including blur, stationary footage, takeoff and landing. Each record stores its decoded presentation timestamp, source frame index, resolution, sharpness and checksum. The manifest states whether extraction reached the end, stopped at a requested interval, hit a frame/disk limit or encountered a decoder error.

   Two fps is a manageable first analysis pass. It is not a demonstration of a 4 Hz flight estimator. For a denser frame benchmark, use a separate folder, for example `extract --fps 5 --name frames_5hz`. Motion tracking reads the original video at a separate higher processing cadence.

3. Build the gallery using the current paired model:

   ```powershell
   python tools/grid/verify_grid_video.py index --branch sat
   ```

   The original satellite branch encodes the independent reference photos. The drone branch encodes video queries. This reproduces the existing model contract. Both hashes and preprocessing are recorded. Existing simulation assets and their invented physical scale are not reused.

4. Run the model and geometric verification:

   ```powershell
   python tools/grid/verify_grid_video.py predict --name paired
   ```

   The query uses the existing RGB, PIL bilinear 256 by 256 and ImageNet normalization. FAISS ranks normalized 512-dimensional embeddings by cosine similarity. SIFT with the existing 0.80 ratio and RANSAC attempts to verify the retrieved candidates. Inlier count, inlier ratio, coverage, projected marker and decisions are retained.

   With the supplied data, a strong image match is recorded as `REFERENCE_MATCH`. A raw nearest neighbor with insufficient geometry is `COARSE_ONLY`. Neither supplies a metric camera pose. Calibrated query geometry plus a measured image-to-ground transform are needed for `CAMERA_POSE`. Exploratory uncalibrated geometry is labeled separately.

5. Produce the side-by-side replay:

   ```powershell
   python tools/grid/verify_grid_video.py render --name paired
   ```

   Open `output/grid_20261105/runs/paired/comparison.mp4`. Its time axis follows the recording; sampled images are held between updates. The initial rendering is 10 fps playback of 2 fps predictions. Orange is the retrieved reference label, purple is a geometrically verified reference, blue is reserved for a valid camera-center estimate, and green is a separate evaluation label when supplied. Stale or rejected states remain visible. Playback at 1x speed does not prove real-time inference.

6. Preserve the run before changing settings. Stage folders reject accidental reuse. Use a new run name and a separate experiment/gallery folder for another model or revised references. Never tune thresholds on the final held-out test and then report that same test as independent validation.

## 3 Score the AI retrieval first

We can test whether the embedding finds the right patch without having continuous camera-position truth. This is the quickest useful question to answer now.

1. Double-click **Open Grid Labeler.cmd** in the `launchers` folder. The server and labeling page open automatically.
2. All frames and nine photos load automatically. Your changes save to the experiment folder and resume when you reopen the page. No file picking is needed. Use **Compare** to enlarge a reference beside the video frame.
3. Choose ten obvious frames spread through the moving flight. For each, select every reference patch that is genuinely visible and mark the label reviewed. A visible tape marker makes identification easier, but a recognizable overlapping patch also counts. The model's predicted ID should not determine your label.
4. If the frame is between all mapped patches, mark no reference patch visible. If blur or ambiguity prevents a defensible label, leave it unreviewed and record why in your notes. Do not force one of the nine classes onto every frame.
5. Wait for **Saved on this computer**. The labels are already in the experiment folder. Score them later with:

   ```powershell
   python tools/grid/verify_grid_video.py score-retrieval --name paired --labels labels.json
   ```

6. After checking the ten-label workflow, expand to at least 100 defensible positive labels and 20 out-of-coverage or unusable cases if the recording contains them. Spread them across positions, headings, lighting and temporal blocks. Report the actual count if the recording cannot supply this many; do not duplicate adjacent frames to manufacture independent trials.
7. Report Recall at 1, 3 and 5, the confusion cases and geometrically verified false acceptances. Nine references form a small gallery: with one correct label, a random top five already succeeds 5/9 of the time. Prioritize Recall at 1 and inspect errors. The code records exact label/sample timestamps and rejects a different extraction manifest.
8. As a controlled ablation, build a separate `--branch drone` gallery and predict under a new run name. This tests whether same-domain embeddings work better for phone-to-action-camera imagery. Select the preferred approach using validation blocks, then score untouched blocks. A favorable same-domain result would not verify the original satellite branch for a new satellite map.

This stage can identify a weak encoder, an inadequate reference gallery, and geometric false matches separately. It establishes no flight-control or continuous-position claim.

## 4 Test the motion between reference patches

Your observation about the gaps is correct: sparse reference photographs cannot supply an absolute match in every frame. We need a continuous local motion estimator and occasional map corrections.

Run:

```powershell
python tools/grid/track_grid_motion.py
```

The first pass processes the original recording at 10 Hz with a 640-pixel longest edge. It detects image features, tracks them forward and backward using pyramidal Lucas–Kanade, rejects inconsistent tracks, and fits a RANSAC planar homography. A usable update needs at least 25 spatially distributed inliers, at least 65 percent geometric consistency and at least 10 percent image coverage. It uses no future frame, GPS, IMU, assumed altitude or model position.

Watch `output/grid_20261105/motion/motion/motion_replay.mp4`. Green dots are tracked features. The right-hand path is the image-center projection in a common local plane. Coordinates are image pixels within each segment. This homography can mix camera translation, rotation and changing height; it is not a metric camera trajectory. Tracking loss creates a separate segment, and the video does not join that gap with a straight line.

Read `summary.json` and `motion.jsonl`. Measure valid-track fraction, consecutive tracking duration, the number and location of resets, and processing time. Review takeoff/flight/landing separately. A quiet lens-on-ground opening can otherwise dominate a favorable tracking percentage. Predeclare those time intervals and keep full-recording counts alongside flight-only counts.

If tracking fails, use a controlled comparison: increase cadence to 20 or 30 Hz, preserve more image detail, inspect blur/exposure, and compare a stronger feature matcher. Change one variable at a time on validation intervals. A new run can be made with `--fps 20 --max-edge 800 --name motion_20hz`. Do not relax consistency thresholds merely to obtain a smooth-looking path.

The onboard framework ultimately needs metric visual odometry or visual-inertial odometry. With a monocular camera alone, absolute scale is not observable without additional metric information. A known plane, surveyed map geometry, aligned depth or a synchronized inertial estimator can provide constraints. A barometer is useful for vertical state, but it does not by itself resolve every tilt/scale ambiguity or measure terrain clearance.

## 5 Attempt a visual 3D reconstruction

Run the provided COLMAP CPU pipeline:

```powershell
python tools/grid/reconstruct_grid_video.py reconstruct --start 55 --max-images 180 --max-runtime 480
```

The first experiment selects up to 180 frames after 55 seconds to investigate the moving portion, while the model test keeps the full recording. This interval is a reconstruction experiment, not a relabeling of flight truth. The script extracts and matches SIFT features across neighboring views, triangulates scene points and jointly refines camera poses and scene geometry with bundle adjustment. It uses no GPS or assumed 1.5 m altitude.

Open `output/grid_20261105/sfm/pilot/viewer.html` when reconstruction succeeds. Drag to orbit, scroll to zoom and switch to top view. The point cloud represents visible surfaces and the line represents registered camera centers. `sparse.ply`, the COLMAP model, `camera_path.csv`, `scene.json`, `attempt.json` and `result.json` preserve the underlying data. Unregistered frames remain gaps and separate components remain separate.

Three limits matter. The first output has arbitrary monocular units, not meters. This is an offline algorithm that uses later views to improve earlier poses, not a real-time flight estimator. Mostly flat pavement will mainly reconstruct a plane; a visually rich 3D building model needs viewpoints of actual three-dimensional structure. Low parallax, motion blur, repeated tiles and changing electronic stabilization can prevent a reliable reconstruction.

To establish scale and orientation:

1. In the annotation page, click a given tape marker in at least two well-separated, sharp frames that belong to the reconstructed component. Use the exact point ID. Several almost identical views provide weak triangulation.
2. Use at least three noncollinear markers as fit controls. For example, use three corners if they are visible in the model. Reserve additional markers as held-out checks; do not use all nine for fitting and then claim nine independent checks.
3. Download `sfm_controls.json`, save it in the experiment folder, and run:

   ```powershell
   python tools/grid/reconstruct_grid_video.py align --controls sfm_controls.json
   ```

4. Inspect `viewer_metric.html` and `alignment.json`. The script triangulates the observed controls and fits one proper 3D similarity to the surveyed grid. Check residuals on the withheld markers, uncertainty in the marker survey, whether the plane is distorted, and whether the path has gaps.

A reconstruction aligned to those markers is a useful visual diagnostic and a route to a map. It is not independent ground truth for a localization method using the same images and calibration. To test localization against a reconstructed map rigorously, build the map on a separate capture, freeze it, then localize a new flight against it.

## 6 Establish actual camera position accuracy

Choose one defensible reference method before claiming a camera-position error in meters.

- **Surveyed-marker camera pose:** calibrate the actual query recording mode, then manually annotate four or more spread, noncollinear ground controls visible in the same frame. OpenCV PnP estimates the camera center from their known coordinates. The annotation page exports a separate marker file. `truth --annotations query_marker_annotations.json` creates evaluation labels and `score --truth truth.json` scores exact labeled samples. This shares camera/calibration errors with the estimator and only covers frames with enough visible controls.
- **Independent reference system:** use an independently logged RTK/motion-capture/total-station or external camera reference, align it to the grid, measure uncertainty and synchronize time. Ground-truth positions must stay outside the estimator and control data path. A consumer GPS trace cannot establish submeter accuracy without characterized reference uncertainty.

At this height, four of the markers spaced 4 m apart may never be visible in a single frame. In that case, do not invent PnP labels. Add closer surveyed controls, a measured local calibration target, a surveyed overlapping map, or an external reference for the next capture. Measuring paving slab pitch and local corner coordinates can help construct a planar map, but each reference photograph still needs an unambiguous orientation and control mapping. A fixed meters-per-pixel guessed from approximate phone height is insufficient.

Camera calibration is for the actual sensor, focus, resolution, crop and stabilization mode. Do not use the Pi's nominal FOV for the action camera or phone. The existing checkerboard utility exports the supported pinhole JSON. Fisheye video needs appropriate fisheye calibration/rectification first. An electronically stabilized clip may have changing crops or warps, which violate a single fixed camera model. Resolve the exact action-camera identity and mode before interpreting self-calibrated 3D poses as measured positions.

Report horizontal p50, p95, RMSE and maximum error on accepted estimates, alongside acceptance coverage, rejected/invalid frames, wrong accepted locations and dropouts. Never report a low p95 after silently discarding failures. The initial pilot gates in the configuration are proposed evaluation targets: 100 labeled positive frames, 20 negative frames, 80 percent labeled coverage, p95 at most 0.5 m and at most 1 percent accepted fixes over 1 m error. Meeting these on one recording is not aircraft approval or proof of broad reliability.

## 7 Build the continuous estimator before guidance

The eventual data path is camera and synchronized IMU into local motion estimation, map retrieval plus geometric registration into intermittent absolute fixes, an outlier/uncertainty supervisor into the flight-controller estimator, and a separate mission controller into position targets. Motion estimation and map fixes are correlated if they share features; do not treat them as fully independent high-confidence measurements.

An absolute fix should initialize or correct a local trajectory only after its geometric consistency, map bounds, plausible motion and measurement age pass. Between fixes, uncertainty grows. A reset must carry a reset counter and a defined coordinate transform. Loss must lead to a documented fallback with pilot takeover; stale positions must not be repeated indefinitely as fresh odometry. Avoid sending a newly snapped map position directly into motor control.

For a first ROS-free onboard estimator, evaluate one maintained native visual-inertial candidate or a suitably constrained planar camera/IMU estimator on a recorded synchronized X500 dataset. Keep MAVSDK-Python as the autopilot link. Do not port the offline COLMAP bundle-adjustment job onto the Pi and assume that makes it suitable for control. Benchmark the complete estimator at sustained temperature, including acquisition, decoding, tracking, absolute updates, uncertainty and MAVLink transport.

## 8 Progress to the existing X500 in small gates

| Stage | Action | Evidence needed before the next stage |
|---|---|---|
| Aircraft baseline | Identify the exact X500 flight controller and installed firmware, save parameters and logs, confirm a normally functioning pilot-controlled aircraft | Board/build identity and a repeatable manual baseline |
| Bench camera and power | Fit the Pi 5 and rigid downward camera mount, measure lever arm, calibrate the final camera mode, test power under inference load | Clear undistorted imagery, stable power, no thermal throttling, measured frame timing |
| Barometer bench test | Record stationary warmup/drift with companion off and on; lift a measured height while disarmed and return | Correct sign, repeatable step response, noise/drift quantified against a height reference |
| Height control baseline | Have the pilot verify short normal altitude-hold flights, logging barometer, controller height and an independent height reference | Acceptable height response under rotor airflow; terrain clearance not inferred from barometer alone |
| Shadow estimator | Record camera, IMU, attitude, barometer and timestamps on the X500 while the pilot flies; estimator logs only | Independent localization/motion error, coverage, latency, gaps, resets and Pi performance measured |
| Simulator faults | Replay representative camera loss, frozen frames, wrong-map matches, delayed messages and estimator resets | Defined detection and fallback behavior, with logged outcomes |
| Controller bench fusion | On the identified firmware, verify external-nav messages, coordinate transforms, EKF origin, source selection, innovations and normal prearm checks | Proof of reception and fusion from flight-controller logs; parameter presence alone is insufficient |
| Bounded supervised hover | Run a limited hover with fresh accepted external navigation and tested pilot takeover | Independent position/height errors, no unexplained jumps and defined loss response |
| Short waypoint sequence | Add one small movement, then a short square, preserving all failed attempts | Repeatable position/height tracking and landing inside preregistered limits |
| Repeated validation | Repeat across days, headings, altitude bands, lighting and different mapped areas | A declared operating envelope and failure statistics, not a single attractive video |

Keep normal arming checks. GNSS-disabled flight needs a valid alternative state estimate and correct initialization; disabling checks does not supply either. Verify that GNSS updates do not enter the active navigation source during the scored test, using configuration and flight logs. An independent GNSS logger can still be used for evaluation if it is isolated from control. No RF jamming is needed for these tests.

To establish that a mission followed its intended route, preserve the planned waypoint order, target heights, hold times and tolerances alongside the commanded and measured flight logs. The nine survey coordinates do not by themselves specify that route. Score actual distance from each target, continuous time inside its tolerance, height error, path error, estimator outages, mode changes and the landing/disarm outcome. Camera video alone cannot establish which navigation sources the flight controller fused or whether autonomous commands caused the observed movement.

Save FC logs for future experiments. They are not essential for today's offline image test, but they are needed to inspect timing, attitude, IMU/vibration, barometric behavior, EKF fusion and the actual flight response. For synchronization, create a visible recorded event with a logged companion timestamp or a hardware trigger, and measure clock offset and latency rather than aligning tracks until they look similar.

The existing hardware package has diagnostics, barometer logging, capture/calibration and shadow commands. The auto-arming launcher remains a simulation launcher. Physical guidance is a later firmware-specific integration after these gates. There is no need to rebuild the second unavailable aircraft for this plan.

## 9 Decide what to improve from the failures

| Observed problem | First investigation |
|---|---|
| Correct patch absent from all nine photos | Improve map coverage with an overlapping independent survey, not encoder tuning alone |
| True reference found by exhaustive geometry but missed by retrieval | Compare current paired and drone-branch embeddings, then consider domain adaptation |
| Nearest neighbor looks plausible but geometry fails | Inspect view overlap, distortion, exposure and repeated floor patterns |
| Geometry accepts the wrong location | Add hard negatives, spatial coverage/ambiguity checks and independent error labels |
| Tracking breaks during fast movement | Increase temporal sampling, measure blur/exposure and test stronger matching on the same held-out interval |
| Smooth motion with growing position error | Verify metric scale, tilt/height constraints, loop/map corrections and uncertainty growth |
| Correct positions arrive late on the Pi | Profile the complete timestamped pipeline and discard stale work; measure sustained load before changing computers |
| Flight is unstable despite correct offline estimates | Inspect synchronization, transforms, lever arm, reset handling, EKF innovations and control response |

Freeze a baseline, change one factor, score the same validation blocks, and then test a new recording. Retain one final dataset the team does not tune against. The added value is a framework that detects its own limits and produces reproducible evidence for each claimed capability.

## Sources for the implementation choices

- OpenCV camera pose and planar PnP: https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html
- COLMAP structure from motion and PyCOLMAP: https://colmap.github.io/ and https://colmap.github.io/pycolmap/index.html
- COLMAP camera models and calibrated pixel conventions: https://colmap.github.io/faq.html
- ArduPilot external navigation message/fusion requirements: https://ardupilot.org/dev/docs/mavlink-nongps-position-estimation.html
- FFmpeg MP4 container/index behavior: https://www.ffmpeg.org/ffmpeg-formats.html

These references describe algorithms and interfaces. The project's recorded outputs establish what was actually exercised on this dataset.
