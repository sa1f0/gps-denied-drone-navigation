> Written on 6 November 2026 and kept as a record. Labels name the intended reference photo. Frames without one are inside the grid with no visible crosshair. Earlier results below are historical diagnostics.

# Mapping choice for the selected grid video

Reviewed 6 November 2026. Work is restricted to **labeler frames 365–452**, inclusive: 182.015–225.509 seconds, sample IDs 364–451. These are sampled frames at 2 Hz, not source video frame numbers.

Start with the **2D reference-grid viewer**. It displays the nine measured marker coordinates, actual reference photographs, the selected video frames and the user's marker clicks. It does not interpolate an aircraft path from marker sightings.

## What was actually tested

The frozen paired ResNet baseline and a same-encoder gallery ablation were scored against two immutable human-label snapshots. The latest autosave contains 38 positive queries, 47 negative queries and three unreviewed frames within the interval. The original exported labels have 36 positives, 48 negatives and four unreviewed frames. The originals remain unchanged.

On the latest snapshot, the paired model ranks a correct reference first in **5/38 queries (13.2%)**. Encoding both the phone-photo gallery and the video with the drone branch gives **16/38 (42.1%)**. No model was trained or fine-tuned for this comparison. This is an exploratory domain ablation, not an independent final benchmark or a metric position estimate. Choosing a method on these labels means that a separate flight must be reserved for final testing.

The nine-reference task is small, neighboring frames are correlated, and accepting any of five candidates is lenient. Report top-one results, rejection behavior and geometry separately. A reference-photo label identifies a patch, not the camera's exact XY position. Negative labels may also reflect whether the tape itself is visible rather than whether any part of its surrounding reference patch overlaps the image.

There are six recognition/click disagreements in the latest snapshot. Three consecutive frames (439–441) have p84 pixel annotations but p80 recognition labels. Frame 440 visibly has a green/black cross, consistent with the p84 reference. The other disagreements involve clicked markers in rows without a positive recognition label. These are flagged in the viewer and JSON rather than silently relabeled. Treat accuracy differences at this sample size cautiously.

CPU COLMAP on this interval registers **46/88 frames** in the largest of **three disconnected components**, with 16,267 sparse points and a mean reprojection error of 0.433 pixels. Low image reprojection error does not prove correct metric geometry, complete coverage or accurate navigation. The action-camera intrinsics are estimated, electronic stabilization is unknown and no synchronized inertial data was used.

A separate planar experiment connected all 88 sampled views using SIFT matches, forward/backward optical flow and five short bridges composed from measured 10 Hz visual-motion increments. Every increment used for a bridge lies between endpoints in the selected interval. The global homography fit used only p00, p08, p80 and p88 as fitting controls; all observations of p04, p40, p44, p48 and p84 were withheld from coordinate fitting. The image graph used natural features independently of marker IDs. The output includes transparent pixels for unobserved areas.

That planar experiment **failed**: 17 withheld observations have RMSE **2.94 m**, 95th percentile **4.46 m**, maximum **4.46 m**, against a provisional 0.50 m map-check target. The optimizer also reached its evaluation limit. The fitted corners are within millimeters because the optimization is constrained there; that is not validation. The distorted image is retained only as a diagnostic. No surveyed orthomosaic or metric camera trajectory has been established. Possible contributors include accumulated projective drift, off-plane matches on poles/canopies, lens distortion, variable stabilization and limited overlap; these are hypotheses, not separately proven causes.

## Method decision matrix

| Method | Useful output | Fit to this footage and next step | Compute / deployment implication |
|---|---|---|---|
| **OpenCV planar mapping** | Ground-plane image mosaic or direct reference registration | Good simple baseline for flat pavement. Our global mosaic currently fails withheld controls. Use the clean grid diagram for review; retain the failed mosaic for debugging. | CPU implementation already added. Offline global optimization is not the onboard estimator. |
| **OpenDroneMap / WebODM** | Orthophoto, textured model, point cloud and survey products | **Preferred next mapping workflow after a deliberate overlapping capture.** It supports GCP observations and camera calibration. A GUI alone will not repair disconnected image geometry. [GCP documentation](https://docs.opendronemap.org/gcp/), [capture guidance](https://docs.opendronemap.org/flying/). | Workstation or VM mapping stage. ODM is AGPLv3; account for its copyleft terms if integrating or providing a modified service. [License](https://github.com/OpenDroneMap/ODM/blob/master/LICENSE). |
| **COLMAP** | Calibrated sparse structure, camera poses, dense reconstruction pipeline | **Preferred classical diagnostic now.** Its capture guidance emphasizes visual overlap, varied texture and sensible video subsampling. The current run is sparse and incomplete; adding a viewer or mesh does not connect missing sections. [Tutorial](https://colmap.github.io/tutorial.html). | CPU sparse run completed. COLMAP itself uses a BSD license; dependencies have their own terms. [License](https://colmap.github.io/license.html). |
| **MASt3R-SLAM** | Dense visual SLAM using learned reconstruction priors; calibrated or uncalibrated input | Strong research comparison for difficult image-only sequences, including this unknown-camera clip. It must be tested on the same control split; its learned geometry is not ground truth. [Official repository](https://github.com/rmurai0610/MASt3R-SLAM). | Official setup uses CUDA and reports RTX 4090 experiments; Pi 5 performance is unverified. Code is CC BY-NC-SA 4.0. Checkpoint terms also require review before adoption. [Code license](https://github.com/rmurai0610/MASt3R-SLAM/blob/main/LICENSE.md). |
| **VGGT / VGGT-Ω** | Feed-forward predicted camera geometry, depth and point clouds, interactive demos | Useful optional **offline neural reconstruction baseline**. Current Ω documentation recommends its reproduction checkpoint for benchmark comparisons. Do not substitute predicted depth for surveyed measurements. [Ω repository](https://github.com/facebookresearch/vggt-omega). | Ω's published memory table is about 7.8 GB for 25 frames and 13.37 GB for 100 under its stated A100 setup; these are not guarantees for this desktop. Ω is under a noncommercial research license. [Ω license](https://github.com/facebookresearch/vggt-omega/blob/main/LICENSE). Original VGGT and its commercial checkpoint have different terms; the commercial release excludes military applications. [VGGT release notes](https://github.com/facebookresearch/vggt). |
| **ORB-SLAM3** | Monocular, stereo or visual-inertial tracking, relocalization and sparse map | Candidate for the **future continuous navigation** comparison, once intrinsics and synchronized IMU are available. It has standalone C++ examples; ROS is optional. Monocular image-only reconstruction still needs a metric scale source. [Official repository](https://github.com/UZ-SLAMLab/ORB_SLAM3). | Benchmark the actual Pi 5 rather than assuming real-time performance. GPLv3; authors provide a contact for closed-source commercial arrangements. |
| **Nerfstudio / Gaussian splatting** | Attractive novel-view rendering | Useful for a later EXPO visualization after reliable camera poses exist. Its ordinary video preprocessing uses COLMAP. It is not the first repair for the current broken geometry. [Custom-data documentation](https://docs.nerf.studio/quickstart/custom_dataset.html). | Workstation visualization/training. Not selected as the onboard navigation layer. |

These choices are task-specific judgments, not claims of a universally best algorithm. Neural alternatives were researched but not installed, downloaded or run on this dataset. A desktop RTX 3080 is present; exact free VRAM and compatible environments must be checked before a neural trial. Public source availability does not mean unrestricted deployment rights.

## How the clean 2D viewer works

1. Draw the measured grid with origin at lower left, X right and Y up. No North/East alignment is assumed.
2. Display the actual sampled frame and human-clicked marker pixel if present. Blue on the map denotes that observed **ground marker**, not the aircraft.
3. Optionally display the model's top reference as an orange outline. Switch between the frozen paired baseline and the same-encoder ablation. The unreviewed rows remain unreviewed.
4. Play or scrub only the chosen interval. When no marker is annotated, show that absence; do not connect sightings into a trajectory.
5. Inspect the partial 3D and failed mosaic only through clearly labeled diagnostic links.

## Smallest next data collection

No additional manual labels are needed for the current diagnosis. For the next mapping experiment:

1. Identify the action camera and recording mode; determine whether electronic stabilization/cropping was enabled. Keep original files. For a new capture, use fixed recording settings and disable electronic stabilization if the camera permits it.
2. Calibrate the camera at that exact resolution, lens mode and focus, with a checkerboard or ChArUco board spanning the image and several orientations. A Pi Camera calibration cannot be transferred to this action camera or the iPhone.
3. Record one **slow, overlapping, nearly downward-looking mapping pass** covering the spaces between all nine markers, plus a crossing pass. ODM suggests 70–80% overlap for 2D/2.5D products; use the high end for this small repetitive scene. [Capture guidance](https://docs.opendronemap.org/flying/).
4. Recheck marker spacing in both axes and diagonals, record measurement uncertainty, and keep markers stationary. Capture each control in several overlapping frames. Preserve some complete markers as checks across every method.
5. For better 3D, add deliberate side views and parallax around poles/structures; near-planar downward video provides weak evidence for their height. Keep the 2D mapping pass separate from any close oblique pass.
6. Record a **second flight** after constructing the map. This flight is the localization test. Split by flight/day, not adjacent video frames, before model selection or triplet training.
7. For X500 hardware tests, record synchronized camera/IMU/barometer/FC logs and an independent reference for aircraft trajectory. Image-only marker clicks in this recording cannot verify the barometer, EKF fusion, arming behavior or safe autonomous flight.

For operation between reference views, a future system needs continuous odometry with explicit tracking-loss rejection, intermittent absolute map corrections, timing/covariance handling and tested estimator/failsafe behavior. Mapping, visual odometry, retrieval and autopilot fusion are separate stages to verify.

## Reproduction

From the project root, using the existing Python environment and task-local dependencies under `output/offline_dependencies`:

```text
python tools/grid/assess_grid_segment.py
python tools/grid/map_grid_segment.py
python tools/grid/build_grid_segment_review.py
python tools/grid/open_grid_segment_review.py
```

The planar mapper intentionally preserves diagnostic output when controls fail. Its result JSON carries the failed status; the clean viewer does not use that mosaic as a navigation map. Input snapshots and SHA256 receipts are under `output/grid_20261105/label_assessment_20261106`. The active scope is recorded in `experiments/grid_20261105/active_segment.json`.
