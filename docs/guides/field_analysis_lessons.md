# Learn the X500 field analysis from scratch

These lessons use your actual X500 flight files. You can write the code yourself as you read. The small runnable examples let you check your work, and the last section runs the same analysis that generated the field review.

## How to approach a problem like this

Before opening Python, write down one question the evidence can answer. Decide what a correct answer would look like, then pick the smallest test that can prove your code wrong.

| Question | Evidence to use | First check to build |
| --- | --- | --- |
| What mode did the Pixhawk last report? | The mode field of the last complete CSV record | Print the last two records and check for missing fields |
| Can we follow the ground texture between two frames? | The same visible points in the two images | Translate a copy of one image by a known number of pixels and see whether the code recovers it |
| Did the model recognize the right marker? | A marker ID read by a person before reviewing predictions | Run one image against the nine references and print all nine scores |
| Where was the aircraft in meters? | A calibrated camera and independently measured position or ground control points | Compare against a measured stationary point and a short measured move |

For every result, keep the unit, coordinate frame, timestamp and source next to the number. A Pixhawk height estimate, a pixel displacement and a measured distance on the ground answer different questions. That habit matters more than memorizing Python or picking a particular AI model.

## Setup on your laptop

To run both starter exercises from Windows Explorer, double-click `Run X500 Lessons.cmd` in the `launchers` folder. It uses the Python installation and recording paths on this laptop and leaves the results visible in the console. Use PowerShell below to run the exercises individually or change their inputs.

Open PowerShell in the project folder. Paste these lines into that window once. The `$name = ...` lines give short names to long paths. Quoting a path keeps spaces inside it from becoming separate arguments.

```powershell
Set-Location 'C:\path\to\gps-denied-drone-navigation'
$dataset = 'E:\geolocalization\datasets\20261117_154145_159924'
$guided = 'E:\geolocalization\guided\20261117_160829_014680\trajectory.csv'
$lessons = '.\output\documents\x500_learning'
python --version
Test-Path $dataset
Test-Path $guided
```

Both `Test-Path` calls should return `True`. If the same drive gets another letter, change the two variables. Lesson 1 uses Python's standard library. For Lesson 2, `python -c "import cv2, numpy; print(cv2.__version__)"` should print an OpenCV version. The complete analysis setup is at the end. Everything here reads files offline and saves new results to your laptop.

## Lesson 1 · Prove what the flight log says

### How it works

A CSV is a text table. The first line names the columns. Each data record has a value for each column, including an empty value where that field did not apply. `trajectory.csv` was written by the Pi's GUIDED companion code. It contains the companion's phase, the flight mode it read from the Pixhawk, its time since the route started, and some telemetry fields. `phase = takeoff` is the companion's own label. `mode = 4` comes from the Pixhawk and means GUIDED on ArduCopter.

### Why we use it

We need a chronology before proposing causes. The first thing we can verify from this file is the last complete state the companion saw. The controller's onboard DataFlash `.BIN` can answer a different question because its `MODE.Rsn` field can record the reason for a mode change. Keep the clocks separate until you have an alignment event, such as arming or a mode change visible in both logs. [ArduPilot log fields](https://ardupilot.org/copter/docs/logmessages.html)

### Build it in code

If you were starting with an empty Python file, write this loop first. Replace `YOUR_PATH` with the CSV path. Run it and inspect the printed dictionary before adding any filters.

```python
import csv
from pathlib import Path

path = Path(r"YOUR_PATH")
with path.open(encoding="utf-8", newline="") as file:
    for row in csv.DictReader(file):
        print(row)
        break
```

1. `import` makes code from another module available. `csv` understands the CSV format. `Path` is a class for working with file paths. `Path(...)` creates one object of that class.
2. `path.open(...)` calls a method on that object. `with` closes the file when the indented block ends, including if it raises an error. The `r` before the path string tells Python to keep Windows backslashes literal.
3. `csv.DictReader(file)` reads the header and gives you one dictionary per data record. A dictionary is a set of named values. `row["mode"]` retrieves the value under the name `mode`.
4. `for` repeats the indented instructions for each record. Here `break` stops after the first one. Remove it once you have inspected the schema.

Now write the useful part. This is the core of [the runnable Lesson 1 script](../../tools/field/learn_x500_log.py).

```python
with path.open(encoding="utf-8", newline="") as file:
    rows = list(csv.DictReader(file))

complete = []
for line_number, row in enumerate(rows, start=2):
    if None in row or any(value is None for value in row.values()):
        print(f"Wrong number of fields on line {line_number}")
        continue
    complete.append(row)

if complete:
    last = complete[-1]
    seconds = float(last["seconds"])
    height = float(last["height_m"])
    mode = int(last["mode"])
    armed = last["armed"] == "True"
    print(seconds, height, mode, armed)
```

| Code | What it does and why |
| --- | --- |
| `list(csv.DictReader(file))` | Reads this small log into a list. A list keeps its elements in order. For a much larger log, iterate over it and keep only the last valid record. |
| `complete = []` | Creates an empty list for the records with the expected number of fields. |
| `enumerate(rows, start=2)` | Gives us a record and a counter at the same time. In this file, the header occupies line 1 and each record is on one line. |
| `None in row` | Looks for a dictionary key of `None`. `DictReader` uses that key for extra fields. |
| `any(value is None for value in row.values())` | Checks for a missing field. A trailing partial record can have missing values of `None`. A present but empty field is the string `""`, which is normal for `leg` before a route begins. |
| `continue` and `append` | `continue` skips the rest of this loop iteration. If the shape is valid, `append` adds the record to the end of the list. |
| `if complete` and `complete[-1]` | An empty list counts as false in an `if`. Index `-1` reads the last item. |
| `float(...)` | Converts text such as `"4.456"` to a fractional number. Python's ordinary `float` corresponds to a C `double` on this Python build. |
| `int(...)` | Converts text such as `"4"` to a whole number. Mode IDs are codes, so integers make sense for them. |
| `last["armed"] == "True"` | Produces a Boolean, `True` or `False`. Both `"True"` and `"False"` are nonempty strings, so `bool(last["armed"])` would give `True` for both. Try it in the Python prompt. |
| `f"{seconds:.3f}"` | In the runnable script, an f-string puts a value inside text. `.3f` prints three places after the decimal point. It leaves the stored value unchanged. |

Run the checked example.

```powershell
python .\tools\learn_x500_log.py $guided
```

You should get **21 data records, of which 20 are complete**. The last complete record is at **4.456 s**, mode **4**, armed, with **0.654 m** reported relative altitude and phase `takeoff`. The record on line 22 is partial. That partial record begins at 4.657 s. The file does not record the later mode switch. The earlier field-report row count was corrected after running this lesson.

Once you have the plotting packages from the setup below, add these lines after loading `complete`. This is the small version of the takeoff plot.

```python
import matplotlib.pyplot as plt

times = [float(row["seconds"]) for row in complete]
heights = [float(row["height_m"]) for row in complete]
plt.plot(times, heights, "o-")
plt.xlabel("Seconds since the GUIDED recording started")
plt.ylabel("Pixhawk relative altitude (m)")
plt.show()
```

The two square-bracket expressions build a list by applying the same conversion to each row. Each dot comes from a reported measurement. The line connects dots to help you read them. The full plot uses `step(..., where="post")` for mode because it is a discrete state and labels the partial row separately. [Takeoff plot in `guided_rows()`](../../tools/field/review_x500_field.py)

### Critical considerations and how to test them

- Know what complete means. Here it means the expected number of text fields. If a required numeric cell is empty, `float("")` raises `ValueError`. On a copy of this CSV, blank the last complete height field and add a specific `try`/`except ValueError` around the conversion. Report the missing measurement and check whether your program still accounts for the row. Retain the original evidence.
- Compare `print(rows[-1])` with `print(complete[-1])`. Say out loud what you can conclude. You have evidence of the last observed state. You need the matching `.BIN` and its `MODE` entries to establish the later mode change and reason.
- Distinguish a fact from an estimate. `0.654 m` is what the Pixhawk reported on its relative altitude scale. Height above a particular tile would require a measured reference or a trustworthy range sample. `4.456 s` is on the companion's GUIDED clock. The camera dataset has a different start time.
- To rebuild this without help, close the sample file and write a program that prints the last complete row by keeping just `last = row` each time you find a valid record. Check that the result matches the version with a list. This is the same method with less memory.

## Lesson 2 · Measure motion between two camera images

### How it works

A camera frame is a grid of numbers. A color image from OpenCV has an array shape like `(720, 1280, 3)` for height, width and three color channels in blue, green, red order. Each feature point has `(x, y)` coordinates. On an image, `x` increases to the right and `y` increases downward.

Suppose a tile corner is at `(100, 120)` in frame A and `(112, 112)` in frame B. Its apparent motion is `(12, -8)` pixels. The program follows many corners, then checks whether enough of them agree on how the scene moved. That is sparse optical flow. On successive video frames, Lucas–Kanade estimates the shift of a small brightness patch by looking for a better alignment in the next image. In a pyramid, it starts with smaller copies of the images to estimate the larger motion, then refines the result at higher resolutions. A corner is useful because its brightness changes in two directions. Along a straight seam, a patch can slide parallel to the seam without looking very different. [OpenCV optical-flow tutorial](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html)

### Why we use it

The camera often sees a patch with no tape visible. Adjacent frames usually share most of that patch. That gives us a way to measure relative motion for short stretches. We choose sparse tracking here because it gives us individual correspondences and simple tests for rejecting bad ones. If two photos were taken far apart or had little overlap, the place-retrieval and registration steps would be better candidates. Those solve a different problem from following a corner over a tenth of a second.

### Build it in code

Start with a **known answer**. The practice script loads a real frame and makes a second image from it by shifting the content 12 pixels right and 8 pixels up. Python knows the shift because we supplied it. Use the same estimator on the synthetic pair, then on two actual frames, then on a pair that lost tracking. This takes under a minute.

```powershell
$first = Join-Path $dataset 'frames\005418.jpg'
$second = Join-Path $dataset 'frames\005420.jpg'
python .\tools\learn_x500_flow.py $first --shift 12 -8 --output (Join-Path $lessons 'known_shift.jpg')
python .\tools\learn_x500_flow.py $first --second $second --output (Join-Path $lessons 'flight_pair.jpg')
python .\tools\learn_x500_flow.py (Join-Path $dataset 'frames\002374.jpg') --second (Join-Path $dataset 'frames\002376.jpg') --output (Join-Path $lessons 'gap_pair.jpg')
Invoke-Item (Join-Path $lessons 'flight_pair.jpg')
```

The known-shift test recovered **(+12.00, −8.00) px**. The actual frames 5418 → 5420 gave **(+1.83, −10.73) px** at the image center with **334** RANSAC inliers. That shift measures scene motion in the image. The actual camera displacement would need scene geometry, camera orientation and a scale. The gap pair 2374 → 2376 had **248** inliers, but only **63.9%** of candidate tracks agreed with one transform. It missed the **65%** gate. Counts and decimals can vary with OpenCV builds.

In the saved images the dots mark a subset of the fitted correspondences. The arrows show where each starting point moved in frame B's image coordinates. Example flight pair (`output/documents/x500_learning/flight_pair.jpg`, not in the repository)

Work through the code in sections. Type a section, print the intermediate result and look at its type or shape before moving on. [Runnable Lesson 2 source](../../tools/field/learn_x500_flow.py)

**Step 1. Load both frames and choose corners.**

```python
gray_a = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
gray_b = cv2.cvtColor(second, cv2.COLOR_BGR2GRAY)
points_a = cv2.goodFeaturesToTrack(gray_a, 450, .01, 7)
```

- `cv2` is OpenCV's Python module. The example reads the JPEG with `cv2.imread` and resizes it to **640 × 360**. The resize call takes `(width, height)`. `gray_a.shape` returns `(height, width)`. Print both shapes to see why the order matters. The field JPEGs are 16:9, so this resize preserves their aspect ratio.
- `cvtColor` turns the three color channels into a single brightness channel. The tracker compares brightness patterns. Color remains in the saved picture so you can inspect the ground markers.
- `goodFeaturesToTrack` finds up to **450** corners. The `.01` cutoff is relative to the best corner score. The `7` requests at least seven pixels of spacing. It returns `None` if it finds no points. With detections, the array here has shape `(N, 1, 2)`. `print(points_a[0])` shows the first point's two numbers.

**Step 2. Track forward, back, then keep the consistent points.**

```python
settings = dict(winSize=(25, 25), maxLevel=4)
points_b, forward_ok, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, points_a, None, **settings)
back, backward_ok, _ = cv2.calcOpticalFlowPyrLK(gray_b, gray_a, points_b, None, **settings)
round_trip_px = np.linalg.norm(back - points_a, axis=2).ravel()
keep = (forward_ok.ravel() == 1) & (backward_ok.ravel() == 1) & (round_trip_px < 1.0)
source, destination = points_a[keep], points_b[keep]
```

1. `dict(...)` builds a dictionary of settings. `**settings` passes its named values to OpenCV. The `25 × 25` window is the neighborhood used by the tracker at a pyramid level. `maxLevel=4` allows it to work up to level 4 when the image supports it. Level 0 is the original working resolution.
2. The first call asks where each A corner went in B. The arguments at the front specify source image, destination image, and source points. `None` means we supply no starting guess for the destination points. OpenCV returns the new coordinates, a success flag for each track, and an error array we do not use here. `_` is an ordinary variable name used by convention for an ignored value.
3. The second call takes those B points and tracks them back into A. A point that comes back near where it started is more credible. On a repeating floor, a wrong match can still pass this check. That is why we then ask many points to agree on a model.
4. `back - points_a` subtracts coordinates point by point. `np.linalg.norm(..., axis=2)` turns each `(dx, dy)` into a distance by taking the square root of `dx² + dy²`. `.ravel()` puts the answers into a flat list-like array. `&` is used here for elementwise AND across NumPy Boolean arrays. A point survives if both library flags say success and the round trip is under **1 px**.
5. `points_a[keep]` and `points_b[keep]` use the same Boolean mask, so the surviving points still line up in pairs. Print the first three pairs. Explain which frame owns each coordinate before using it in another equation.

In the real script we check for `None` after each tracking call and stop if fewer than **25** pairs survive. Those checks keep a blank, blurred or unrelated frame from producing a number that looks like motion.

**Step 3. Fit a model and check whether it makes sense.**

```python
matrix, mask = cv2.findHomography(source, destination, cv2.RANSAC, 2.0,
                                  maxIters=1500, confidence=.995)
inliers = mask.ravel().astype(bool)
inlier_count = int(inliers.sum())
inlier_ratio = float(inliers.mean())
height, width = gray_a.shape
outline = cv2.convexHull(source[inliers])
coverage = cv2.contourArea(outline) / (height * width)
```

- A **homography** is a 3 × 3 matrix that maps coordinates from one image to the other under a flat-scene approximation. It can express translation, rotation, scale and perspective changes together. It needs at least four appropriately spread point pairs. In this code it maps A ground points to B ground points. Perspective mapping uses a third coordinate so it can divide by a position-dependent scale. You can use the library without deriving the matrix by hand. You do need to check which direction it maps. [OpenCV homography guide](https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html)
- **RANSAC** tries transforms from subsets of the pairs and looks for a transform that many points support. The `2.0` is the allowable distance in destination-image pixels for agreement. The returned mask tells us which matches supported the fitted model. `maxIters` and `confidence` control the search. `confidence=.995` does not mean a fit is 99.5% likely to be physically correct.
- `sum()` counts true entries in the mask. `mean()` gives their fraction. `convexHull` wraps the accepted start points with an outline. Its area divided by total image area tells us whether the evidence spans enough of the image. Several hundred agreeing points on one small patch would still leave the rest of the warp poorly constrained.
- Our gates require **25 inliers**, **65% agreement**, **10% area coverage**, and a finite, reasonably conditioned transform. A condition number is a numerical check on whether small changes can make the transform hard to invert. Gates are decisions we can test on examples. They are not learned from this one takeoff incident. Change one at a time when investigating why a frame fails, and keep rejected examples as part of the evaluation.

**Step 4. Read a concrete output.**

```python
center = np.float32([[[(width - 1) / 2, (height - 1) / 2]]])
moved_center = cv2.perspectiveTransform(center, matrix)
dx, dy = (moved_center - center).reshape(2)
```

The center is halfway between the first and last pixel centers. `np.float32` uses 32-bit fractional numbers and puts them in an array shaped the way OpenCV expects. `perspectiveTransform` asks where the A center would appear in B according to the model. Subtract the original coordinates and get a scene shift at the center. For a level downward camera over a flat floor with fixed yaw and height, the scenery moves opposite the camera's horizontal translation. Rotation and changes in range can move image features too.

### Critical considerations and how to test them

1. Type the known shift `(-12, 8)` next, predict the signs by hand and verify that Python agrees. Repeat with `(0, 0)`. These check your coordinate convention and whether your pipeline invents motion on identical input.
2. Open the `gap_pair.jpg` figure and find two patches that look alike. Explain why you can have hundreds of inliers and still reject a pair. Try changing `.65` to `.60` in a **copy** of the lesson script and see how the result changes. That makes the gate's behavior visible. It gives no new evidence of correctness for the disputed pair.
3. For blur, brightness and motion, change one input at a time while keeping known translation as the answer. Compare both error and percentage of pairs that pass. Then test a recorded example with similar conditions. Verify the actual flight beyond two adjacent images before drawing conclusions about drift.
4. When you can rebuild the pair estimator independently, wrap it in a loop. Preserve its timestamps and store a status for each step. A useful output row contains the frame IDs, the gate results and either a measured change or an explicit gap.

The small scripts use `argparse` to read command-line arguments and show `--help`. The `if __name__ == "__main__"` block runs when you execute a file with `python`. This lets you later import a function into a test without running the whole command. When writing your own version, start with two fixed paths and add command-line flags once the estimator passes the known-shift test.

## How the full field analysis extends the exercises

### Read the files and select the flight intervals

1. `records()` reads JSON Lines. Each line has one JSON object. `json.loads(line)` decodes one line into a dictionary. `yield` hands it to the caller immediately and continues the reading loop next time. A malformed line increments a counter. The remaining rows can still be processed.
2. `load_session()` reads `host_start_monotonic_ns` and subtracts it from recorded host times, then divides by `1e9` to get seconds. The Pi's monotonic clock measures elapsed time without jumping if its wall clock is adjusted. The separately recorded camera and FC times have their own units. Frame metadata attaches the latest preceding telemetry by receipt time. This is an approximate association when there are link delays.
3. The heartbeat gives us mode, arming and system status. `base_mode & 128` checks one flag inside a number, by keeping only the bit with value `128`. `bool(...)` converts the resulting `0` or `128` into false or true. `custom_mode == 2` selects ArduCopter Alt Hold. Status `4` (`ACTIVE`) plus arming is our selection rule for the flight windows, supported by inspection of the frames.
4. Look only at transitions between distinct heartbeat states. A repeated heartbeat confirms state but does not start a new window. This gave windows at **106.019–182.004 s** and **234.025–294.050 s** on the camera dataset's recorder clock. We counted 7,036 JPEG files, 6,773 frames with usable timing records, and 2,853 timed frames classified as disarmed or unknown. We sampled alternate sequences from the nominal 20 Hz camera within the selected windows and kept the audit frames needed for the marker check.
5. In a separate computation, compare FC height relative to home, downward sensor slant range and image sharpness. The code converts millimeters to meters for `relative_alt`, centimeters to meters for range, and microseconds to milliseconds for exposure. When data is stale or out of bounds it leaves a gap. Sharpness uses the variance of an edge-sensitive filter (`Laplacian`) on the center crop. The score changes with texture as well as blur, so we also inspected nearby frames showing the same tape marker. This flight's exposure metadata and the pictures support a smear problem. They do not identify its mechanical cause by themselves. [Field reader and analysis source](../../tools/field/review_x500_field.py) · [MAVLink fields and units](https://mavlink.io/en/messages/common.html)

### Turn two-frame estimates into a replay

The field tracker is the `ImageMotion` class. Its attributes `previous`, `points`, `H` and `segment` hold the previous grayscale frame, its feature coordinates, the accumulating transform and the current segment number. Its `update(image)` method works on one frame at a time. The design lets us feed either a saved sequence or frames as they arrive while keeping the same rules. [The actual `ImageMotion` source](../../tools/grid/track_grid_motion.py)

| Line or expression | How to read it |
| --- | --- |
| `self.previous = None` | A newly created tracker lacks a prior image. `self` refers to the individual tracker object. Two tracker objects can keep independent histories. |
| `self.H = np.eye(3)` | Starts with the 3 × 3 identity matrix. It leaves coordinates unchanged. |
| `self.points = cv2.goodFeaturesToTrack(gray, 450, .01, 7)` | Refreshes the starting corners in the current image for the next frame pair. We can do this for each frame without keeping the identity of the same corner throughout the entire flight. |
| `candidate = self.H @ np.linalg.inv(H)` | `H` maps old image points into the new image. The inverse maps new coordinates back to the old frame. The saved `self.H` already maps old coordinates back into the segment's first image. Multiplying the two lets us express the latest image center in the segment's first image. `@` is matrix multiplication. |
| `center = transform(..., candidate)[0]` | Finds where the latest center lands in those local coordinates. This is the center projection on a model of the plane. It includes effects from camera pose and scale. |
| `self.segment += 1` and resetting `self.H` | Starts a fresh internal coordinate frame after a failed step. The method also starts a segment on the first frame, since that frame lacks a previous image. |
| `local_zero, plot_zero = local, display.copy()` | On failure the plot saves the last displayed point. A copy is used because a NumPy array is mutable. |
| `display = plot_zero + local - local_zero` | Adds within-segment displacement to the display offset. It keeps one continuous display without manufacturing a line across the gap. The display placement leaves heading, scale and travel across gaps unresolved. |

The resulting **1,212 of 1,358 accepted steps** are about 89% coverage of consecutive attempts. The longest uninterrupted stretches are **9.8 s** and **6.7 s**. An accepted step is evidence of plausible image motion, with possible error. To check magnitude independently, I read the pixel center of marker 84 by eye on selected frames. Starting at one of those observations, the evaluator applied only the consecutive frame transforms and compared the predicted pixel to the later observation. Seven uninterrupted checks gave a median of **12.1 px** and ranged from **2.1 to 23.9 px** at 640 × 360. These are correlated checks on one marker. Its image texture could contribute to the motion fit. Camera or drone position in meters requires a separate check with measured ground truth.

`flow_samples.csv` stores one row per selected frame. The plot code draws one polyline per segment and flips the plot's `y` sign so image-down is plotted down. The replay reads the same CSV, shows the matching original image and holds the last display point when the `tracked` value is false. The recorder seconds shown on the video are the source timestamps. The MP4 plays each pass at the nominal sampled rate of 10 fps and joins the two passes for viewing. [Figures source](../../tools/field/x500_field_figures.py) · [Replay source](../../tools/field/render_x500_flow_replay.py)

## Your yaw suggestion

The plot mostly runs along its displayed vertical axis. Each segment has a basis taken from the camera at that segment's start. The display currently translates the next segment to the last point. If you yawed between segments, their down directions can represent different ground directions. Even within a segment, `y` is an image-plane axis. A plot leaning down cannot establish a course on the ground.

For another check, sum the absolute step in each display axis. In pass 1 the totals are about **10,154 px in X** and **10,549 px in Y**. In pass 2 they are about **6,845 px in X** and **8,821 px in Y**. Side-to-side motion can cancel in the plotted endpoint even though it contributes to absolute step totals. Compute an individual step with `float(current["display_x_px"]) - float(previous["display_x_px"])`, use `abs()` and add only accepted steps within each pass. The totals are in display pixels and depend on the estimated image warps.

I checked the Pixhawk's saved body yaw on the exact frames used for flow. I joined rows by sequence, took the `ATTITUDE` samples attached within 250 ms, unwrapped the angle and measured its max-minus-min span. Unwrapping means that an angle crossing +180° to −179° is treated as a 1° change. The usable rows were all 759 in pass 1 and all 601 in pass 2. The recorded yaw spanned **218.8°** and **205.2°**. This makes yaw alignment worth testing. These angles are FC estimates and we lacked independent camera/gimbal orientation when the footage was captured. [MAVLink ATTITUDE fields](https://mavlink.io/en/messages/common.html#ATTITUDE)

To reproduce that check, read `frames.jsonl` into a dictionary from integer `sequence` to `row["telemetry"]["ATTITUDE"]["fields"]["yaw"]`. Before storing a value, check `row["telemetry"]["ATTITUDE"]["age_ms"] <= 250` and handle missing keys and the partial JSON line. In `flow_samples.csv`, group by `run` and look up each `int(row["sequence"])` in that dictionary, in file order. The list of joined yaw values is in radians. Then run `yaw_degrees = np.rad2deg(np.unwrap(yaw_values))` and `print(len(yaw_degrees), yaw_degrees.max() - yaw_degrees.min())` for each pass. Test just the math with `np.rad2deg(np.unwrap(np.deg2rad([179, -179, -176])))`, which yields `[179, 181, 184]`.

The simplest experiment is to rotate each segment's displacement **once** into common ground axes using its starting camera heading. That comes after confirming how the mounted camera's pixels relate to the airframe. It can improve the orientation of the segments. A full camera-pose correction would use the camera calibration, orientation at each frame time and a valid scale from the known floor or a range measurement. Pixel-to-meter scale changes with height. Do not rotate each already accumulated camera-relative displacement again using every new yaw reading.

Try the rotation by itself with numbers you can reason about. In a level, calibrated forward/right basis, yaw of zero means forward points north. Positive yaw rotates forward toward east in NED.

```python
from math import cos, radians, sin

forward, right = 10.0, 0.0
heading = radians(90.0)
north = forward * cos(heading) - right * sin(heading)
east = forward * sin(heading) + right * cos(heading)
print(round(north, 3), round(east, 3))  # 0.0 10.0
```

The same 10 units are now along east. If your inputs are pixels you still have pixel units. The direction test comes first. With the camera fixed to the airframe, shoot a stationary rotation over a known mark, then a measured translation along one floor line while facing two different directions. A good implementation reports little translation for the rotation test and the same ground direction for both translations. Compare the raw and aligned outputs against the measured line. You can do this by moving the camera rig by hand. Record frame and attitude times and keep the missing stretches visible. The unresolved displacement during a long gap needs a new observation with a known map location.

## Your larger tape suggestion and what the model actually did

Use a larger, higher-contrast mark with a **distinct ID or shape at each point**. Check the camera at the intended height, then look at a 256 × 256 copy of the frame. The network only sees pixels at that input resolution, and most of the pixels in the older images show similar paving. A bigger, distinctive marker should strengthen the visual signal. It may also help a human label the clip. Varying light, motion blur, differences between the iPhone and Pi cameras and orientation still affect the legacy model. For a prepared-grid benchmark, a printed AprilTag of known size gives a separate baseline for marker ID and, with calibrated intrinsics, pose. Keep a marker-free test if the final use case includes natural ground. [AprilTag project](https://april.eecs.umich.edu/software/apriltag)

Here is the next lesson's code map so you can trace where the numbers came from.

1. **Build a gallery.** In `run_retrieval()`, `sorted(references.glob("*.jfif"))` finds the nine reference photos. `path.stem` turns `08.jfif` into the string `"08"`. Kept as a string, it preserves the leading zero. `sat.onnx` is the reference encoder's legacy filename. These input photographs are your iPhone reference views. The export metadata and file hashes verify which pair of models we used. [Retrieval analysis source](../../tools/field/review_x500_field.py) · Export record (`weights/onnx/export.json`, not in the repository)
2. **Make the images fit the model.** `preprocess()` reverses OpenCV's BGR order to RGB, resizes with PIL to 256 × 256, converts values to fractional numbers in `[0, 1]`, and applies the same per-channel mean and standard deviation as training. The transpose changes height, width, channels into channels, height, width. `[None]` adds a batch dimension for one image. The final input shape is `(1, 3, 256, 256)`. The model returns a `(1, 512)` array. It is a description of the image in 512 numbers called an embedding. [Encoder and preprocessing source](../../localnav/retrieval.py)
3. **Rank places.** The encoder divides each embedding by its length. `scores = np.asarray(embeddings) @ drone(image)[0]` compares one query to all nine references. For vectors normalized to length 1, this dot product equals cosine similarity. `np.argsort(scores)[::-1]` orders the sample indices from highest score to lowest. A score is a similarity, without a built-in interpretation as probability or position error. An exhaustive nine-way comparison avoids depending on the old simulator's search index.
4. **Check labels independently.** I scanned contact sheets of the camera footage, then compared distinctive tape color, shape and paving to the reference photos before using model scores. That produced 29 manually identified images across seven IDs. The full geometry run sampled approximately one frame per second in the flight windows and included all manually identified images, for 165 query frames. `rank` is filled in only when we have a marker identity to compare. The right ID appeared first in 3 of the 29 audited frames and in the top three in 18. Those frames were deliberately selected for visible marks and some are close together in time. The numbers describe this audit, with no claim about the other sections of the grid. Recorded marker audit (`output/real_flights/x500_20261117_review/marker_audit.json`, not in the repository)
5. **Check geometry.** For each of the top five candidates, SIFT finds distinctive points and creates a numeric descriptor of each surrounding patch. We look at the two closest descriptor matches. When the best distance is less than `0.8 ×` the runner-up distance, the best is sufficiently distinct for a geometric check. A RANSAC homography uses a **3 px** inlier threshold in the resized reference. We require at least **16** inliers, **45%** agreement and **8%** query image coverage. The final check projects the four query corners into the reference. Their perspective divisors must have the same sign and the polygon must be finite, convex and face the expected way. Its area must be between **3% and five times** the reference area, with more than **4%** overlap with the reference itself. These are basic checks for a plausible image warp. They rejected all four preliminary candidates, including a repeated grate fit that had 145 inliers but collapsed the image. [Registration source](../../localnav/grid_validation.py) · [Footprint check](../../tools/field/review_x500_field.py) · [OpenCV geometric registration tutorial](https://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html)

To verify your tape change, compare the old and new designs under similar height, lighting and approach angles. Score each pass independently with labels read from the images before looking at the model. Count wrong first picks, correct IDs somewhere in the top three, and frames where geometry abstained. If we later fit a model or tune a threshold on these clips, reserve a separate pass for evaluation. That is what lets you tell whether the change helped beyond the examples you already saw.

## Reproduce the complete review

On this laptop the previous run used a local package folder to resolve a NumPy and Matplotlib version mismatch. Start from the project folder in the PowerShell window where you set `$dataset` and `$guided` above. The timestamp in `$practice` creates a new results folder for each run.

```powershell
$env:PYTHONPATH = (Resolve-Path '.\output\x500_review_plot_deps').Path
$audit = '.\output\real_flights\x500_20261117_review\marker_audit.json'
$practice = '.\output\x500_practice_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
python .\tools\review_x500_field.py --dataset $dataset --guided-csv $guided --references '.\data/grid_labels_20261120' --audit $audit --output $practice
python .\tools\render_x500_flow_replay.py --dataset $dataset --samples (Join-Path $practice 'flow_samples.csv') --output (Join-Path $practice 'flow_replay.mp4')
Invoke-Item $practice
```

Let the first command finish before running the replay command. It prints `Optical flow complete, 1360 samples` and `Model complete, 165 query frames` on this recording. It produces the CSVs, `summary.json`, and the plots and example images. The second command uses `flow_samples.csv` to create the MP4. The original review page is an interpretation written from those results. Its prose lives in `index.html` alongside the original plots. Original field review (`output/real_flights/x500_20261117_review/index.html`, not in the repository)

| File | What to open it for |
| --- | --- |
| `guided_timeline.png` | The clipped takeoff timeline, altitude and mode. |
| `althold_timeline.png` | The two main flight windows, height, range, sharpness and rejected steps. |
| `flow_path.png`, `flow_replay.mp4` | The display path and camera view with tracking gaps. |
| `flow_samples.csv`, `marker_transfer.jpg` | The per-step evidence and one check against visually read marker pixels. |
| `model_predictions.csv`, `model_audit.png`, `model_examples.jpg` | Rankings, the audited confusion matrix and examples of correct and wrong first picks. |
| `registration_candidate.jpg`, `smear_comparison.jpg` | A false geometric match and a real pair showing the change in smear. |
| `summary.json` | Counts, thresholds' outcomes, firmware status text observed during the dataset and model provenance. Open this in any text editor. |

In Ground Station, open **GUIDED SITL → Bundled flight replay** to learn how a known, successful simulation is recorded. Compare its time and mode transitions against what you can actually see in the campus CSV. When you retrieve the `.BIN` at the lab, keep the original and match it to the campus GUIDED attempt by time and arming sequence. Use `MODE.Rsn` as your first incident-analysis lead.

### Set up a clean Python environment on another Windows PC

Run this in a fresh PowerShell window from the project folder using Python 3.12, the version used on this laptop. It creates a separate Python environment inside the project. The existing laptop can use the setup above.

```powershell
python -m venv .venv-field
$fieldPython = '.\.venv-field\Scripts\python.exe'
& $fieldPython -m pip install 'numpy==2.2.6' 'matplotlib>=3.9' opencv-python pillow onnxruntime imageio-ffmpeg
& $fieldPython -c "import cv2, numpy, matplotlib, PIL, onnxruntime, imageio_ffmpeg; print('Imports OK')"
```

With this setup, skip the `PYTHONPATH` assignment in the review commands, and replace each leading `python` with `& $fieldPython`. Keep the project scripts, the two ONNX files with their export record, the nine reference JPEGs and the audit JSON available as well as the input recordings.
