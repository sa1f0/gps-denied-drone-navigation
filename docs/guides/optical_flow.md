# Optical flow: measuring movement from video

Part of [GPS-denied drone navigation](../../README.md). Read [camera geometry](camera_geometry.md) first.

Optical flow answers: **how far did I move since the last photo?** It needs no map and no GPS, so it works in a place the drone has never seen.

## The idea

Look straight down while walking and the ground slides backwards. If you know how high your eyes are, the speed of the sliding tells you how fast you walk.

```text
movement = how far the ground slid in pixels × height ÷ focal length
```

## Step by step

![Points followed through a video, and the path that comes out](../images/steps/optical_flow.gif)

This is what [`flow_odometry.py`](../../localnav/flow_odometry.py) does for every photo.

**1. Pick points worth following.** A plain patch looks the same after a small shift, and so does a straight edge if you slide along it. Only a **corner** changes in every direction. We pick up to about 350, separately in 24 parts of the picture, so one bright sheet of paper can't take them all.

**2. Predict.** The Pixhawk already knows how the drone turned and tilted, and the height sensor knows if it climbed. We bend the old photo to look as it should now. What is left is only a small shift.

**3. Follow each point.** The **Lucas–Kanade** method takes a 31 × 31 pixel window around each point and asks which small shift makes both photos agree. It uses the slope of the brightness: if the picture gets brighter to the right and this pixel just became brighter, the ground moved left. Many pixels together give the answer for both directions.

That only works for small shifts. So it starts on a tiny copy of the photo, where a large movement is only a pixel or two, and refines the answer on larger copies. This is an **image pyramid**.

![A window sliding to its best fit in the next photo](../images/steps/lucas_kanade.gif)

![A large movement found on a tiny copy first](../images/steps/pyramid.gif)

**4. Follow it back.** Every point is also followed from the new photo to the old one. If it doesn't return to within one pixel of where it began, it is thrown out.

**5. Throw out what doesn't fit.** [RANSAC](sift_and_ransac.md) keeps the points that move together as one flat floor. Feet, shadows and leaves move differently.

**6. Turn pixels into metres** with the height, lens and tilt.

## Why it drifts, and what we do about it

Every step has a small error, and the errors add up. After 1000 steps you have the sum of 1000 small errors. This is **drift**, and flow alone can never remove it.

We make it much smaller with **keyframes**. Instead of only comparing with the photo just before, we also compare with one saved photo, and keep it as long as at least 60% of it is still in view:

```text
Only neighbours:   1 → 2 → 3 → 4 → 5 → 6     six small errors
With a keyframe:   1 ─────────────────► 6     one small error
```

![Adding up errors against measuring from one kept photo](../images/steps/keyframes.gif)

In a hover the same keyframe stays in use the whole time, so **a hover hardly drifts**. In simulation, 60-second holds stayed within 4 to 16 cm. On a long route new keyframes are needed, and drift grows with distance. Only a map can remove it, which is what [the filter](sensor_fusion.md) is for.

## What goes wrong

| Problem | What you see | What helps |
|---|---|---|
| Height is wrong | Every distance too long or too short by the same share | A good height sensor, or a map |
| Heading is wrong | The path is turned: 5° off is 70 cm after 8 m | A good compass, or a map |
| Blur | Corners disappear | Short exposure, about 2 ms, and focus |
| Plain or shiny floor | Too few points | Fly somewhere else, or higher |
| Own shadow | Points that move with the drone | Time of day. RANSAC helps if the shadow is small |
| Tilt and photo not from the same moment | Jumps whenever the drone tilts | [Matching the clocks](pixhawk_and_time.md) |

**Leaves blown by the propellers** can be taken out before measuring. This is written and tested on drawn pictures, but still switched off in flight ([results](../results/slam.md#leaves-and-dust-blown-about-by-the-propellers)):

![Moving leaves marked and removed](../images/steps/leaves.gif)

**Blur in numbers.** At 1.5 m and 1280 pixels, one pixel is 1.5 mm. At 0.5 m/s with a 2 ms exposure the ground moves 1 mm, less than a pixel. With 20 ms it moves 10 mm, almost 7 pixels, and fine details are gone. Turning blurs even more, because it moves the picture without moving the drone.

## Knowing when it doesn't know

The most important part isn't the movement but saying "I don't know". The program reports no movement if fewer than 25 points agree, if fewer than 65% of them agree, if they all sit in one corner of the picture, or if the drone would have to be faster than 5 m/s. After 0.3 s without an answer the state is **lost**. It then looks for a saved keyframe it recognises.

A missing answer is safe, because the Pixhawk knows about it. A wrong answer moves the drone.

## Try it

This makes its own floor and shifts it by a known amount, so you can check the result.

```python
import cv2, numpy as np

floor = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 255, (600, 800), np.uint8), (0, 0), 2)
floor = cv2.normalize(floor, None, 0, 255, cv2.NORM_MINMAX)
old, new = floor[100:460, 100:740], floor[95:455, 112:752]   # the camera moved 12 right and 5 up

points = cv2.goodFeaturesToTrack(old, 200, .01, 8)
moved, ok, _ = cv2.calcOpticalFlowPyrLK(old, new, points, None, winSize=(31, 31), maxLevel=4)
slide = np.median((moved - points)[ok == 1], axis=0)
print("the ground slid", slide.round(2), "pixels")

height, f = 1.5, 493        # 640 pixels wide, 66 degree lens
print("the camera moved", (-slide * height / f * 100).round(1), "cm")
```

Then try these, guessing first: shift by 60 pixels, set `maxLevel=0`, or blur `new` with `cv2.GaussianBlur(new, (0, 0), 6)`.

To run the real thing on a recording, use [`flow_bench.py`](../../tools/flow/flow_bench.py), explained in [Mapless flow](../optical_flow_hold.md#score-it).

## Check yourself

- Why can't you follow a point on a straight painted line?
- The drone turns on the spot. Which of the six steps stops this from looking like movement?
- Why does a hover drift less than a long straight flight?

<details><summary>Answers</summary>

- Sliding along the line changes nothing in the window, so the shift in that direction is unknown.
- Step 2, with the heading from the Pixhawk.
- In a hover one keyframe serves the whole time. On a route, each new keyframe adds its error to the last.

</details>

**Next:** [SIFT and RANSAC →](sift_and_ransac.md)
