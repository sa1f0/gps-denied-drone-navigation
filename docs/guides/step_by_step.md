# What happens to a photo, step by step

Part of [GPS-denied drone navigation](../../README.md). One short animation for every process, 34 in all.

**Where the pictures come from.** Wherever the camera moves, it is a made-up camera flying over an official aerial photo of Heidelberg by [LGL, www.lgl-bw.de](../images/steps/photos/README.md), because roofs, streets and trees are much easier to see than our floor tiles. Photos of a gate in Amman are by [Malkawi99, from Wikimedia Commons](../images/steps/photos/README.md). Neither was taken by our drone. The points, matches, votes and maps on them are what our own code found. Animations that use a drawn picture or made-up numbers say so. For real flights, see the [results](../results/).

[The whole thing](#the-whole-thing) · [From pixels to metres](#from-pixels-to-metres) · [Recognising the ground](#recognising-the-ground) · [Following the movement](#following-the-movement) · [Finding the place on a map](#finding-the-place-on-a-map) · [Making the map](#making-the-map) · [Flying](#flying)

## The whole thing

### 1. Everything together

![Photos flowing through the quick and the slow path](../images/steps/whole.gif)

**More:** [The filter](sensor_fusion.md) · [Learning path](learning_path.md)

## From pixels to metres

### 2. A photo is a grid of numbers

![Zooming in on a photo until its numbers show](../images/steps/pixels.gif)

The computer sees no gate or letters, only brightness. What helps is how it **changes** from pixel to pixel.

### 3. From pixels to metres

![A pixel, the lens and the ground as two triangles](../images/steps/camera.gif)

### 4. Leaning is not moving

![A leaning drone looks at a different spot](../images/steps/tilt.gif)

At 1.5 m, a lean of 5° looks like a jump of 13 cm.

### 5. Calibrating the lens

![A bent grid being straightened](../images/steps/lens.gif)

We haven't done this for the Pi camera yet.

### 6. Knowing the height

![Distance sensor readings with a gap bridged by air pressure](../images/steps/height.gif)

### 7. Two clocks, one moment

![A photo taken between two Pixhawk messages](../images/steps/clocks.gif)

**More:** [Camera geometry](camera_geometry.md) · [Pixhawk, directions and clocks](pixhawk_and_time.md)

## Recognising the ground

### 8. Boosting faint details

![More SIFT points after boosting contrast](../images/steps/contrast.gif)

### 9. SIFT finds points worth remembering

![Blurring, subtracting and finding points](../images/steps/sift_points.gif)

Blur the photo twice, a little and a little more, then subtract. Only details of about one size remain. Doing this for many sizes finds small and large ones.

### 10. SIFT describes each point

![A patch of ground turned into 128 numbers](../images/steps/sift_words.gif)

The patch is turned upright first. So the same letter, or the same stone under the drone, gives nearly the same numbers whichever way the camera is turned.

### 11. Matching

![Comparing points between two photos](../images/steps/matching.gif)

The best match has to be clearly better than the second best. Most points fail that test, and that is fine: a few dozen good ones are enough.

### 12. Homography

![A photo shifting, turning, shrinking and slanting](../images/steps/homography.gif)

### 13. RANSAC

![Matches voting for one alignment](../images/steps/ransac.gif)

Wrong matches all disagree with each other. Right ones agree. So the largest group that agrees wins.

Here the matching test was made less strict on purpose, to let wrong matches through. The left picture is the aerial photo itself, slanted, darkened and with noise added.

### 14. Alignment

![One photo laid over the other](../images/steps/alignment.gif)

This only fits things on one flat surface. For the drone that surface is the ground. Real roofs and trees stick out of it, so they never fit quite as well as here.

### 15. Deciding whether to trust it

![Two matches checked against the same rules](../images/steps/trust.gif)

The limits are those of our live map: 16 points, 35% of the matches, spread over 4% of the photo.

**More:** [SIFT and RANSAC](sift_and_ransac.md)

## Following the movement

### 16. Lucas–Kanade

![A window sliding to its best fit in the next photo](../images/steps/lucas_kanade.gif)

The green box follows the method's own steps. The second picture is the first one moved by a known amount, so the answer can be checked.

### 17. Image pyramid

![A large movement found on a tiny copy first](../images/steps/pyramid.gif)

### 18. Optical flow

![Points followed through a video, and the path that comes out](../images/steps/optical_flow.gif)

This is much faster than SIFT, because a point has hardly moved since the last photo. But every small error stays in the path.

The flight is simulated, so the picture is cleaner than a real one: no blur, no shaking and no change of light.

### 19. Keyframes

![Adding up errors against measuring from one kept photo](../images/steps/keyframes.gif)

### 20. Ignoring blown leaves

![Moving leaves marked and removed](../images/steps/leaves.gif)

Tested on drawn pictures only, and still switched off in flight.

**More:** [Optical flow](optical_flow.md)

## Finding the place on a map

### 21. The neural network

![A photo passing through the network and being compared with map pieces](../images/steps/network.gif)

Here the network's favourite was **wrong**, and its second choice was right. SIFT and RANSAC noticed: 233 points agreed on the second piece and none on the first. That is why both are needed.

The photo and the map come from the same aerial picture, so this shows how it works, not how well.

### 22. Training it

![Photos of the same place moving together](../images/steps/training.gif)

### 23. Learning from a bigger network

![A small network copying what a large one thinks](../images/steps/teacher.gif)

### 24. Searching the map

![Arrows compared by direction](../images/steps/search.gif)

### 25. Joining flow and map

![A growing and shrinking circle of doubt around the drone](../images/steps/fusion.gif)

*Made-up numbers.*

**More:** [The neural network](neural_network.md) · [The filter](sensor_fusion.md)

## Making the map

### 26. From photos to a map

![Photos laid out and pulled together into one map](../images/steps/mapping.gif)

The photos come from a simulated flight. The camera leans a little without telling the program, which is why the first try doesn't fit.

### 27. SLAM: drawing it live

![The map growing photo by photo](../images/steps/slam_map.gif)

Drawn by our live SLAM from the photos of a simulated flight alone.

### 28. Closing the loop

![A chain of springs pulling itself straight](../images/steps/springs.gif)

*Made-up numbers.*

### 29. Finding the way back when lost

![A photo compared with all kept photos](../images/steps/unlost.gif)

### 30. Correcting the drone

![SLAM pulling a drifting path back, and wrong answers refused](../images/steps/correction.gif)

A made-up flight, but the blue path comes from our real correction code. This has flown only in simulation.

**More:** [SLAM](slam.md) · [Making maps](mapping.md)

## Flying

### 31. Holding still

![A drone leaning against the wind](../images/steps/hold.gif)

### 32. One whole flight

![Takeoff on GPS, holding on the camera, landing](../images/steps/flight.gif)

A simulated flight, with the real program. Its largest drift was 5 cm.

### 33. Any stick takes over

![A stick moves and the pilot takes over](../images/steps/takeover.gif)

Tested only in simulation.

### 34. Flying high

![The view growing as the drone climbs](../images/steps/altitude.gif)

**More:** [Optical flow hold](../optical_flow_hold.md) · [Stick takeover](../hardware/stick_takeover.md) · [Flying high](../results/high_altitude.md)

## Draw them yourself

```bash
python tools/figures/make_step_gifs.py --output output/my_steps
python tools/figures/make_process_gifs.py --output output/my_steps
```

They use the open photos. Only `flight` needs more: give the second program a simulated flight with `--flight`. To see your own recording instead, give the first its folder, and the second `--session` and `--route`. The photo numbers at the top of [`make_step_gifs.py`](../../tools/figures/make_step_gifs.py) have to fit your recording. The drawing tool is [`anim.py`](../../tools/figures/anim.py). The style is borrowed from [3Blue1Brown](https://www.3blue1brown.com/).
