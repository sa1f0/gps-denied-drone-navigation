# Tests on the Pi and on the recorded real flight

30 December 2026. **The drone has not yet flown by camera alone.** Real-flight numbers below were worked out afterwards from the recording of 17 November, except where it says Pi.

![All results in one figure](../images/results.png)

## Speed on the Raspberry Pi 5

One job at a time, middle value. The Pi has a fan and never slowed itself down. The hottest reading was 76 °C.

| Job | Time |
|---|---|
| Network, MobileNetV4-Small | 26 ms |
| Network, HGNetV2-B0 | 37 ms |
| Network, HGNetV2-B1 | 51 ms |
| Network, MobileNetV4-Medium | 66 ms |
| Network, RepViT | 70 ms |
| Network, ResNet-50 (first version) | 226 ms |
| Find SIFT points in a photo | 291 ms |
| Match one map piece | 75 ms |
| Network and 5 map pieces | 680 ms |
| Place on an old map (strip matcher), one photo | 447 ms, 1.5 s when slow (95%) |
| Live map, one photo | 71 ms |

Matching one piece first took **1,550 ms**. Ubuntu's NumPy on the Pi multiplies matrices slowly and on one core. ONNX Runtime, which we already use for the network, does the same sum 27 times faster. That is now in `localnav/fast_math.py`.

### Optical flow

| On the Pi | Positions per second | Photo to position |
|---|---|---|
| Live camera, still scene, 20 photos/s | 20.0 | 55 ms |
| Live camera, still scene, 30 photos/s | 24.8 | 112 ms |
| Flight recording at real speed, 4 cores | 20.0 | 75 ms |
| Flight recording, 2 cores | 14.9 | 170 ms |
| Flight recording, with the map matcher running as well | 13 to 16 | 165 to 180 ms |

With the matcher running, neither a lower priority nor separate cores brought back 20 per second.

## Accuracy on the real flight

**Corrected on 1 January 2027.** The first [lens calibration](../guides/camera_geometry.md) showed two mistakes in our earlier numbers for this flight:

- **The picture was 48° wide, not 66°.** The camera was in a mode that reads only the middle of its sensor. All heights had come out about 1.5 times too low.
- **The camera was mounted backwards**, turned 180° from the Pixhawk's forward. The tilt was corrected the wrong way. Two things show it: the tilt seen in the photos, and the way the drone sped up, which put the picture at 174° and 178° in the two passes.

With both put right, the height worked out from the photos agrees with the height sensor to 2 cm below 0.6 m, where the sensor works. Flow and the height sensor below are new. The two rows about the old map are from before and have not been run again.

The true positions come from a [map made from all photos](../guides/mapping.md), lined up with the other drone's map. Leftover disagreement between the two is about 4 cm, so differences smaller than that mean little.

| | Typical | 95% |
|---|---|---|
| Optical flow after 8 m, first pass | 0.15 m | 0.29 m |
| Optical flow after 4 m, first pass | 0.13 m | 0.27 m |
| Optical flow after 2 m, first pass / second pass | 0.12 / 0.07 m | 0.28 / 0.20 m |
| Place on the 12-day-old map, one photo, west side | 0.07 m | 0.10 m |
| Same with 4 s of photos | 0.10 m | 0.38 m |

- **Flow was given the true height and heading.** With the drone's own height sensor it could not have worked, see below.
- **Flow lost track** 5 times in the first pass and 10 times in the second. Distances across a loss are not counted, which leaves too few 4 m stretches in the second pass to score.
- **Left as it was mounted, but not told to the program,** the same flow is off by 0.29 m typically and 0.72 m at 95% after 8 m. So the setting **Camera turned clockwise** matters as much as the height.
- **The place on the map** needs a rough position within about half a metre. It was found at 33 of 40 moments on the west side, but 1 of 40 on the east side (9 with 4 s of photos). No place found was wrong, also when the rough position was 2.5 m off on purpose.
- **Heading matters.** With the heading the Pixhawk gave, the west side still worked (31 of 40). On the east side that heading was 27 to 55° wrong, and nothing was found.
- **The matcher used in the flight program found nothing** in 40 tries on this old map. It wants 16 agreeing points and usually got 5 to 11. The strip matcher works there, but it is not in the flight program yet.

## The height sensor

| True height | Photos with a reading |
|---|---|
| below 0.6 m | 100% |
| 0.6 to 0.8 m | 95% |
| 0.8 to 1.0 m | 85% |
| 1.0 to 1.2 m | 70% |
| 1.2 to 1.4 m | 43% |
| 1.4 to 1.6 m | 36% |
| above 1.6 m | 9% |

The readings also get too low: right to 2 cm below 0.6 m, 0.17 m too low at 0.8 to 1.0 m, and about 0.6 m too low at 1.4 to 1.6 m. The sensor claims 3 m. **Flying this flight on optical flow would have failed for lack of height.** One flight in daylight can't tell whether the sensor, its mounting or the light is to blame.

### Height from air pressure

The flight program now combines air pressure, the height sensor (a VL53L0X laser) and the accelerometer. Each does what it is good at:

- **The laser finds the ground.** Of 86 readings below 0.45 m on this flight, 85 were right, nearly always to 5 cm. One odd reading is ignored: low readings must go on for 0.3 s without a gap to overrule pressure. From 0.45 to 0.6 m, 12% were far too low, so those count only if pressure agrees. Higher readings only mean "at least this high", because this laser was never clearly too high.
- **Pressure carries the height from there,** at any altitude.
- **The accelerometer keeps it smooth.** Pressure readings jitter by 13 to 20 cm. Optical flow loses track when the height jumps between pictures.

We replayed the flight with it, using only readings that had already arrived. The drone was 0.65 to 3.1 m high in the first pass and 0.2 to 2.2 m in the second. Errors are typical / 95%.

| Height used for optical flow | Height error, first pass | Second pass | Flow lost track, first pass | Flow error after 8 m, first pass |
|---|---|---|---|---|
| True height | none | none | 5 times | 0.15 / 0.29 m |
| **Pressure, laser and accelerometer** | 0.19 / 0.37 m | 0.11 / 0.41 m | 5 times | 0.29 / 0.54 m |
| Laser, with pressure for short gaps (before) | 0.75 / 2.01 m | 0.30 / 0.96 m | 31 times | never got that far |

**How steady is pressure?** We checked every recording that was long enough, nine from four days. Parked, it moved about 0.1 m in 30 seconds and up to 0.35 m. Over 2 to 5 minutes it moved about 0.2 m. It wandered just as much parked as flying, and we saw no clear effect of the propellers. So it is outdoor air, and no filter can remove it without another look at the ground. The flow above used the true heading, and it is one flight on one day.

At 1.5 m, 0.2 m is 13% of every distance. At 5 m the same 0.2 m would be 4%. We have no real recording that high yet.

**In simulation,** with this pressure and this laser, 60 s holds at 1.5 to 5 m passed and 20 m routes did not. [The flights](../optical_flow_hold.md#height-from-air-pressure).

### The camera helps with the height

The camera now also measures how much the height and heading changed between photos ([how](../optical_flow_hold.md#routes-on-the-camera)). We replayed the real flight of 17 November with it, this time with the heading from the Pixhawk as well. Nothing true went in. Both columns got the same recorded data. Errors are typical / 95%, and the flow errors are sideways.

| | Before | With the camera's help |
|---|---|---|
| Height, first pass | 0.19 / 0.36 m | **0.09 / 0.19 m** |
| Height, second pass | 0.11 / 0.41 m | **0.07 / 0.14 m** |
| Flow after 5 m, first pass | 0.45 / 0.85 m | **0.25 / 0.36 m** |
| Flow after 8 m, first pass | 0.71 / 1.14 m | **0.30 / 0.49 m** |
| Flow after 4 m, second pass | 0.37 / 0.47 m | **0.26 / 0.38 m** |
| How much the heading wandered, second pass | 10.2° | **1.7°** |

- **Few samples:** the longest distances come from a handful of starting points on one flight. We also improved the method on this same flight, so a new one may do worse.
- **The recording had the tilt only 10 times a second,** so we filled in the values between. The app asks the Pixhawk for more.
- **Photos on the real drone are less exact:** about 1% of the height each, because of vibration and the rolling shutter. In simulation it is a few tenths of a percent. The program learns this during the flight.
- **Speed on the Pi 5,** with these photos: 40 ms each, slowest 5% above 48 ms. That was 37 ms before, and 20 photos a second allow 50 ms.

## Live map

This is the first version. The [new one](slam.md) is lost far less often.

![Live map and height map](../images/live_and_height_map.jpg)

[How to run it](../guides/mapping.md#watch-the-map-being-drawn). On the Pi, with the flight recording at real speed: 10.7 photos per second, lost for 1.5% of them.

Compared with the true positions, on a PC: typically 5 to 8 cm off, 95% within 12 to 15 cm. This is after fitting each piece's size and direction, because pictures alone don't give those. Each pass broke at least once where the camera moved fast, and the pieces never met again, so they stayed separate.

## Height map (3D)

An experiment, not in the code. Neighbouring photos from known places are compared at many heights, and the best fit wins.

- **It works** on textured ground: planting beds show up a few centimetres below the paving, and a raised edge about half a metre above it.
- **It leaves holes** at plain paving and thin things such as chair legs and a tree trunk.
- **Slow waves of several centimetres** remain where the ground should be flat.
- It took 11 s on a graphics card for 28 photos. It has not been tried on the Pi.

It could find a clear landing spot. It is not safe for avoiding obstacles, because thin things are exactly what it misses. A depth camera would be better for that.

## Tests on the Pi

All automatic tests pass there except one, which reads a printed calibration tile. The Pi has OpenCV 4.6, and marker reading works differently in it. The flight code doesn't use markers.
