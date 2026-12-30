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

The true positions come from a [map made from all photos](../guides/mapping.md), lined up with the other drone's map. Leftover disagreement between the two is about 4 cm, so differences smaller than that mean little.

| | Typical | 95% |
|---|---|---|
| Optical flow after 8 m, first pass | 0.18 m | 0.49 m |
| Optical flow after 4 m, first pass / second pass | 0.20 / 0.12 m | 0.50 / 0.25 m |
| Place on the 12-day-old map, one photo, west side | 0.07 m | 0.10 m |
| Same with 4 s of photos | 0.10 m | 0.38 m |

- **Flow was given the true height and heading.** With the drone's own height sensor it could not have worked, see below.
- **Flow lost track** 2 times in the first pass and 6 times in the second. Distances across a loss are not counted.
- **The place on the map** needs a rough position within about half a metre. It was found at 33 of 40 moments on the west side, but 1 of 40 on the east side (9 with 4 s of photos). No place found was wrong, also when the rough position was 2.5 m off on purpose.
- **Heading matters.** With the heading the Pixhawk gave, the west side still worked (31 of 40). On the east side that heading was 27 to 55° wrong, and nothing was found.
- **The matcher used in the flight program found nothing** in 40 tries on this old map. It wants 16 agreeing points and usually got 5 to 11. The strip matcher works there, but it is not in the flight program yet.

## The height sensor

| True height | Photos with a reading |
|---|---|
| below 0.6 m | 99% |
| 0.6 to 0.8 m | 75% |
| 0.8 to 1.0 m | 41% |
| 1.0 to 1.2 m | 27% |
| 1.2 to 1.4 m | 13% |
| above 1.4 m | 2 to 9% |

Above about 1.2 m, the few readings that came were also far too low. The sensor claims 3 m. **Flying this flight on optical flow would have failed for lack of height.** One flight in daylight can't tell whether the sensor, its mounting or the light is to blame.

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
