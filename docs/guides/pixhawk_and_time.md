# Working with the Pixhawk: directions, clocks and height

Part of [GPS-denied drone navigation](../../README.md).

Most errors that look like bad vision are really one of three mix-ups: **which way is forward, when was that measured, or how high am I**. This page explains how the project keeps them straight.

## Who does what

| | Raspberry Pi | Pixhawk |
|---|---|---|
| Does | Looks at photos, works out the position | Keeps the drone in the air |
| How often | About 20 times a second | Hundreds of times a second |
| If it stops | The Pixhawk has to notice and land by itself | The drone falls |

In simulation, stopping the Pi during a vision hold let the drone drift 3.7 m, and 5.3 m another time, before it had landed by itself. So a pilot must always be ready to take over.

The Pi never controls the motors directly. For holding position it sends one message, `ODOMETRY`: "you are here, and I am this sure". The Pixhawk's own filter, **EKF3**, joins it with the accelerometers and gyros.

The Pi reads only tilt, heading, the downward distance sensor and air pressure. It ignores GPS and the Pixhawk's own position on purpose. Otherwise vision would only repeat what GPS said, and we would think it worked.

## Directions

Three sets of directions are in use:

| Name | Directions | Used for |
|---|---|---|
| Camera | right in the picture, down in the picture, out of the lens | pixels |
| Body, **FRD** | forward, right, down from the drone | where parts are mounted |
| World, **NED** | north, east, down | position |

Down is positive in the last two, so **a height of 1.5 m is written −1.5**. This is the most common sign mistake.

Going from one to the next is a rotation:

```text
camera ──(how it is mounted)──► body ──(roll, pitch, yaw)──► world
```

- **Roll**: right side down is positive.
- **Pitch**: nose up is positive.
- **Yaw**: clockwise from north, seen from above. East is 90°.

The code is `body_to_ned` in [`geometry.py`](../../localnav/geometry.py) and `orientation` in [`flow_pipeline.py`](../../localnav/flow_pipeline.py).

**Check it by hand before every new setup, with the propellers off.** Push the drone forward by hand with the nose north: north must go up. Push it to the right: east must go up. Then turn the nose east and push forward: now east must go up. If one is wrong, fix `--camera-yaw-deg` and don't fly.

## Where the parts sit

The camera and the height sensor aren't in the middle of the drone. When the drone turns on the spot, a camera 10 cm in front of the middle moves in a circle, although the drone doesn't. So the program needs both places, in metres forward, right and down of the Pixhawk:

```text
--camera-frd 0.10 0 0.05 --range-frd 0 0 0.03
```

Those are examples. **Measure your own with a ruler.** In a simulation, leaving out the height difference between the camera and the sensor made a map 8% too small.

## Clocks

![A photo taken between two Pixhawk messages](../images/steps/clocks.gif)

A photo from 12:00:00.000 must be used with the tilt from 12:00:00.000. If the drone tilts at 40° a second and the times are 50 ms apart, the tilt is wrong by 2°, which is 5 cm of false movement at 1.5 m. It comes and goes with every tilt, which looks like jitter.

The Pi and the Pixhawk each have a clock, started at different moments. We line them up like this:

1. Every Pixhawk message carries the Pixhawk's own time. The Pi notes when it arrived.
2. The difference is the clock offset **plus** the travel time. Travel time varies, but can't be less than the fastest trip.
3. So we take the **smallest** difference of the last 30 seconds.

A small constant delay is left over and has to be measured. Tilt between two messages is filled in with a straight line. We never guess beyond the newest message; the photo waits a moment instead.

This is `ClockMap` and `History` in [`flow_inputs.py`](../../localnav/flow_inputs.py).

The other way round has the same problem: the position reaches the Pixhawk 50 to 100 ms after the photo was taken. The message carries the photo's time, so EKF3 can apply it to the right moment. [How the Pixhawk learns the delay →](../optical_flow_hold.md#how-the-fc-learns-the-camera-delay)

## Height

![Distance sensor readings with a gap bridged by air pressure](../images/steps/height.gif)

Height decides the size of everything, so it is worth understanding each source:

| Source | Good at | Bad at |
|---|---|---|
| Distance sensor | True distance to the ground, to a few cm | Range. Ours read too low above 0.8 m in a real flight, and mostly stopped answering above 1.2 m. Sunlight and dark or shiny ground can make it worse |
| Air pressure | Works at any height | Wanders by 10 to 40 cm outdoors, and each reading jitters |
| GPS height | Works everywhere outside | Wrong by metres. We don't use it |

A tilted sensor measures a slanted, longer line. We multiply by the cosine of the tilt: 1.50 m at 15° is really 1.45 m.

**We use them together.** The distance sensor finds the ground on takeoff, and the camera carries the height from there: when the ground looks 10% smaller, the drone is about 11% higher. Air pressure stops slow drift, and takes over when the camera sees nothing useful. The accelerometer feels every climb at once, which keeps the height smooth. This is a Kalman filter with seven numbers: height, climb rate, how far pressure has wandered slowly and how far for a moment, the gap between the Pixhawk's two pressure sensors, the accelerometer's own error, and the height at the reference photo. It also knows how unsure it is. When that reaches 40% of the height, it gives no height, and so no position.

The code is in `localnav/height_filter.py`, and [this is how it did on a real flight](../results/pi_and_real_flight.md#height-from-air-pressure).

The older way is still there, by switching off **Height from air pressure and the rangefinder together** in the app's **Setup**. It believes the distance sensor, and uses pressure for gaps of up to two seconds. The picture above shows that one.

## Heading

Heading comes from the compass and gyros. Steel, power cables and motors all disturb a compass. Heading 5° off turns the whole path, and after 8 m the drone is 70 cm away from where it should be. A map match reveals this, and [the filter](sensor_fusion.md) learns to correct it.

## Try it

This shows why the smallest difference is the right one.

```python
import numpy as np
rng = np.random.default_rng(0)

sent = np.arange(0, 30, .05)                                  # Pixhawk clock
travel = .004 + rng.exponential(.015, len(sent))              # at least 4 ms, often more
arrived = sent + 100 + travel                                 # the Pi's clock is 100 s ahead

difference = arrived - sent
print("average :", round((difference.mean() - 100) * 1000, 1), "ms wrong")
print("smallest:", round((difference.min() - 100) * 1000, 1), "ms wrong")
```

Which part of the 4 ms can this method never find?

## Check yourself

- The drone hovers at 2 m. What is its "down" value?
- Nose to the east, the camera sees movement straight ahead. Which world direction is that?
- Position is fine when flying level, but jumps at every start and stop. What do you check first?

<details><summary>Answers</summary>

- −2.
- East.
- The timing between tilt and photo, then the camera's mounting angle.
- *(Try it)* None of it. The fastest trip looks exactly like a clock offset, so it has to be measured another way.

</details>

**Next:** [Kalman filters →](sensor_fusion.md)
