# What changes at 30, 60 and 100 m?

30 December 2026. **Drawn by a computer, not a flight.** The long-term aim is to fly high and navigate alone, and all our own flights so far were below about 3 m. This test checks whether the same optical flow and [SLAM](slam.md) still work up there, and what limits them.

## The test

The ground is made of aerial pictures laid side by side. The drone flies once around a 200 m square, 800 m in all, at 10 m/s, tilting as it speeds up and brakes. One thing is wrong at a time. Buildings are flat roofs without walls, 5 to 20 m high, on about a fifth of the ground.

Typical error over the whole route, and in brackets the error back at the start, in metres:

| What is wrong | Flow, 30 m | with SLAM | Flow, 60 m | with SLAM | Flow, 100 m | with SLAM |
|---|---|---|---|---|---|---|
| Nothing | 0.01 | 0.03 | 0.01 | 0.07 | 0.02 | 0.14 |
| Height 5% wrong | 10.0 (0.0) | 10.0 (0.0) | 10.0 (0.0) | 10.0 (0.0) | 10.0 (0.0) | 10.0 (0.1) |
| Tilt 1° wrong | 0.6 (0.1) | 1.2 (0.0) | 1.4 (0.1) | 2.3 (0.0) | 2.7 (0.2) | 3.6 (0.0) |
| Heading 3° wrong | 10.5 (0.0) | 10.5 (0.0) | 10.5 (0.0) | 10.5 (0.0) | 10.5 (0.0) | 10.6 (0.1) |
| Buildings | 9.9 (14.5) | 12.0 (6.1) | 2.8 (2.7) | 1.6 (0.0) | 0.2 (0.4) | 0.2 (0.1) |
| All of these | 27.9 (19.1) | 14.0 (0.1) | 14.1 (1.4) | 13.2 (0.0) | 12.0 (0.3) | 10.6 (0.0) |

![The view growing as the drone climbs](../images/steps/altitude.gif)

## What it says

- **Both methods work at every height tried**, once two limits meant for low flying were raised: flow refuses more than 5 m/s, and SLAM's corrections move at most 0.2 m/s. With the low limits, flow answered only 20% of the photos. The flight program still has the low limits.
- **Height and heading matter most.** A height that is 5% wrong makes every distance 5% wrong, at any altitude. SLAM can't see that, because its map is wrong by the same 5% and fits itself perfectly. The error disappears back at the start only because the route is closed.
- **SLAM fixes drift, not scale.** It helps where flow made errors that add up, such as over buildings at 60 m.
- **Low over buildings is the worst case.** At 30 m, a 20 m roof is only 10 m below the camera. "The ground is flat" is then simply untrue.

## What a high-flying version needs

1. **A height that is right to 1 or 2%.** Our height sensor is right only below about 0.6 m, and [air pressure](pi_and_real_flight.md#height-from-air-pressure) wanders by 10 to 40 cm. Either a long-range laser rangefinder, or the Pixhawk's barometer together with the known height of the terrain.
2. **Matching to a satellite map**, which the [neural network](../guides/neural_network.md) was made for. A match gives a true position, so it corrects height and heading errors too. The [filter](../guides/sensor_fusion.md) already learns both from map matches in simulation.
3. **A camera whose tilt is known.** 1° wrong moves the point below the drone by 1.7 m at 100 m. A gimbal or a careful calibration solves this.
4. **Limits that grow with height**, in the flight program.

Some things get easier: propeller wash can't move anything, leaves are too small to matter, and motion blur is much smaller because the ground slides past more slowly in the picture.

## A newer method worth trying: match the whole path

[NaviLoc](https://www.mdpi.com/2504-446X/10/2/97) (January 2026) has our later goal: a camera looking down from 50 to 150 m, no GPS, a satellite map, and a Raspberry Pi 5. It doesn't trust any single satellite match. It takes the **shape of the whole path** from odometry, then turns and shifts it until most matches agree. Matches that look doubtful are ignored.

| Reported there | Average error |
|---|---|
| Odometry alone | 627 m |
| Best single match for each photo | 342 m |
| The whole path together | 19.5 m |

Its small network and the path fit took 111 ms together on the Pi 5.

Read it with care: it is **one 2.3 km flight in summer**, its flights are processed afterwards rather than live, other seasons were not tried, and the code isn't public. It fits this project well all the same, because our optical flow and our network already give the two things it needs. Trying it takes a recording from height of a few hundred metres of path.

## A mistake this test found

With a tilt error of 1°, SLAM first made flow **worse**: 9.8 m typical error instead of 1.4 m at 60 m. Seen by a camera that leans a little, flying forward looks slightly like turning and climbing. The map believed that at every photo, and its path bent.

It also happens low down, where every camera mount is slightly crooked. In a drawn 6 m pass at 1.2 m height with a mount 3° off, the old version ended up 0.75 m out. Now it stays within 0.15 m, and a test checks it.

## Not tested

Real photos from height, trees, hills, wind, fog, haze, seasons, night, and finding the place on a real satellite map during a flight. The ground pictures are sharp and seen straight from above, so real results will be worse.

## Repeat it

```bash
python tools/mapping/high_altitude_bench.py --ground FOLDER_OF_AERIAL_PICTURES --laps 1 --output output/my_height_test
```

We used the satellite pictures of [University-1652](https://github.com/layumi/University1652-Baseline), which aren't in this repository. Their scale was assumed to be 0.15 m per pixel.
