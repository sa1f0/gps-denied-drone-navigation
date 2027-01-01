# SLAM test results

30 December 2026. This is the new live map: it follows the camera, draws the ground and corrects itself when it recognises a place. [How SLAM works](../guides/slam.md). [How to run it](../guides/mapping.md#watch-the-map-being-drawn).

**It has corrected a drone's position in simulation, never on the real drone.** Each table says whether the pictures come from a real flight or were drawn by a computer.

## Mapping a new place

Our real X500 flight of 17 November, Pi camera, about 0.5 to 3 m high, worked out on a PC. Worked out again on 1 January 2027 with the calibrated lens and the camera turned the right way ([why](pi_and_real_flight.md#accuracy-on-the-real-flight)). Nothing about the place was given beforehand. The true positions come from a separate map made from all photos.

| Two passes over the courtyard | First, 16 m wide | Second, 7 m wide |
|---|---|---|
| Lost | 0% | 0% |
| Typical error | 0.11 m | 0.08 m |
| 95% of the time within | 0.30 m | 0.23 m |
| Photos kept | 81 | 65 |
| Memory | 16 MB | 12 MB |

This used **pictures only**. The size, direction and starting point were then fitted to the true positions, because pictures alone don't give those.

With the Pixhawk's tilt and the true height and heading, the map isn't fitted: typically 0.13 and 0.10 m, 95% within 0.27 and 0.21 m. Optical flow alone gave 0.15 and 0.27 m, 95% within 0.37 and 0.69 m. **So SLAM helped clearly in the second pass and a little in the first.** The tables further down that use this flight are from before the correction.

## Correcting the drone in flight, in simulation

Optical flow steers. SLAM runs beside it and slowly pulls the position back when it recognises ground. The drone flew an 80 m route on the camera, four times around the same square. One flight each, limit 0.5 m.

| Fault | Largest corner error, flow alone | With SLAM |
|---|---|---|
| None | 0.13 m | 0.19 m |
| Heading 5° wrong | **0.77 m, failed** | **0.66 m, failed** |
| Height reads 10% high | 0.43 m | 0.49 m |
| Camera 3° crooked | 0.41 m | 0.46 m |

**On this route SLAM was safe, but it didn't help.** It came out 5 or 6 cm worse in three cases and 11 cm better in one. With one flight each, that can be chance. Two reasons:

- Flow drifts little over ground this good, so there was little to correct.
- A wrong heading or height bends the map in the same way as the path. SLAM then agrees with the mistake. Only something from outside can show it, such as a satellite map.

**When SLAM goes wrong, the drone keeps flying.** Two flights with the map code from just before the fix below:

| What happened | Largest corner error with SLAM |
|---|---|
| SLAM's program was killed after 40 s | 0.19 m, flow carried on |
| Vision lost for 1 s | 0.16 m |

The flight app has this as a [switch](../hardware/x500_station.md#correct-the-drift-with-slam). Its 60 s hold moved [6 cm at most](../optical_flow_hold.md#the-x500-station-pi-program-flown-in-gazebo) in simulation, with or without SLAM.

In a replay of a recorded simulated flight, every fifth SLAM answer was made wrong on purpose. All of those were refused. An answer is about 0.2 s old when it arrives, and it corrects the position at no more than 0.2 m/s.

**A mistake these tests found.** With a camera mounted slightly crooked, the map bent and SLAM made flow worse. The map now allows for a small lean it wasn't told about. In a drawn 6 m pass with 3° of lean, the error fell from 0.75 m to under 0.15 m.

## Moving fast

Same real flight, with photos skipped to imitate more speed. The table shows how much of the time each version was lost, first / second pass.

| Speed | Old live map | New one |
|---|---|---|
| As flown | 2.3 / 3.8% | **0 / 0%** |
| 2 times faster | 9.9 / 9.1% | **0 / 1.6%** |
| 4 times faster | 9.9 / 9.1% | **1.7 / 4.4%** |
| 4 times faster, smeared by 15 pixels | 15.9 / 12.5% | **7.9 / 6.3%** |
| 6 times faster | 17.8 / 13.1% | 20.8 / 8.0% |

**Six times faster is the limit.** Neighbouring photos then hardly overlap.

On a faint floor drawn by a computer, at 3 m/s, the old version was lost 21% of the time with a 10 ms shutter and 76% with 30 ms. The new one was never lost.

Why it is better:

- **It follows every photo with optical flow**, and uses the slower SIFT and RANSAC only to tie photos to the map. The old one used SIFT for everything.
- **A lost camera is compared with every kept photo**, not only the latest one.
- **Memory stays small.** It keeps a photo only when the camera has moved on, about 0.2 MB each.

## On the Raspberry Pi 5

| | Photos followed per second | Place known | Processor used |
|---|---|---|---|
| Live camera, still scene | 20 of 20 | 99% | |
| 40 s of the flight recording at real speed | 20 of 20 | 99.8% | 46% |
| Same, with the flight's own optical flow as well | 20 of 20 | 99.8% | 63% |

One map step takes 66 ms, 88 ms with the flow beside it. In the same program, SLAM slowed the flow to 16.6 positions per second, so it now runs in a program of its own.

**A correction.** This page used to say that SLAM then costs the flow nothing. That test was too easy: the recording had a heading for only about half the photos, so half the time the flow had nothing to do. On 31 December 2026 we repeated it with the whole flight app program, a heading for every photo and recording switched on:

| 28 s of the flight recording at real speed | Photos followed per second | Photo to position, typical / slowest 5% | Processor used | SLAM's answers |
|---|---|---|---|---|
| Flow alone | 19.3 and 20.0 | 64 / 82–90 ms | 63% | |
| With SLAM as it was | 17.7 | 133 / 168 ms | 77% | 0.27 s old |
| **With SLAM as it is now** | **18.9** | **77 / 146 ms** | 72% | 0.32 s old |

SLAM now uses one thread, gets only the processor time that nothing else wants, and looks at a photo every 0.4 s. In the slowest single second, 7 to 9 photos were followed with SLAM. Flow alone had one such second in one of its two runs. The hottest reading was 75 °C.

## When the ground has changed

Can one photo find its place on a map made earlier? Drawn by a computer, on a faint floor with random texture. "No place" means it said so instead of guessing.

| What changed | Right | Wrong | No place |
|---|---|---|---|
| Nothing | 100% | 0% | 0% |
| Half the light | 88% | 0% | 12% |
| Wet patches | 100% | 0% | 0% |
| Hard shadows | 75% | 0% | 25% |
| Leaves on 10% of the ground | 100% | 0% | 0% |
| Leaves on 30% | 29% | 0% | 71% |
| Leaves on 50% | 0% | 0% | 100% |
| **Low sun from the side** | 0% | 0% | **100%** |

On a picture of real paving it did worse, 75% with nothing changed, and up to 2% were wrong. That picture partly repeats itself, which explains some of the wrong ones.

**Low sun is the biggest gap.** It turns the shading of every small bump around. A map is best made at the time of day you fly. This needs real recordings on different days.

## Leaves and dust blown about by the propellers

Drawn by a computer: leaves keep moving through the picture while the camera moves at 1 m/s.

| Ground covered | Faint floor, before → now | Real paving, now |
|---|---|---|
| 2% | not measured | 0% lost |
| 10% | 65% → **0%** lost | 46% lost |
| 30% | about 77% lost | not measured |

When the normal method fails, the program now lines two photos up, removes the parts that still differ, and tries again.

**The flight's own optical flow is weaker here.** With 5% of a faint floor covered, about 57 moving leaves, it gave no answer 98% of the time. The same fix brings that to 0% there, but only from 99% to 69% on real paving. It exists as `ignore_moving` and is **off**, because it hasn't been tried in a simulated flight yet. In these tests the flow reported "no answer", not a wrong position.

## What it can't do

- **Without a Pixhawk, the camera must point straight down.** Leaning slowly spoils the size of the map. It warns about this, but doesn't correct it.
- **The ground must be flat.**
- **Compared only with our own older version**, not with other people's programs.

## Repeat the tests

```bash
python tools/mapping/slam_bench.py --help
python tools/mapping/change_bench.py --help
python scripts/run_flow_hold_sitl.py clean yaw5 height10 lean3 --laps 4 --slam   # needs the simulator
python -m unittest tests.test_slam tests.test_slam_runtime tests.test_station_tools
```

The code: [`slam_map.py`](../../localnav/slam_map.py) (the map), [`slam_tracker.py`](../../localnav/slam_tracker.py) (following the camera), [`slam_runtime.py`](../../localnav/slam_runtime.py) (correcting the drone), [`moving_things.py`](../../localnav/moving_things.py) (leaves).
