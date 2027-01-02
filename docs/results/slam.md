# SLAM test results

30 December 2026, last changed 2 January 2027. This is the new live map: it follows the camera, draws the ground and corrects itself when it recognises a place. [How SLAM works](../guides/slam.md). [How to run it](../guides/mapping.md#watch-the-map-being-drawn).

**It has corrected a drone's position in simulation, never on the real drone.** Each table says whether the pictures come from a real flight or were drawn by a computer.

## Faster, and against ORB-SLAM3

On 2 January 2027 we made SLAM faster and ran it against [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) on **the same real flight, on the same Raspberry Pi 5, at real speed**. Both got the same photos and nothing else: 640 × 360 pixels, lens corrected, 20 a second. Three runs each.

| On the Pi 5, pictures only | ORB-SLAM3, as it comes | ORB-SLAM3, most sensitive | **Ours, now** | Ours, before |
|---|---|---|---|---|
| First pass, 34.5 m: place known | 33–39% | 40–51% | **99.8%** | 99.8% |
| Second pass, 25 m: place known | 0% | 12–13% | **99.8%** | 99.8% |
| First pass, typical error where known | 0.16–0.27 m | 0.12–0.28 m | **0.10–0.18 m** | 0.17 m (one run) |
| Second pass, typical error where known | none | 0.05–0.07 m | 0.11 m | 0.17 m (one run) |
| Following one photo, typical | **11–19 ms** | 25–37 ms | 25 ms | 31 ms |
| One map step, typical / average | | | **14 / 44 ms** | 110 / 116 ms |
| Processor (100% is one of four cores) | 49–83% | 93–124% | 86–89% | 139–140% |
| Memory of the whole program | 790–850 MB | 850–900 MB | **520–530 MB** | 510–520 MB |

- **ORB-SLAM3 lost the ground most of the time.** It needs many small corners that stay the same, and depth to start from. Plain ground seen from above gives it little of both. Bigger photos (1280 × 720) at a third of the speed didn't help: 19% and 0.2%.
- **Where it did know its place in the second pass, it was more exact than ours.** That was only an eighth of the pass.
- Each map it started was fitted to the true positions on its own, which favours ORB-SLAM3, since it started 2 to 5 of them. Ours made one map each time.
- "Most sensitive" means 3,000 points instead of 1,000 and lower limits for what counts as a corner.
- This is one flight over one courtyard. It says nothing about rooms or streets, which ORB-SLAM3 was made for.

**What made ours faster.** When optical flow already says roughly where the camera is, the map no longer runs SIFT. It draws the saved photo as the camera should see it now, and measures the few pixels that are left. SIFT still runs for every photo that is kept, and whenever the quick way isn't clear. The solver now works only on the parts of its equations that aren't zero, with the same result to a billionth of a metre.

**Impossible places are skipped.** While the place is known, SLAM always looked only at saved photos that overlap the view. Two searches still went through the whole map: the second check for loops after each saved photo, and finding the place again when lost. In the first, a third to nearly half of the photos it suggested were too far away to be seen. Now a saved photo only counts if the camera could have got there. The drone can't cross the map without passing what lies between, so the limit is a fifth of the shortest way through linked photos, plus the size of the view. When lost, 15 m for every second is added, or no limit if the height isn't known.

| On a PC, one thread, one run each | Search of the whole map | Comparing photos | Whole map work |
|---|---|---|---|
| Real flight, first pass | 614 → **103 ms** | 652 → 549 ms | 8.4 → 7.8 s |
| Real flight, second pass | 416 → **153 ms** | 805 → 717 ms | 9.7 → 9.5 s |
| UAV-VisLoc, 38.5 km | 4.5 → **1.5 s** | 1.9 → 1.8 s | 26.5 → 24.3 s |

On the Pi 5, two runs each, the average map step fell from 39 to 37 ms in the first pass and from 43 to 41 ms in the second. The slowest 5% start at 161 instead of 172 ms, and at 142 instead of 159 ms. A typical step stayed at 14 ms. The Pi table above is from before this change.

**The errors stayed the same.** We replayed both passes, pictures only, with the photos reaching the map at eight slightly different sets of moments. Old and new agreed within 3 mm in all 16 pairs. The moments themselves matter far more: they alone change the typical error between 0.08 and 0.25 m. Covering the camera for one second in every eight changed nothing either.

The versions before are kept as the tags `slam-original` and `slam-before-search-limit`.

## Against published work

**We can't say ours is better than most papers from 2025 and 2026.** Nobody has run them on our flight, and we couldn't get theirs: the download of the ALTO dataset was switched off. What can be put side by side:

| System | Speed | On |
|---|---|---|
| **Ours** | 20 photos a second, with about one of four cores | Raspberry Pi 5 |
| [OrthoSLAM](https://arxiv.org/abs/2612.04261) (Dec 2026), needs an aerial photo | 13 to 27 a second | NVIDIA A40 |
| [DPVO](https://arxiv.org/abs/2605.03678) | 18.6 a second | NVIDIA RTX 3090 |
| [DROID-SLAM](https://arxiv.org/abs/2605.03678) | about 12.8 a second | NVIDIA RTX 3090 |
| [MASt3R](https://arxiv.org/abs/2605.03678) | 5.8 a second | NVIDIA RTX 3090 |

Those systems see walls, trees and rooms in 3D. Ours only works on flat ground, which is the main reason it is so much lighter.

Accuracy, as average error in percent of the path, pictures only and fitted to the truth. **The flights are different, so this is not a ranking:**

| | Error |
|---|---|
| Ours, real aircraft photos over China, 466 m up, 38.5 km ([UAV-VisLoc](https://zenodo.org/records/19603534)) | 0.12%, 2.5% of photos lost |
| Ours, our X500 flight | 0.3 to 0.4% |
| Ours, aircraft photos from [VPAIR](https://zenodo.org/records/6473989), 9 km, never the same ground twice | **5.9%**, or 0.20% with the recorded tilt, heading and height |
| [Others, looking down from drones](https://arxiv.org/abs/2608.18632), average of all their flights | DROID-SLAM 2.88%, ORB-SLAM3 3.67%, DPVO 3.98%, VGGT-SLAM 2 4.71%, MASt3R 5.24% |
| The same, on their DJI flights | MASt3R 0.53%, DROID-SLAM 0.58% |

UAV-VisLoc is kind to us: the lines overlap, so the map corrects itself. VPAIR is a long way without coming back, and there pictures alone are poor.

## How much better can it get?

There is no proof that nothing can be faster. But we can measure what each limit is worth:

| Limit | Size | So |
|---|---|---|
| The camera | 20 photos a second | The Pi keeps up, so a faster program wouldn't give more positions. It would only leave more processor time for the rest |
| Noise in the photos | 0.001 pixel, if the camera never tilted and the ground were perfectly flat | Not what limits us |
| Our measuring of one point | 0.08 pixel | Not what limits us |
| The true positions | about ±4 cm | A better result couldn't be seen with this flight |
| **Camera tilt** | About 3° wrong in our recording, compared with the full map. At 1.5 m height that is 8 cm | **This is the limit** |

**Corrected later on 2 January.** We first wrote that the tilt was 5° wrong. Part of that was our own mistake: the camera was mounted backwards, and this test took the Pixhawk's tilt the wrong way round. All numbers here are with it the right way round.

**The test that shows it.** We gave the previous SLAM the camera tilt from the full map, instead of the Pixhawk's. Nothing else changed:

| Typical error, fast version before tilt was solved | Pixhawk's tilt | Tilt from the full map |
|---|---|---|
| First pass | 0.09 m | **0.03 m** |
| Second pass | 0.05 m | **0.014 m** |

Read this with care: the full map was made from the same photos, so part of the agreement comes for free.

**So SLAM now works out the tilt itself.** A leaning camera bends the picture's perspective, and the map uses that. It also allows for the skew that appears when a moving camera reads its rows one after another.

| RMS error | Before | Now |
|---|---|---|
| Drawn photos with exact truth, camera wobbling by 4° that the Pixhawk doesn't see | 0.16 m | **0.10 m** |
| Real flight with the Pixhawk, first pass | 0.11 m | 0.11 m |
| Real flight with the Pixhawk, second pass | 0.07 m | 0.07 m |
| The same, if the camera is taken as level, first pass | 0.15 m | 0.14 m |
| The same, if the camera is taken as level, second pass | 0.09 m | 0.09 m |
| Real flight, pictures only, average of six runs | 0.18 m | 0.18 m |
| UAV-VisLoc, 38.5 km, pictures only, average error | 55 m | **44 m** |
| VPAIR, 9 km, pictures only, average error | **3.8%** | 5.9% |
| Drawn, 100 m up, tilt 1° wrong, typical error | 3.6 m | **1.4 m** |
| Drawn, 100 m up, nothing wrong, typical error | **0.13 m** | 0.18 m |
| Drawn, 100 m up, five things wrong at once, typical error | **10.6 m** | 13.0 m |

**On our real flight it made no difference once the Pixhawk's tilt was used the right way round.** It helps when the tilt is wrong and nobody knows, such as with a crooked mount. So with a Pixhawk, SLAM now trusts the measured tilt to about 1°, and to about 3° without one. The two drawn rows at 100 m are from before that change. It costs a little when nothing is wrong, and more over buildings or on a long path that never returns. One run each, except where it says so.

On drawn photos, trusting the matches more brought the error down to 0.015 m. On the real flight the same setting made things worse, so we didn't use it. Real ground isn't perfectly flat and real photos are skewed. **The next real step is hardware:** tilt read at the moment of each photo, or a camera that reads all rows at once.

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

With the Pixhawk's tilt and the true height and heading, the map isn't fitted: typically 0.13 and 0.10 m, 95% within 0.27 and 0.21 m. Optical flow alone gave 0.15 and 0.27 m, 95% within 0.37 and 0.69 m. **So SLAM helped clearly in the second pass and a little in the first.** The tables further down that use this flight are from before the correction. This section and the ones below describe the version before 2 January, unless they say otherwise.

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

**With the faster SLAM of 2 January**, flown the same way, once each. Both passed:

| Fault | Largest corner error | Typical error of the position |
|---|---|---|
| None | 0.15 m | 0.10 m |
| Camera 3° crooked, which the program doesn't know | 0.25 m | 0.16 m |

With impossible places skipped, flown once more each: 0.17 and 0.35 m at the worst corner, typically 0.10 and 0.20 m. Both passed.

The first two are better than the 0.19 and 0.46 m above, but these are single flights, and the earlier ones differ from each other by about as much. An earlier try of the crooked flight ended early because the Pixhawk's messages stopped arriving while the PC was busy with other tests.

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

This was the version before 2 January. [The new one is faster](#faster-and-against-orb-slam3).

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

- **Without a Pixhawk, the camera should point straight down.** A wobble around that is worked out. A steady lean slowly spoils the size of the map, and it warns about this.
- **The ground must be flat.**
- **It has flown only in simulation.** Those were tested on recordings and drawn photos.
- **Compared with one other program**, ORB-SLAM3, on one flight.

## Repeat the tests

```bash
python tools/mapping/slam_bench.py --help
python tools/mapping/change_bench.py --help
python scripts/run_flow_hold_sitl.py clean yaw5 height10 lean3 --laps 4 --slam   # needs the simulator
python -m unittest tests.test_slam tests.test_slam_runtime tests.test_station_tools
```

The code: [`slam_map.py`](../../localnav/slam_map.py) (the map), [`slam_tracker.py`](../../localnav/slam_tracker.py) (following the camera), [`slam_runtime.py`](../../localnav/slam_runtime.py) (correcting the drone), [`moving_things.py`](../../localnav/moving_things.py) (leaves).
