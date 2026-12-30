# SLAM test results

30 December 2026. This is the new live map: it follows the camera, draws the ground and corrects itself when it recognises a place. [How SLAM works](../guides/slam.md). [How to run it](../guides/mapping.md#watch-the-map-being-drawn).

**It has never steered a drone, not even in simulation.** Each table says whether the pictures come from a real flight or were drawn by a computer.

## Mapping a new place

Our real X500 flight of 17 November, Pi camera, about 1 to 2 m high, worked out on a PC. Nothing about the place was given beforehand. The true positions come from a separate map made from all photos.

| Two passes over the courtyard | First, 16 m wide | Second, 7 m wide |
|---|---|---|
| Lost | 0% | 0% |
| Typical error | 0.07 m | 0.13 m |
| 95% of the time within | 0.17 m | 0.26 m |
| Photos kept | 81 | 65 |
| Memory | 16 MB | 12 MB |

This used **pictures only**. The size, direction and starting point were then fitted to the true positions, because pictures alone don't give those.

With the Pixhawk's tilt and the true height and heading, the map isn't fitted: typically 0.12 and 0.13 m, 95% within 0.40 and 0.28 m. Optical flow alone gave 0.11 and 0.23 m, 95% within 0.39 and 0.72 m. **So SLAM helped clearly in the second pass and not in the first.** In simulated flights that kept returning to the same ground, it was about as good as flow.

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

One map step takes 66 ms, 88 ms with the flow beside it. The flow then drops from 20 to 16.6 positions per second. The hottest reading was 67 °C.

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
python -m unittest tests.test_slam tests.test_station_tools
```

The code: [`slam_map.py`](../../localnav/slam_map.py) (the map), [`slam_tracker.py`](../../localnav/slam_tracker.py) (following the camera), [`moving_things.py`](../../localnav/moving_things.py) (leaves).
