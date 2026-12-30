# How optical flow and map matching work together

Part of [GPS-denied drone navigation](../../README.md).

The drone has two ways to know where it is. Each is weak where the other is strong.

| | Optical flow | Map matching |
|---|---|---|
| Answers | How far did I move since the last photo? | Where am I on the map? |
| How often | About 20 times a second | About once a second, and late |
| Weakness | Small errors build up over distance | Sometimes finds nothing, or the wrong place |

An **extended Kalman filter** joins them. Flow keeps the position up to date, and every map match pulls it back to the truth.

![Photos flowing through the quick and the slow path](../images/steps/whole.gif)

```text
camera ─┬─ optical flow, every photo ─────────────┐
        │                                         ├─ filter ─ position ─ Pixhawk (adds its own IMU)
        └─ network + SIFT + RANSAC, when free ────┘
                        ↑                              │
                        └── where to look on the map ──┘
```

![Position error over time, with and without the map](../images/flow_and_map.png)

*Two rendered flights in loops of 2.5 m radius at 0.5 m/s, with every map match arriving one second late.*

## What the filter keeps track of

Four numbers: **north, east, heading error and scale error**, and how unsure it is of each.

The last two are the useful trick. Flow drifts mostly because the height is a little wrong, which makes every movement too long or too short, or because the compass is a little wrong, which turns every movement. Map matches reveal both, so the filter learns them and corrects flow from then on. In the test above, height read 4% high and heading was 2° off. The filter worked out 3.8% and 1.9°.

It is an *extended* Kalman filter because turning and stretching a movement isn't linear. The filter uses the slope at the current estimate instead.

## Two steps, over and over

![A growing and shrinking circle of doubt around the drone](../images/steps/fusion.gif)

**1. Predict**, for every photo. Turn and stretch the flow movement by the current corrections, then add it to the position. The filter becomes a little less sure.

**2. Correct**, for every map match. Compare the match with where the filter thought it was. Move part of the way towards it:

```text
new position = old position + gain × (match − old position)
```

The **gain** is between 0 and 1. If the filter is unsure and the match is good, it is close to 1. If the filter is already sure, it is close to 0. After correcting, the filter is more sure.

## Three problems it has to solve

**The match is late.** It says where the drone *was* a second ago. The filter keeps its last five seconds, goes back to when the photo was taken, corrects that moment, then replays the movements since. In our tests a delay of 2 s was almost as good as no delay.

**The match may be wrong.** The filter knows how far off a right match could be. Anything further away is refused. If three matches in a row are refused but agree with each other, the filter accepts that it was the one that was wrong. This check comes on top of RANSAC's own.

**The drone mustn't jump.** The estimate is corrected at once, but the position sent to the Pixhawk moves there at no more than 0.3 m/s.

## Telling the matcher where to look

From 1.5 m up, one patch of asphalt looks like any other to the network. In our rendered test, it ranked the right piece of the map 6th to 47th out of 64, about as good as guessing. Given the right piece, SIFT and RANSAC matched 9 of 10 photos, with 95 to 99% of points agreeing.

So the filter tells the matcher which pieces are nearby. The network is only needed to find the first position, or a lost one.

| Rendered test | Network picks 5 pieces | Filter says where to look |
|---|---|---|
| Photos located | 2 of 69 | **66 of 69** |
| Pieces checked per photo | 5 | **1** |
| Time per photo on a PC | 456 ms | **260 ms** |

## Results so far

| Rendered flight, 70 s | Flow alone, largest / final error | Together, largest / final error |
|---|---|---|
| Height 4% high, heading 2° off | 0.27 / 0.13 m | **0.11 / 0.05 m** |
| Same, no vision for 3 s | 1.81 / 1.68 m | 1.52 / **0.05 m** |
| Same as the first on other ground, matches 2 s late | 0.27 / 0.13 m | 0.26 / 0.21 m |

Errors are measured from the starting point. In the last row the map was first found after 12 s, once flow had already drifted. That early drift stays in the distance from the start, but the position on the map was right to about 1 cm.

**These are rendered pictures, not flights.** The map was made from the same ground, only blurred, relit and with noise added, so real errors will be larger.

### In the flight simulator

The same code flew 60 s holds at 1.5 m in Gazebo with ArduCopter 4.7.2, using MobileNetV4-Small. Drift is measured from the simulator's true position. The limit is 0.5 m.

| Hold on flow and map | Largest true drift |
|---|---|
| No fault | 0.08 m |
| Height reads 10% high | 0.08 m |
| Camera turned 5° | 0.07 m |
| Images 100 ms late | 0.08 m |
| GPS jumps 33 m | 0.10 m |
| Vision lost for 1 s | 0.07 m |
| Vision lost for good after 20 s | 0.07 m, then back to GPS and landed |

In the six full-length flights about 94% of photos were matched, typically within 7 mm of the true position and never more than 2.2 cm off. Matches were about 0.4 s old on a PC.

A hover barely drifts, so flow alone passes these holds too. The map matters on longer routes. Here the drone flew the same 20 m loop twice, 40 m in all at 0.5 m/s. The numbers are the largest true error at a corner:

| 40 m route | Flow alone | Flow and map |
|---|---|---|
| No fault | 0.15 m | **0.06 m** |
| Height reads 10% high | 0.28 m | **0.09 m** |
| Camera turned 5° | **0.75 m, failed** | **0.12 m** |

There was no wind, and the map was a degraded copy of the same ground. Results with a map [the drone made itself](mapping.md) are less accurate but also pass. On the Pi, flow and matcher together give 13 to 16 positions per second on a recorded flight ([timings](../results/pi_and_real_flight.md#optical-flow)). None of this has flown on the drone.

## Where it is in the code

| What | File |
|---|---|
| The filter | [`localnav/flow_fusion.py`](../../localnav/flow_fusion.py) |
| Running both side by side | [`localnav/fused_runtime.py`](../../localnav/fused_runtime.py) |
| Optical flow | [`localnav/flow_odometry.py`](../../localnav/flow_odometry.py) |
| The rendered test | [`tools/flow/fusion_bench.py`](../../tools/flow/fusion_bench.py) |
| Its checks | [`tests/test_flow_fusion.py`](../../tests/test_flow_fusion.py) |
