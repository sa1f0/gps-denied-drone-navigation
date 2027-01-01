# SLAM: making the map while using it

Part of [GPS-denied drone navigation](../../README.md). Read [optical flow](optical_flow.md) and [SIFT and RANSAC](sift_and_ransac.md) first.

**SLAM** means *simultaneous localisation and mapping*: find out where you are and draw the map at the same time. It sounds impossible, since you need a map to know where you are, and need to know where you are to draw a map. The way out is to do both roughly, then fix both together.

![The map growing photo by photo](../images/steps/slam_map.gif)

*Our live SLAM on a simulated flight over an aerial photo ([LGL, www.lgl-bw.de](../images/steps/photos/README.md)).*

## You already have most of it

| Part of SLAM | What it does | In this project |
|---|---|---|
| **Front end** | Follows the movement from photo to photo | [Optical flow](optical_flow.md) |
| **Keyframes** | Keeps a few useful photos, not all | Flow and [the mapper](mapping.md) |
| **Loop closure** | Notices "I have been here before" | SIFT and RANSAC between photos |
| **Back end** | Moves all photos until everything agrees | Bundle adjustment in the mapper |
| **Relocalisation** | Finds itself again after getting lost | The network, SIFT and RANSAC |

The [live map](mapping.md#watch-the-map-being-drawn) does all of this on the Pi while the camera moves. [Test results](../results/slam.md). In simulation it also corrects the drone's position while flying. On the real drone it doesn't yet.

## Loop closure, the important part

You walk around a building with your eyes on your feet and count steps. When you are back at the door, your count says you are 2 m away from it. You know you are at the door, so the count is wrong. But where did the error happen? Probably a little everywhere. So you share the 2 m out over the whole walk, and **every** position on the way improves, not only the last one.

## The back end: a net of springs

![A chain of springs pulling itself straight](../images/steps/springs.gif)

Think of each photo as a ring lying on a table. Each match between two photos is a spring between their rings, with the length the match says. Flow gives springs between neighbours. A loop closure is a spring from the last ring to the first.

Let go, and the rings slide until the springs are as relaxed as possible. That is what the back end calculates. Strong matches are stiff springs. Weak ones are soft.

There are two kinds:

- **Pose graph**: only the photo positions move. Fast, and good enough for live use.
- **Bundle adjustment**: positions, heights and tilts move until the matched *points* land on the same spot. More exact and slower. [`ground_mapper.py`](../../localnav/ground_mapper.py) does this for flat ground.

Both are solved by repeating one step: pretend everything is a straight line near the current guess, solve that easy version, move there, and repeat. This is **Gauss–Newton**. Ours is **Levenberg–Marquardt**, which takes smaller steps when a step made things worse.

## One wrong spring ruins it

If the program thinks two different paving slabs are the same place, that spring pulls the map out of shape. Protection comes in layers:

1. SIFT and RANSAC must agree on many points, spread over the picture.
2. In the solver, a spring that is stretched far counts less. This is a **robust loss**.
3. After solving, pairs that still disagree with all the others are removed, and it is solved again.

Paving is the hard case, because it repeats.

## Try it

Ten steps around a loop, back to the start. Every step is measured a little too long.

```python
import numpy as np
true = np.array([1, 1, 1, 1, 1, -1, -1, -1, -1, -1.])      # five steps out, five back
measured = true + .10                                       # every step reads 10 cm too much

def solve(springs, count=11):
    rows, goal = [np.eye(count)[0] * 100], [0]              # ring 0 is nailed down
    for a, b, length, stiffness in springs:
        row = np.zeros(count)
        row[a], row[b] = -stiffness, stiffness
        rows.append(row)
        goal.append(length * stiffness)
    return np.linalg.lstsq(np.array(rows), np.array(goal), rcond=None)[0]

truth = np.r_[0, np.cumsum(true)]
steps = [(i, i + 1, m, 1) for i, m in enumerate(measured)]
alone = solve(steps)
closed = solve(steps + [(0, 10, 0, 10)])                    # "I am back where I started"
print("largest error, steps only :", abs(alone - truth).max().round(2), "m")
print("largest error, loop closed:", abs(closed - truth).max().round(2), "m")
```

The second error is exactly zero only because every step was wrong by the same amount. Give each step a different random error and run it again.

Then add a wrong spring, `(2, 7, 0, 10)`, and look at the whole result. One false match is enough to put a ring 60 cm out.

## Live SLAM for us

A sensible order, from easy to hard:

1. **Finish the hold on optical flow.** Everything else rests on it.
2. **Map first, then fly on it.** This works in simulation today, and suits an area we can fly over beforehand.
3. **Close loops during the flight.** The live map already does this with a small pose graph, beside the flow. In simulation it now corrects the drone's position too, [with these results](../results/slam.md#correcting-the-drone-in-flight-in-simulation). Next is the real drone.
4. **Tie it to a satellite map** for flying high. SLAM can't notice that everything is 5% too long. [Why](../results/high_altitude.md).
5. **Use a depth camera** for places that aren't flat, with a ready-made system.

![SLAM pulling a drifting path back, and wrong answers refused](../images/steps/correction.gif)

When the camera loses its place, it looks through every photo it kept:

![A photo compared with all kept photos](../images/steps/unlost.gif)

## Why not ORB-SLAM3?

[ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) is the best-known ready-made SLAM. We wrote our own instead ([`slam_map.py`](../../localnav/slam_map.py), [`slam_tracker.py`](../../localnav/slam_tracker.py)). **We have not run both on the same flight, so we can't say ours is more accurate.** The choice is about what each one expects.

| | ORB-SLAM3 | Ours |
|---|---|---|
| World | Any 3D scene: rooms, streets, machines | Flat ground, seen from above |
| What it finds | The camera's place and tilt in 3D, and a cloud of 3D points | Position north and east and the heading, and a picture of the ground |
| Following the camera | ORB points, matched from photo to photo | Optical flow |
| Recognising a place | ORB points and a "vocabulary" of typical ones, then a geometry check | RootSIFT points and RANSAC |
| Repairing the map | Bundle adjustment: camera places and 3D points | A pose graph: the position, direction and size of each photo |
| Real size with one camera | Only with an IMU | From the drone's height |
| Tilt, height and heading from the Pixhawk | No input for them | Used for every photo |
| Memory | 490 to 790 MB, [measured on a Pi 5](https://arxiv.org/abs/2611.16472) with a depth camera | 12 to 16 MB for the map of [our real flight](../results/slam.md#mapping-a-new-place) |
| Used and tested by others | Very widely | No |
| Licence | GPLv3 | MIT |

**Is it 2D against 3D?** Mostly, but not because ORB-SLAM3 can't look at flat ground. It solves a harder problem than ours. It has to work out tilt, height and the depth of every point. Our drone already measures its tilt and height, and the ground has almost no depth. With so much known, only position and heading are left to find.

The other reasons:

- **Size.** One camera alone can't tell 1 m from 2 m. ORB-SLAM3 learns it from an IMU, which [its authors](https://arxiv.org/abs/2007.11898) ran 200 times a second and which learns badly when the camera moves slowly. Our drone hovers, and our November recording has the Pixhawk's tilt only 10 times a second.
- **The result fits the next step.** We need a ground picture to fly on and to compare with a satellite photo, not a cloud of points.
- **Safety.** In ours, optical flow steers and SLAM only corrects it slowly. We could kill SLAM in simulated flights, and [the drone flew on](../results/slam.md#correcting-the-drone-in-flight-in-simulation).

Speed is *not* a reason. ORB-SLAM3 took [26 to 62 ms per photo](https://arxiv.org/abs/2611.16472) on a Pi 5, which is fast enough for 15 or more a second.

**Where ORB-SLAM3 is the better choice:** walls, stairs, trees or buildings in view, a camera that looks forward, or a depth camera such as the Gemini 335L. Ours bends the map when the ground isn't flat.

**What a fair comparison needs:** the same real flight through both, with the true positions. ORB-SLAM3's path from pictures alone must first be stretched to the right size, and then ours must be too. This is still to do.

## Other ready-made systems

All need a calibrated camera, and the ones with an IMU need good timing.

| System | Uses | Good to know |
|---|---|---|
| [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) | One or two cameras or depth, with or without IMU | The classic to learn from. Points, loop closure, several maps |
| [OpenVINS](https://github.com/rpng/open_vins) | Camera and IMU | A Kalman filter instead of springs. Very good documentation |
| [RTAB-Map](https://github.com/introlab/rtabmap) | Depth or stereo camera | Made for robots. Builds a 3D map |

A single camera without height or IMU can't know the size of anything: a model town looks like a real one. Our distance sensor solves that.

## Check yourself

- Why does a loop closure improve positions in the middle of the route?
- Why is one false loop closure worse than ten missed ones?
- What does SLAM do that optical flow with keyframes doesn't?

<details><summary>Answers</summary>

- The error is shared over all springs, so every ring moves.
- A missed one leaves the map as it was. A false one bends all of it.
- It recognises old places and then corrects the past, not only the present.

</details>

**Next:** [How our own map is made →](mapping.md)
