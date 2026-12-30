# Learn how this project works

Part of [GPS-denied drone navigation](../../README.md).

Work through one topic at a time: read the guide, open the code, change something, **guess the result before you run it**. When you can build a small version from an empty file, move on.

| | Topic | Start here | Then build it yourself |
|---|---|---|---|
| 1 | Camera geometry | [Our guide](camera_geometry.md), then [First Principles of Computer Vision](https://fpcv.cs.columbia.edu/), camera calibration | At 1.5 m with a 66° lens, how many millimetres is one pixel? Check with `camera_gsd` in [`geometry.py`](../../localnav/geometry.py) |
| 2 | Optical flow | [Our guide](optical_flow.md), then the same course, optical flow | Follow points between two phone photos with `cv2.calcOpticalFlowPyrLK` and draw arrows. Then read `_track` in [`flow_odometry.py`](../../localnav/flow_odometry.py) |
| 3 | SIFT and RANSAC | [Our guide](sift_and_ransac.md) | Write RANSAC for fitting a line through points with outliers, about 20 lines |
| 4 | Kalman filters | [Our guide](sensor_fusion.md), then [Kalman and Bayesian Filters in Python](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python), chapters 1 to 6 and 11 | A filter for one number, such as height from a noisy sensor. Then change `scale_sigma` in [`flow_fusion.py`](../../localnav/flow_fusion.py) and see which tests fail |
| 5 | Neural networks | [Our guide](neural_network.md), then [CS231n](https://cs231n.stanford.edu/) | Train a small network on photos of 10 places, and test it on 10 new ones |
| 6 | The Pixhawk: directions, clocks and its own filter | [Our guide](pixhawk_and_time.md), then [ArduPilot's EKF overview](https://ardupilot.org/copter/docs/common-apm-navigation-extended-kalman-filter-overview.html) | Open one of your flight logs and explain one position jump |
| 7 | SLAM | [Our guide](slam.md) and [how we make maps](mapping.md), then [14 Lectures on Visual SLAM](https://github.com/gaoxiang12/slambook-en) | Join topics 2, 3 and 4: a map made while flying |

Topics 1 to 4 explain most of what the drone does. Start with those.

## If you have one week

Each guide takes about 15 to 30 minutes, plus its small example. The examples only need Python with `numpy` and `opencv-python`.

| Day | Read | Then you can explain |
|---|---|---|
| 1 | [Camera geometry](camera_geometry.md) | How a pixel becomes a distance, and why height matters |
| 2 | [Optical flow](optical_flow.md) | How the drone knows it moved, and why it drifts |
| 3 | [SIFT and RANSAC](sift_and_ransac.md) | How two photos are lined up, and how wrong matches are caught |
| 4 | [The filter](sensor_fusion.md) | How flow and map matches are joined |
| 5 | [The neural network](neural_network.md) | How a place is recognised, and what went wrong the first time |
| 6 | [Pixhawk, directions and clocks](pixhawk_and_time.md) | What the Pi sends, and the three classic mix-ups |
| 7 | [SLAM](slam.md) and [our map](mapping.md) | How a map is made while flying, and what we still need |

## Questions to be able to answer

- Why does optical flow need the height? What happens if it reads 10% high?
- Why does flow drift, while map matching doesn't?
- Why isn't the match with the most points always right?
- A map match arrives one second late. Why can't you just use it as it is?
- Why did the first network do well on places it had trained on and badly on new ones?
- What would make the filter trust a wrong match?
- Why does coming back to a known place improve the whole map, and not only that place?
