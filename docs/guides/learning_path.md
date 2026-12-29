# Learn how this project works

Part of [GPS-denied drone navigation](../../README.md).

Work through one topic at a time: read the guide, open the code, change something, **guess the result before you run it**. When you can build a small version from an empty file, move on.

| | Topic | Start here | Then build it yourself |
|---|---|---|---|
| 1 | Camera geometry | [First Principles of Computer Vision](https://fpcv.cs.columbia.edu/), camera calibration | At 1.5 m with a 66° lens, how many millimetres is one pixel? Check with `camera_gsd` in [`geometry.py`](../../localnav/geometry.py) |
| 2 | Optical flow | The same course, optical flow | Follow points between two phone photos with `cv2.calcOpticalFlowPyrLK` and draw arrows. Then read `_track` in [`flow_odometry.py`](../../localnav/flow_odometry.py) |
| 3 | SIFT and RANSAC | [Our guide](sift_and_ransac.md) | Write RANSAC for fitting a line through points with outliers, about 20 lines |
| 4 | Kalman filters | [Our guide](sensor_fusion.md), then [Kalman and Bayesian Filters in Python](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python), chapters 1 to 6 and 11 | A filter for one number, such as height from a noisy sensor. Then change `scale_sigma` in [`flow_fusion.py`](../../localnav/flow_fusion.py) and see which tests fail |
| 5 | Neural networks | [Our guide](neural_network.md), then [CS231n](https://cs231n.stanford.edu/) | Train a small network on photos of 10 places, and test it on 10 new ones |
| 6 | The Pixhawk's own filter | [ArduPilot's EKF overview](https://ardupilot.org/copter/docs/common-apm-navigation-extended-kalman-filter-overview.html) | Open one of your flight logs and explain one position jump |
| 7 | SLAM | [Our mapping guide](mapping.md), then [14 Lectures on Visual SLAM](https://github.com/gaoxiang12/slambook-en) | Join topics 2, 3 and 4: a map made while flying |

Topics 1 to 4 explain most of what the drone does. Start with those.

## Questions to be able to answer

- Why does optical flow need the height? What happens if it reads 10% high?
- Why does flow drift, while map matching doesn't?
- Why isn't the match with the most points always right?
- A map match arrives one second late. Why can't you just use it as it is?
- Why did the first network do well on places it had trained on and badly on new ones?
- What would make the filter trust a wrong match?
- Why does coming back to a known place improve the whole map, and not only that place?
