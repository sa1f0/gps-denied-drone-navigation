# Our SLAM and ORB-SLAM3 on the same flight

These files repeat [the comparison of 2 January 2027](../../docs/results/slam.md#faster-and-against-orb-slam3). The flight recording isn't in this repository.

1. On the PC, write the photos with the lens corrected: `python research/slam_comparison/export_flight.py SESSION TRUTH_FOLDER CAMERA.json FLIGHT_FOLDER`. `TRUTH_FOLDER` has a folder for each pass with the `positions.csv` from `build_ground_map.py`.
2. Copy the repository and `FLIGHT_FOLDER` to the Pi. Build [Pangolin 0.9.1](https://github.com/stevenlovegrove/Pangolin) and [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3), with `mono_flight.cc` added to its `CMakeLists.txt`. ORB-SLAM3 needed C++14 instead of C++11.
3. On the Pi, for each pass, one program at a time:

```bash
./mono_flight ORBvoc.txt flight.yaml FLIGHT_FOLDER/r1 results/orb_r1
python research/slam_comparison/play_ours.py FLIGHT_FOLDER/r1 results/ours_r1
```

4. On the PC: `python research/slam_comparison/score.py TRUTH_FOLDER results/*.txt`

`flight.yaml` is the normal setting. For the most sensitive one we used `nFeatures: 3000`, `iniThFAST: 10` and `minThFAST: 3`.
