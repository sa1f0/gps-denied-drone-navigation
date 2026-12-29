"""Join evaluation-only truth with camera estimates; never feeds the controller."""
import json
from pathlib import Path
import numpy as np


def main():
    truth = [json.loads(line) for line in Path("output/gazebo_truth.jsonl").read_text().splitlines()]
    vision = [json.loads(line) for line in Path("output/vision.jsonl").read_text().splitlines()]
    if not truth or not vision:
        raise RuntimeError("No independent truth or visual estimates recorded")
    timestamps = np.array([row["time"] for row in truth])
    ground_samples = [row["down"] for row in truth if row["time"] < vision[0]["time"] and
                      -.5 < row["down"] < 0]
    if not ground_samples:
        raise RuntimeError("No ground truth recorded before takeoff")
    launch_down = float(np.median(ground_samples))
    errors = []
    for row in vision:
        index = int(np.argmin(abs(timestamps-row["time"])))
        if abs(timestamps[index]-row["time"])<.2:
            errors.append(float(np.hypot(row["n"]-truth[index]["n"],row["e"]-truth[index]["e"])))
    if not errors:
        raise RuntimeError("Truth and vision clocks do not overlap")
    times = np.array([row["time"] for row in vision])
    result = {"aligned_estimates":len(errors),"horizontal_rmse_m":float(np.sqrt(np.mean(np.square(errors)))),
        "horizontal_p95_m":float(np.percentile(errors,95)),"visual_rate_hz":len(times)/(times[-1]-times[0]),
        "visual_gap_p95_s":float(np.percentile(np.diff(times),95)),"visual_gap_max_s":float(np.max(np.diff(times))),
        "independent_truth":True,"truth_used_by_controller":False}
    mission = json.loads(Path("output/sitl_mission.json").read_text())
    waypoint_errors = []
    waypoint_altitude_errors = []
    for waypoint in mission["waypoints"]:
        if "time" not in waypoint:
            continue
        index = int(np.argmin(abs(timestamps-waypoint["time"])))
        if abs(timestamps[index]-waypoint["time"]) >= .2:
            raise RuntimeError("Waypoint truth timestamp is not synchronized")
        n,e = waypoint["target_ne"]
        waypoint_errors.append(float(np.hypot(truth[index]["n"]-n,truth[index]["e"]-e)))
        # EKF barometric Z is relative to the initial vehicle height, whereas
        # Gazebo Z is relative to the ground-map plane.
        waypoint_altitude_errors.append(float(abs(truth[index]["down"]-launch_down-waypoint["down"])))
    result["waypoint_truth_errors_m"] = waypoint_errors
    result["waypoint_altitude_truth_errors_m"] = waypoint_altitude_errors
    result["launch_vehicle_height_above_map_m"] = -launch_down
    result["verified_mission"] = bool(mission["passed"] and len(waypoint_errors)==5 and
        max(waypoint_errors)<.5 and max(waypoint_altitude_errors)<.5 and
        result["horizontal_p95_m"]<.5 and result["visual_rate_hz"]>=4 and result["visual_gap_max_s"]<=1.)
    Path("output/sitl_accuracy.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__ == "__main__":
    main()
