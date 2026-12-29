"""Static evaluation figure from independent Gazebo truth and image estimates."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def main():
    truth = [json.loads(row) for row in Path("output/gazebo_truth.jsonl").read_text().splitlines()]
    vision = [json.loads(row) for row in Path("output/vision.jsonl").read_text().splitlines()]
    if not truth or not vision:
        raise RuntimeError("No flight data")
    launch_height = json.loads(Path("output/sitl_accuracy.json").read_text())["launch_vehicle_height_above_map_m"]
    start,end = vision[0]["time"]-10,vision[-1]["time"]+5
    truth = [row for row in truth if start<=row["time"]<=end]
    fig,axes = plt.subplots(1,2,figsize=(11,5),layout="constrained")
    ax = axes[0]
    ax.imshow(Image.open("models/ground_textured/textures/ground.png"),extent=(-10,10,-10,10),alpha=.6)
    ax.plot([r["e"] for r in truth],[r["n"] for r in truth],color="#005da8",label="Gazebo truth",lw=2)
    ax.plot([r["e"] for r in vision],[r["n"] for r in vision],color="#ff8800",label="Image estimate",lw=1.2)
    ax.plot([0,0,2,2,0],[0,2,2,0,0],"k--o",label="Commanded waypoints",ms=4,lw=1)
    ax.set(xlim=(-4,4),ylim=(-4,4),xlabel="East (m)",ylabel="North (m)",title="Fixed local map, GPS disabled")
    ax.legend(fontsize=8,loc="upper left")
    ax.set_aspect("equal")
    ax = axes[1]
    ax.plot([r["time"]-start for r in truth],[-r["down"] for r in truth],color="#005da8",label="Physical altitude (truth)")
    ax.plot([r["time"]-start for r in vision],[r["altitude"] for r in vision],color="#ff8800",label="Barometric altitude")
    ax.axhline(5+launch_height,color="k",ls="--",lw=1,label="5 m climb above launch height")
    ax.set(xlabel="Elapsed time (s)",ylabel="Altitude above map (m)",title="Takeoff, waypoint flight and landing")
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    fig.savefig("output/sitl_flight.png",dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
