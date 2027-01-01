"""Draw the true paths of repeated simulated routes on vision on top of each other.

python tools/flow/plot_vision_routes.py output/simulation/vision_routes_20270101 docs/images/vision_routes.png
Positions come from Gazebo, not from the drone's own estimate.
"""
import json
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

from plot_flow_results import BLUE, INK, MUTED, ORANGE, rows


def path(folder):
    """True metres (right, forward) of the nose on the ground, from where vision took over, and the corners."""
    mission = json.loads(next(folder.glob("datasets/*/result.json")).read_text())
    begin, truth = mission["vision_started_s"], rows(folder / "truth.jsonl")
    w, x, y, z = truth[0]["q"]
    nose = math.pi / 2 - math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    flown = np.array([(r["n"], r["e"]) for r in truth if begin <= r["t"] <= begin + mission["held_s"]])
    turn = np.array([[-math.sin(nose), math.cos(nose)], [math.cos(nose), math.sin(nose)]])
    return (flown - flown[0]) @ turn.T


figure, panels = plt.subplots(1, 2, figsize=(9, 4.9), width_ratios=(1, 2.1), layout="constrained")
for panel, name, corners in ((panels[0], "line", [(0, 0), (0, 5)]), (panels[1], "square", [(0, 0), (0, 5), (5, 5), (5, 0), (0, 0)])):
    folders = [p.parent for p in Path(sys.argv[1]).glob(f"*/vision_{name}*/truth.jsonl")]
    flights = {height: [path(f) for f in folders if ("_3m" in f.name) == (height == 3)
                        and "held_s" in json.loads(next(f.glob("datasets/*/result.json")).read_text())] for height in (1.5, 3)}
    for (height, flown), colour in zip(flights.items(), (BLUE, ORANGE)):
        for i, line in enumerate(flown):
            panel.plot(*line.T, color=colour, lw=1, alpha=.75, label=None if i else f"{height:g} m high, {len(flown)} flights")
    panel.plot(*np.array(corners).T, color=INK, lw=1, ls=(0, (4, 4)), label="Planned")
    for corner in set(corners[1:]):
        panel.add_patch(plt.Circle(corner, .5, fill=False, color=MUTED, lw=.8))
    panel.set(aspect="equal", title=f"5 m {name}", xlabel="Metres to the right", ylabel="Metres forward" if name == "line" else "")
    panel.set_xlim((-1.2, 1.2) if name == "line" else (-.9, 5.9))
    panel.set_ylim(-.9, 5.9)
    panel.set_yticks(range(6))
panels[1].legend(loc="center", frameon=False)
figure.suptitle("Flown by camera alone, in the simulator. Circles: 0.5 m limit", x=.01, ha="left", fontsize=12)
figure.savefig(sys.argv[2], dpi=150)
