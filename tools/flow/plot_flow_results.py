"""Draw the simulated hold results and the Pi timing as PNGs.

Position errors come from Gazebo's true pose, not from the drone's own estimate.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, INK, MUTED, GRID, AXIS = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LIMIT = .5
NAMES = {"clean": "No fault", "gps_jump": "GPS jumps 33 m", "delay100": "Images 100 ms late", "height10": "Height reads 10% high",
         "yaw5": "Camera turned 5°", "loss1s": "Vision lost for 1 s", "loss_long": "Vision lost for good",
         "pi_stops": "Pi stops"}
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 1, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "axes.titlesize": 11, "axes.titlelocation": "left"})


def rows(path, containing=""):
    with Path(path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if containing in line]


class Run:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.result = json.loads((self.folder / "result.json").read_text())
        self.case = self.result["case"]
        self.begin = self.result.get("vision_started_s")
        truth = rows(self.folder / "truth.jsonl")
        self.t = np.array([r["t"] for r in truth]) - (self.begin or 0)
        self.ne = np.array([(r["n"], r["e"]) for r in truth])
        self.up = np.array([r["up"] for r in truth])

    def window(self, start, end):
        """Position from the hold's first moment, and distance from it."""
        keep = (self.t >= start) & (self.t <= end)
        offset = self.ne[keep] - self.ne[self.t >= 0][0]
        return self.t[keep], offset, np.linalg.norm(offset, axis=1), self.up[keep]


def finish(figure, title, note, path, bottom=.28):
    inch = 1 / figure.get_figheight()
    figure.suptitle(title, x=.012, y=1 - .1 * inch, ha="left", va="top", fontsize=15, fontweight="semibold")
    figure.text(.012, .08 * inch, note, ha="left", va="bottom", fontsize=9, color=MUTED)
    figure.tight_layout(rect=(0, bottom * inch, 1, 1 - .42 * inch))
    figure.savefig(path, dpi=160, facecolor="white")
    plt.close(figure)
    print(path)


def limit(axis, vertical=False):
    line = axis.axvline if vertical else axis.axhline
    line(LIMIT, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)


def clean_holds(runs, folder):
    worst = max(r.result["true_drift"]["max_m"] for r in runs)
    figure, axes = plt.subplots(1, len(runs), figsize=(2.6 * len(runs) + .6, 4), sharex=True, sharey=True, squeeze=False)
    for index, (run, axis) in enumerate(zip(runs, axes[0])):
        _, offset, distance, _ = run.window(0, run.result["held_s"])
        axis.add_patch(plt.Circle((0, 0), LIMIT, fill=False, color=MUTED, lw=1.5, ls=(0, (6, 4))))
        axis.plot(offset[:, 1], offset[:, 0], color=BLUE, lw=1.6)
        axis.set(aspect="equal", xlim=(-.56, .56), ylim=(-.56, .56), title=f"Hold {index + 1}: max {distance.max():.3f} m",
                 xlabel="East (m)")
    axes[0, 0].set_ylabel("North (m)")
    finish(figure, f"Five 60 s vision holds stayed within {worst:.2f} m",
           "Seen from above. Dashed circle: 0.5 m limit. Gazebo simulation, no wind.", folder / "1_clean_holds_from_above.png", bottom=.6)

    figure, axis = plt.subplots(figsize=(9, 4.2))
    for run in runs:
        t, _, distance, _ = run.window(0, run.result["held_s"])
        axis.plot(t, distance, color=BLUE, lw=1.4, alpha=.65)
        if distance.max() > .1:
            peak = distance.argmax()
            axis.annotate(f"One sudden move of {distance[peak]:.2f} m,\nthen it corrected itself", (t[peak], distance[peak]),
                          xytext=(0, 8), textcoords="offset points", ha="center")
    limit(axis)
    axis.text(60, LIMIT + .012, "Limit 0.5 m", ha="right", color=MUTED)
    axis.set(xlim=(0, 60.5), ylim=(0, .58), xlabel="Seconds since switching from GPS to vision", ylabel="Distance from start of hold (m)")
    finish(figure, "Drift stayed below about 0.06 m, except for one brief move", f"One line per flight, {len(runs)} flights. Gazebo simulation, no wind.",
           folder / "2_clean_holds_drift.png")


def faults(runs, folder, clean_count):
    shown = [r for r in runs if r.case != "pi_stops"]
    shown.sort(key=lambda r: r.result["true_drift"]["max_m"])
    figure, axis = plt.subplots(figsize=(9, .55 * len(shown) + 1.9))
    values = [r.result["true_drift"]["max_m"] for r in shown]
    names = [NAMES[r.case] + (f" (worst of {clean_count})" if r.case == "clean" else "") for r in shown]
    axis.barh(range(len(shown)), values, height=.5, color=BLUE)
    limit(axis, vertical=True)
    axis.text(LIMIT - .006, len(shown) - .45, "Limit 0.5 m", ha="right", va="center", color=MUTED)
    for y, value in enumerate(values):
        axis.text(value + .006, y, f"{value:.3f}", va="center")
    axis.set(yticks=range(len(shown)), xlim=(0, .56), ylim=(-.6, len(shown) - .2), xlabel="Largest true drift during the hold (m)")
    axis.set_yticklabels(names, color=INK)
    axis.grid(axis="y", visible=False)
    axis.tick_params(axis="y", length=0)
    finish(figure, "Every fault stayed inside the limit while vision was in use",
           "\"Vision lost for good\" is measured until the return to GPS at about 20 s. One flight per fault,\nso small differences between bars mean little. Gazebo simulation, no wind.",
           folder / "3_faults.png")


def pi_stops(run, folder):
    stop = run.result["pi_stopped_s"] - run.begin
    landed = run.result["landed_s"] - run.begin
    t, _, distance, height = run.window(stop - 5, landed)
    t = t - stop
    noticed = next((r["received_monotonic_ns"] / 1e9 - run.begin - stop for r in rows(run.folder / "session/telemetry.jsonl", "STATUSTEXT")
                    if r["message"] == "STATUSTEXT" and "Land Mode" in r["fields"]["text"]), None)
    figure, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, height_ratios=(3, 2))
    for axis, values, label in zip(axes, (distance, height), ("Distance from hold (m)", "Height (m)")):
        axis.plot(t, values, color=BLUE)
        axis.set(ylabel=label, ylim=(0, None))
        for x in (0, noticed):
            if x is not None:
                axis.axvline(x, color=AXIS, lw=1.5)
    top = axes[0].get_ylim()[1]
    axes[0].text(-.15, top * .93, "Pi stops", ha="right")
    if noticed is not None:
        axes[0].text(noticed - .15, top * .93, f"Pixhawk notices after {noticed:.0f} s", ha="right")
    axes[0].annotate(f"{distance[-1]:.1f} m", (t[-1], distance[-1]), xytext=(-6, -16), textcoords="offset points", ha="right")
    axes[1].set_xlabel("Seconds after the Pi stopped")
    finish(figure, f"If the Pi dies during a hold, the drone drifts {distance.max():.1f} m before landing",
           "The pilot has to take over in this case. One flight. Gazebo simulation, no wind.", folder / "4_pi_stops.png")


def gps_jump(run, folder):
    end = run.result["held_s"]
    t, _, distance, _ = run.window(0, end)
    gps = [(r["received_monotonic_ns"] / 1e9 - run.begin, r["fields"]) for r in rows(run.folder / "session/telemetry.jsonl", "GPS_RAW_INT")]
    gps = np.array([(s, f["lat"] / 1e7 * 111319) for s, f in gps if 0 <= s <= end])
    shift = np.abs(gps[:, 1] - np.median(gps[gps[:, 0] < 10, 1]))
    figure, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True)
    axes[0].plot(gps[:, 0], shift, color=ORANGE)
    axes[0].set(ylabel="Shift (m)", title="GPS position reported to the Pixhawk", ylim=(0, 38))
    axes[1].plot(t, distance, color=BLUE)
    axes[1].set(ylabel="Distance (m)", title="Where the drone really was", ylim=(0, .58), xlabel="Seconds since switching to vision")
    limit(axes[1])
    axes[1].text(60, LIMIT + .015, "Limit 0.5 m", ha="right", color=MUTED)
    finish(figure, f"GPS jumped {shift.max():.0f} m and the drone moved {distance.max():.2f} m",
           "This shows the hold was not using GPS. The two panels use different scales. One flight. Gazebo simulation.", folder / "5_gps_jump.png")


def pi_timing(folder, output):
    data = [(fps, json.loads((folder / f"timing_{fps}fps.json").read_text())) for fps in (20, 30)]
    def pick(d, part):
        return next(v for k, v in d.items() if part in k and isinstance(v, (int, float)))
    figure, axis = plt.subplots(figsize=(7.5, 4))
    for offset, part, color, label in ((-.13, "p50", BLUE, "Typical (median)"), (.13, "p95", ORANGE, "Slow (95th percentile)")):
        values = [pick(d, part) for _, d in data]
        axis.bar(np.arange(2) + offset, values, .24, color=color, label=label)
        for x, value in enumerate(values):
            axis.text(x + offset, value + 2, f"{value:.0f}", ha="center")
    axis.set(xticks=(0, 1), ylabel="Photo taken to position ready (ms)", ylim=(0, 150))
    axis.set_xticklabels([f"{fps} images/s" for fps, _ in data], color=INK)
    axis.grid(axis="x", visible=False)
    axis.legend(frameon=False, loc="upper left")
    finish(figure, "The Pi keeps up at 20 images/s but not at 30", "Real Raspberry Pi 5 and Camera Module 3, still scene, nothing sent to a Pixhawk.",
           output / "6_pi_timing.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+", help="flow_hold result folders")
    parser.add_argument("--pi-timing", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    latest = {}
    for folder in args.folders:
        for path in sorted(folder.glob("*/result.json")):
            run = Run(path.parent)
            if run.begin is not None:
                latest.setdefault(run.case, {}).setdefault(folder, []).append(run)
    runs = {case: list(found.values())[-1] for case, found in latest.items()}
    if "clean" in runs:
        clean_holds(runs["clean"], args.output)
    faults([max(group, key=lambda r: (r.result.get("true_drift") or {"max_m": 0})["max_m"]) for group in runs.values()], args.output,
           len(runs.get("clean", [])))
    if "pi_stops" in runs:
        pi_stops(runs["pi_stops"][0], args.output)
    if "gps_jump" in runs:
        gps_jump(runs["gps_jump"][0], args.output)
    if args.pi_timing:
        pi_timing(args.pi_timing, args.output)


if __name__ == "__main__":
    main()
