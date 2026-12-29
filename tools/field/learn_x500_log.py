"""Lesson 1. Read the evidence at the end of a GUIDED CSV."""

import argparse
import csv
from pathlib import Path


def inspect(trajectory):
    with trajectory.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    complete = []
    for line_number, row in enumerate(rows, start=2):
        if None in row or any(value is None for value in row.values()):
            print(f"CSV line {line_number} has the wrong number of fields.")
            continue
        complete.append(row)

    print(f"Read {len(rows)} data rows. {len(complete)} had the expected number of fields.")
    if not complete:
        return

    last = complete[-1]
    seconds = float(last["seconds"])
    height = float(last["height_m"])
    mode = int(last["mode"])
    armed = last["armed"] == "True"
    print(f"Last complete row at {seconds:.3f} s, height {height:.3f} m, mode {mode}, armed {armed}.")
    print(f"Companion phase was {last['phase']!r}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    args = parser.parse_args()
    inspect(args.trajectory)
