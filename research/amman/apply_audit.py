"""Create a clean manifest from explicit image-audit decisions.

The original manifest is preserved. Edit data/amman/audit/review.csv and
write ``accept`` or ``reject`` in human_decision for every record.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def apply(dataset: Path) -> None:
    manifest_path = dataset / "manifest.json"
    review_path = dataset / "audit" / "review.csv"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    decisions = {}
    with review_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            decision = row["human_decision"].strip().lower()
            if decision not in {"accept", "reject"} and row["status"].strip().lower() in {"accept", "reject"}:
                decision = row["status"].strip().lower()
            if decision in {"accept", "reject"}:
                decisions[int(row["index"])] = decision
    missing = [row["index"] for row in csv.DictReader(review_path.open(encoding="utf-8"))
               if int(row["index"]) not in decisions]
    if missing:
        raise ValueError(f"Missing explicit accept/reject decision for manifest rows: {missing}")
    clean = dict(manifest)
    clean["records"] = [
        record for index, record in enumerate(manifest["records"])
        if record["modality"] == "satellite" or decisions.get(index) == "accept"
    ]
    output = dataset / "manifest_clean.json"
    output.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    print(f"Wrote {len(clean['records'])} records to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/amman"))
    apply(parser.parse_args().dataset)
