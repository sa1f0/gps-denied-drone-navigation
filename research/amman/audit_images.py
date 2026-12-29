"""Audit Amman references before they enter evaluation.

This is deliberately a review gate, not a pretend semantic classifier:
metadata heuristics reject obvious non-campus material, while a contact sheet
and CSV let a person confirm each image. Only records explicitly marked
``accept`` are suitable for training/evaluation.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from PIL import Image


REJECT_WORDS = {
    "equation", "physics", "laboratory", "logo", "golden", "book", "pdf",
    "mcdonald", "hospital", "islamic", "aircraft", "airplane", "plane", "4x-htu",
}
SITE_WORDS = {
    "htu": {"htu", "hussein", "technical", "university"},
    "khbp": {"king", "hussein", "business", "park", "amman"},
    "ju": {"university", "jordan", "campus", "gate"},
    "gju": {"gju", "german", "campus", "university"},
    "psut": {"psut", "sumaya", "university", "technology"},
}


def title_for(record: dict) -> str:
    text = " ".join((record.get("title", ""), record.get("source_url", ""), record["path"])).lower()
    return " ".join("".join(character if character.isalnum() else " " for character in text).split())


def automatic_status(record: dict) -> tuple[str, str]:
    text = title_for(record)
    if record["site_id"] == "htu" and ("4x htu" in text or "htu add" in text):
        return "reject", "image_is_aircraft_or_equation_not_campus"
    rejected = sorted(word for word in REJECT_WORDS if word in text.split())
    expected = SITE_WORDS.get(record["site_id"], set())
    site_hit = sorted(word for word in expected if word in text.split())
    if rejected:
        return "reject", "obvious_non_site:" + ",".join(rejected)
    if not site_hit:
        return "review", "no_site_keyword"
    return "review", "metadata_only_confirm_visual_content"


def contact_sheet(dataset: Path, rows: list[dict], output: Path) -> None:
    columns = 4
    figure, axes = plt.subplots((len(rows) + columns - 1) // columns, columns,
                                figsize=(16, 4 * ((len(rows) + columns - 1) // columns)))
    axes = list(axes.flat) if hasattr(axes, "flat") else [axes]
    for axis, row in zip(axes, rows):
        image = Image.open(dataset / row["path"]).convert("RGB")
        axis.imshow(image)
        axis.set_title(f"{row['site_id']} #{row['index']} [{row['status']}]\n"
                       f"{Path(row['path']).name[:32]}", fontsize=8)
        axis.axis("off")
    for axis in axes[len(rows):]:
        axis.axis("off")
    figure.suptitle("Amman reference audit: ACCEPT only after visual confirmation", fontsize=16)
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def audit(dataset: Path) -> None:
    manifest_path = dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prior_decisions = {}
    review_path = dataset / "audit" / "review.csv"
    if review_path.exists():
        with review_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                decision = row.get("human_decision", "").strip().lower()
                if decision not in {"accept", "reject"}:
                    decision = row.get("status", "").strip().lower()
                if decision in {"accept", "reject"}:
                    prior_decisions[int(row["index"])] = decision
    rows = []
    for index, record in enumerate(manifest["records"]):
        if record["modality"] not in {"ground_reference", "video_frame_reference"}:
            continue
        status, reason = automatic_status(record)
        rows.append({**record, "index": index, "status": status, "reason": reason,
                     "human_decision": prior_decisions.get(index, "")})
    output = dataset / "audit"
    output.mkdir(exist_ok=True)
    with (output / "review.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["index", "site_id", "path", "source_url",
                                                     "license", "status", "reason", "human_decision"],
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    contact_sheet(dataset, rows, output / "contact_sheet.jpg")
    print(f"Wrote {len(rows)} records to {output / 'review.csv'}")
    print(f"Open {output / 'contact_sheet.jpg'} and set human_decision to accept/reject.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("data/amman"))
    args = parser.parse_args()
    audit(args.dataset)
