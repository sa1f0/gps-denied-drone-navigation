"""Make printable A4 ground targets and the layout file used to score a run."""
import argparse
from datetime import datetime
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from localnav.ground_targets import path_layout, save_layout, save_pdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length-m", type=float, default=8.)
    parser.add_argument("--spacing-m", type=float, default=.5, help="Distance between sheets along the tape")
    parser.add_argument("--side-m", type=float, default=.25, help="Distance of each sheet centre from the tape")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    folder = args.output or Path("output") / f"flow_targets_{datetime.now():%Y%m%d_%H%M%S}"
    folder.mkdir(parents=True, exist_ok=False)
    layout = path_layout(args.length_m, args.spacing_m, args.side_m)
    save_layout(layout, folder / "layout.json")
    save_pdf(layout, folder / "targets_A4.pdf")
    print(f"Saved {len(layout['targets'])} sheets in {folder.resolve()}")


if __name__ == "__main__":
    main()
