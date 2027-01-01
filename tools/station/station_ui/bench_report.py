"""The report of a Pixhawk bench test: what passed, what didn't and what wasn't tested. No Qt needed."""
from datetime import datetime
from html import escape
from pathlib import Path
import re

NEEDS_SKY = re.compile(r"\bGPS\b|need position estimate|3D fix", re.IGNORECASE)
NOT_TESTED = "Motors, propellers, the flight battery and the camera are not part of this test."
WORDS = dict(good="Good", warn="Look at this", bad="Problem", none="Not measured")


def sort_rows(rows):
    """(rows of this test, rows that need open sky). The camera isn't part of it."""
    here, sky = [], []
    for r in rows:
        if r["group"] == "Camera":
            continue
        outside = r["group"] == "GPS" or r["group"] == "Pixhawk's own checks" and NEEDS_SKY.search(r["name"])
        (sky if outside and r["level"] != "good" else here).append(r)
    return here, sky


def verdict(rows, hands):
    """(title, words, level). Nothing that is missing counts as passed."""
    here, sky = sort_rows(rows)
    bad, look = (sum(r["level"] in levels for r in here) for levels in (("bad",), ("warn", "none")))
    missing = [r["name"] for r in hands if not r["ok"]]
    words = f"{len(sky)} more need open sky. Check again outside. " if sky else ""
    if missing or not hands:
        words += f"Movements not done: {', '.join(missing) if hands else 'all'}. "
    words += NOT_TESTED
    if bad:
        return f"{bad} problem{'s' * (bad != 1)} to fix", words, "bad"
    if missing or not hands:
        return "No problems found, but the movement test isn't finished", words, "warn"
    if look:
        return f"No problems, {look} thing{'s' * (look != 1)} to look at", words, "warn"
    return "The Pixhawk passed the bench test", words, "good"


def page(result, hands, settings, when):
    title, words, _ = verdict(result["rows"], hands)
    here, sky = sort_rows(result["rows"])
    order = dict(bad=0, warn=1, none=2, good=3)

    def table(heading, rows):
        if not rows:
            return ""
        lines = "".join(f"<tr class={r['level']}><td>{WORDS[r['level']]}<td>{escape(r['group'])}<td>{escape(r['name'])}<td>{escape(r['detail'])}"
                        + (f"<br><small>{escape(r['fix'])}</small>" if r["fix"] else "") for r in sorted(rows, key=lambda r: order[r["level"]]))
        return f"<h2>{heading}</h2><table>{lines}</table>"
    moves = [dict(group="By hand", name=r["name"], level="good" if r["ok"] else "none", detail=r["detail"], fix="") for r in hands]
    text = lambda v: "missing" if v is None else f"{v:g}"
    changed = "".join(f"<li>{escape(n)}: {text(a)} → {text(b)}" for n, a, b in result.get("changed") or [])
    return ("<!doctype html><meta charset=utf-8><title>Pixhawk bench test</title><style>body{font:15px Segoe UI,sans-serif;max-width:900px;margin:2em auto;padding:0 1em}"
            "table{border-collapse:collapse;width:100%}td{border-bottom:1px solid #ddd;padding:6px;vertical-align:top}td:first-child{white-space:nowrap;font-weight:600}"
            ".bad td:first-child{color:#b3261e}.warn td:first-child{color:#8a5a00}.good td:first-child{color:#1b6e3c}</style>"
            f"<h1>Pixhawk bench test</h1><p>{when:%d %B %Y, %H:%M}</p><h2>{escape(title)}</h2><p>{escape(words)}</p>"
            + table("Checks", here) + table("Movement by hand", moves) + table("Needs open sky", sky)
            + (f"<h2>Changed since your saved good state</h2><ul>{changed}</ul>" if changed else "")
            + f"<p>{f'{len(settings)} settings are saved beside this page.' if settings else 'The settings could not be read, so there is no copy of them.'}</p>")


def save(folder, result, hands, settings, now=None):
    """Write the page, and the settings in the form QGroundControl and Mission Planner read. Returns the page's path."""
    when = now or datetime.now()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"pixhawk_test_{when:%Y%m%d_%H%M%S}.html"
    path.write_text(page(result, hands, settings, when), encoding="utf-8")
    if settings:
        path.with_suffix(".param").write_text("".join(f"{n},{settings[n]:.9g}\n" for n in sorted(settings)), encoding="ascii")
    return path
