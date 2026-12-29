"""Replay X500 camera recordings and compare horizontal motion with raw GPS and surveyed positions."""

import argparse
from bisect import bisect_left
from collections import Counter
import csv
from dataclasses import asdict
from datetime import datetime
from html import escape
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.field.learn_x500_flow import estimate_shift
from localnav.dataset import finite
from localnav.field_replay import ReplayOptions, estimate_session, raw_gps_samples


METHODS = {"raw": "Uncompensated flow", "flow": "Attitude-compensated flow", "fused": "Flow + verified map fixes"}


def score_positions(rows, samples, offsets_allowed, available):
    """Time interpolation stays in one visual tracking segment. Align at most once."""
    times = [row["seconds"] for row in rows]
    aligned = {}
    errors = {method: [] for method in METHODS}
    records = []
    residuals = []
    for seconds, reference, accuracy, fix_type in samples:
        index = bisect_left(times, seconds)
        values = {"seconds": seconds, "north_m": reference[0], "east_m": reference[1],
                  "gps_h_acc_m": accuracy, "gps_fix_type": fix_type}
        residual = {}
        for method in available:
            if index < len(times) and times[index] == seconds:
                pose = rows[index][method]
            elif index == 0 or index == len(times):
                pose = None
            else:
                before, after = rows[index - 1], rows[index]
                segment_key = "raw_segment" if method == "raw" else "flow_segment"
                if before[method] is None or after[method] is None or before[segment_key] != after[segment_key]:
                    pose = None
                else:
                    proportion = (seconds - times[index - 1]) / (times[index] - times[index - 1])
                    pose = before[method] + proportion * (after[method] - before[method])
            error = None
            if pose is not None:
                if method not in aligned:
                    aligned[method] = reference - pose if offsets_allowed else np.zeros(2)
                error = float(np.linalg.norm(pose + aligned[method] - reference))
                errors[method].append(error)
                residual[method] = pose - reference
            values[method + "_error_m"] = error
        records.append(values)
        residuals.append(residual)
    common = [residual for residual in residuals if all(method in residual for method in available)]
    metrics = {method: {
        **error_metrics(errors[method], len(records)),
        "common_timestamps": error_metrics(
            [float(np.linalg.norm(residual[method] - (common[0][method] if offsets_allowed else 0.)))
             for residual in common], len(records)),
    } for method in available}
    return records, aligned, metrics


def error_metrics(errors, total):
    return {"samples": len(errors), "reference_samples": total,
            "coverage": len(errors) / total if total else None,
            "median_m": float(np.median(errors)) if errors else None,
            "rmse_m": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
            "p95_m": float(np.percentile(errors, 95)) if errors else None,
            "max_m": max(errors) if errors else None,
            "fraction_under_5m": sum(value < 5. for value in errors) / len(errors) if errors else None}


def read_survey(path):
    if path is None:
        return []
    results = []
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"seconds", "north_m", "east_m"} <= set(reader.fieldnames or []):
            raise ValueError("Reference CSV needs seconds,north_m,east_m headers.")
        for line, row in enumerate(reader, 2):
            try:
                seconds, north, east = map(float, (row["seconds"], row["north_m"], row["east_m"]))
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid surveyed position on CSV line {line}.") from error
            if not all(map(finite, (seconds, north, east))) or seconds < 0:
                raise ValueError(f"Invalid surveyed position on CSV line {line}.")
            results.append((seconds, np.array([north, east]), None, None))
    results.sort(key=lambda value: value[0])
    if len({point[0] for point in results}) != len(results):
        raise ValueError("Use one surveyed position per timestamp.")
    return results


def gps_points(raw, origin):
    if not raw:
        return []
    if origin is None:
        lat0, lon0 = raw[0][1]
    else:
        lat0, lon0 = origin["latitude_deg"], origin["longitude_deg"]
        if not finite(lat0) or not finite(lon0) or abs(lat0) > 90 or abs(lon0) > 180:
            raise ValueError("Invalid map-centre latitude or longitude.")
    meters_per_degree = math.pi * 6378137 / 180
    cos_lat = math.cos(math.radians(lat0))
    return [(time, np.array([(lat - lat0) * meters_per_degree,
                            ((lon - lon0 + 180) % 360 - 180) * meters_per_degree * cos_lat]), accuracy, fix)
            for time, (lat, lon), accuracy, fix in raw]


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def longest_gap(rows, key):
    start = None
    longest = 0.
    previous = rows[0]["seconds"]
    for row in rows:
        seconds = row["seconds"]
        if row[key] is None and start is None:
            start = previous
        if start is not None:
            longest = max(longest, seconds - start)
            if row[key] is not None:
                start = None
        previous = seconds
    return longest


def review(session, output, *, options=None, map_path=None, calibration=None, truth=None, encoders=None):
    options = options or ReplayOptions()
    independent_reference = read_survey(truth)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(781)
    rows, field, zero, quality = estimate_session(session, options, estimate_shift, map_path, calibration,
                                                  encoders=encoders)
    start, end = rows[0]["seconds"], rows[-1]["seconds"]
    raw_gps = sorted((row for row in raw_gps_samples(session, zero) if start <= row[0] <= end),
                     key=lambda row: row[0])
    origin = field.origin if field is not None else None
    gnss = gps_points(raw_gps, origin)
    absolute = (["raw", "flow"] if options.start_ne_m is not None else []) + (["fused"] if field else [])
    enabled = list(METHODS) if field else ["raw", "flow"]
    references = []
    if gnss:
        references.append(("gps_drift", "Here3 displacement agreement after one translation alignment",
                           gnss, True, enabled))
        if origin is not None and absolute:
            references.append(("gps_absolute", "Absolute disagreement with raw Here3 fixes",
                               gnss, False, absolute))
    survey = [row for row in independent_reference if start <= row[0] <= end]
    if survey and absolute:
        references.append(("survey_absolute", "Absolute error at supplied independent survey timestamps",
                           survey, False, absolute))
    elif survey:
        references.append(("survey_drift", "Survey displacement agreement after one translation alignment",
                           survey, True, enabled))

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    decision_counts = Counter(row["correction_status"] for row in rows)
    ranked = [row["retrieval_ms"] for row in rows if row["retrieval_ms"] is not None]
    first_lock = next((row["seconds"] - start for row in rows if row["anchor_source"] == "visual_map"), None)
    map_summary = {
        "search": options.map_search, "fit": options.robust_fit, "reference_windows": len(field.windows),
        "map_setup_ms": field.setup_ms, "queries": sum(row["map_windows_checked"] is not None for row in rows),
        "windows_checked": sum(row["map_windows_checked"] or 0 for row in rows),
        "geometry_passes": sum(row["map_status"] == "geometry_passed" for row in rows),
        "retrieval_ms_p95": float(np.percentile(ranked, 95)) if ranked else None,
        "first_visual_lock_s": first_lock,
    } if field else None
    summary = {
        "session": str(Path(session).resolve()), "settings": asdict(options), "frames": len(rows),
        "frame_time_basis": dict(Counter(row["timestamp_basis"] for row in rows)),
        "replay_processing_ms_p95": float(np.percentile([row["processing_ms"] for row in rows], 95)),
        "map_processing_ms_p95": float(np.percentile([row["map_ms"] for row in rows if "map_ms" in row], 95))
        if any("map_ms" in row for row in rows) else None,
        "height_source": options.height_source,
        "camera_model": "calibration file" if calibration else "nominal FOV without distortion correction",
        "valid_agl_frames": sum(row["agl_m"] is not None and row["agl_m"] >= .25 for row in rows),
        "flow_status": dict(Counter(row["flow_status"] for row in rows)),
        "map_status": dict(Counter(row["map_status"] for row in rows)),
        "corrections": dict(decision_counts),
        "map_search": map_summary,
        "tracking": {method: {"frames": sum(row[method] is not None for row in rows),
                              "longest_gap_s": longest_gap(rows, method)} for method in enabled},
        "gps": {"raw_fixes_in_interval": len(gnss), "fix_types": dict(Counter(point[3] for point in gnss)),
                "reported_h_acc_samples": sum(point[2] is not None for point in gnss)},
        "input_quality": quality, "scores": {},
        "caveats": [
            "GPS positions are used only for scoring. Attitude is the recorded Pixhawk solution.",
            "Camera timestamps and Pixhawk receipt times are aligned approximately on the Pi clock.",
            "Optical flow assumes a rigid nadir mount and locally flat ground. Gaps make the relative origin uncertain.",
            "Absolute GPS comparison requires a surveyed map centre and north alignment. Here3 is a comparison source.",
            "The estimator reports camera position. Account for camera-to-reference offsets in a precision audit.",
            "Processing times are for this replay computer and include file decoding. Measure live capture-to-estimate latency on the Pi separately.",
        ],
    }
    timeseries = []
    for key, label, samples, relative, methods in references:
        scored, offsets, metrics = score_positions(rows, samples, relative, methods)
        summary["scores"][key] = {"label": label, "methods": metrics}
        write_csv(output / (key + "_errors.csv"), scored)
        timeseries.append(plot_series(key, label, rows, scored, offsets))
    if not timeseries:
        offsets = {method: np.zeros(2) for method in enabled}
        timeseries.append(plot_series("estimates", "Estimated paths without a position reference", rows, [], offsets))

    write_csv(output / "trajectory.csv", [
        {**{key: value for key, value in row.items() if key not in {*METHODS, "map"}},
         **{f"{method}_{axis}_m": float(row[method][i]) if row[method] is not None else None
            for method in (*METHODS, "map") for i, axis in enumerate(("north", "east"))}}
        for row in rows])
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report_path = output / "index.html"
    report_path.write_text(render_report(summary, timeseries), encoding="utf-8")
    return report_path, summary


def plot_series(key, label, rows, scores, offsets):
    tracks = {}
    for method, offset in offsets.items():
        values = []
        start = True
        previous_segment = None
        for row in rows:
            if row[method] is None:
                start = True
                continue
            segment = row["raw_segment" if method == "raw" else "flow_segment"]
            north, east = row[method] + offset
            values.append([round(float(east), 4), round(float(north), 4), start or segment != previous_segment])
            start, previous_segment = False, segment
        tracks[method] = values
    tracks["reference"] = [[round(entry["east_m"], 4), round(entry["north_m"], 4), index == 0]
                           for index, entry in enumerate(scores)]
    error_paths = {method: [[round(entry["seconds"], 4), entry.get(method + "_error_m")] for entry in scores]
                   for method in offsets}
    return dict(key=key, label=label, tracks=tracks, errors=error_paths)


def render_report(summary, plots):
    def number(value, pattern=".2f"):
        return format(value, pattern) if value is not None else "—"

    sections = []
    for plot in plots:
        key = plot["key"]
        methods = summary["scores"].get(key, {}).get("methods", {})
        rows = ""
        for method, result in methods.items():
            common = result["common_timestamps"]
            rows += (f"<tr><td>{METHODS[method]}</td><td>{result['samples']}/{result['reference_samples']}</td>"
                     f"<td>{number(result['median_m'])}</td><td>{number(result['p95_m'])}</td>"
                     f"<td>{number(result['max_m'])}</td><td>{number(result['fraction_under_5m'], '.0%')}</td>"
                     f"<td>{number(common['p95_m'])} ({common['samples']})</td></tr>")
        table = ("<table><thead><tr><th>Estimator</th><th>Reference samples scored</th><th>Median m</th><th>p95 m</th>"
                 "<th>Max m</th><th>Under 5 m</th><th>p95 m at shared timestamps (n)</th></tr></thead>"
                 f"<tbody>{rows}</tbody></table>") if rows else ""
        sections.append(f'<section><h2>{escape(plot["label"])}</h2>{table}<div class="plots">'
                        f'<canvas id="{key}-route" width="680" height="460" aria-label="Horizontal path"></canvas>'
                        + (f'<canvas id="{key}-errors" width="680" height="460" aria-label="Error over time"></canvas>' if rows else "")
                        + '</div></section>')
    data = json.dumps(plots, allow_nan=False)
    caveats = "".join(f"<li>{escape(note)}</li>" for note in summary["caveats"])
    health = " · ".join(f"{METHODS[key]} {value['frames']}/{summary['frames']} frames, "
                        f"longest missing span {value['longest_gap_s']:.1f} s"
                        for key, value in summary["tracking"].items())
    map_summary = summary["map_search"]
    search_info = ""
    if map_summary:
        label = {"whole": "Whole map", "tiles": "All map windows", "cnn": "CNN shortlist"}[map_summary["search"]]
        lock = map_summary["first_visual_lock_s"]
        lock_text = f"first confirmed visual lock {lock:.2f} s into replay" if lock is not None else "no confirmed visual lock"
        search_info = (f"<p>{label} · {map_summary['fit'].upper()} · "
                       f"{map_summary['windows_checked']} candidate checks across {map_summary['queries']} queries · "
                       f"{lock_text}</p>")
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>X500 field localization review</title>
<style>
body{{font:16px system-ui,sans-serif;color:#142a3a;background:#f1f5f8;margin:24px auto;max-width:1250px;padding:0 14px}}
section{{background:white;margin:18px 0;padding:18px;border-radius:8px}} h1,h2{{line-height:1.15}}
table{{width:100%;border-collapse:collapse}} td,th{{text-align:left;padding:8px;border-bottom:1px solid #cdd9e0}}
.plots{{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:14px;margin-top:14px}}
canvas{{width:100%;border:1px solid #d5e1e8;border-radius:5px}} li{{margin:4px 0}}
</style>
<h1>X500 field localization review</h1><p>{escape(summary['session'])}</p>
<p>{summary['frames']} frames · {summary['valid_agl_frames']} with usable height ·
{summary['gps']['raw_fixes_in_interval']} raw GPS fixes ·
{summary['corrections'].get('confirmed_correction', 0)} confirmed map corrections</p>
<p>Height source {escape(summary['height_source'])} · Camera {escape(summary['camera_model'])} ·
Replay p95 {number(summary['replay_processing_ms_p95'], '.1f')} ms/frame</p>
{search_info}
<p>{escape(health)}</p>
<p><a href="trajectory.csv">Trajectory CSV</a> · <a href="summary.json">Summary JSON</a></p>
{''.join(sections)}
<section><h2>Measurement notes</h2><ul>{caveats}</ul></section>
<script>
const plots={data};
const colors={{raw:"#a14617",flow:"#00728b",fused:"#7145a1",reference:"#293644"}};
const names={{raw:"Uncompensated",flow:"Attitude compensated",fused:"Map corrected",reference:"Reference"}};
function draw(id, series, route) {{
  const canvas=document.getElementById(id);
  if(!canvas) return;
  const ctx=canvas.getContext("2d"), points=Object.values(series).flat().filter(p=>p[1]!==null);
  ctx.font="16px system-ui";ctx.fillStyle="#142a3a";
  ctx.fillText(route?"Horizontal path (m)":"Horizontal disagreement over time (m)",54,26);
  if(!points.length){{ctx.fillText("No comparable positions",54,72);return;}}
  const left=65, top=50, width=580, height=323;
  const xs=points.map(p=>p[0]), ys=points.map(p=>p[1]);
  let xmin=Math.min(...xs), xmax=Math.max(...xs), ymin=route?Math.min(...ys):0;
  let ymax=route?Math.max(...ys):Math.max(5,...ys);
  if(xmax-xmin<.1){{xmin-=.05;xmax+=.05;}}
  if(ymax-ymin<.1){{ymin-=.05;ymax+=.05;}}
  if(route){{
    const scale=Math.min(width/(xmax-xmin),height/(ymax-ymin));
    const dx=(width/scale-xmax+xmin)/2, dy=(height/scale-ymax+ymin)/2;
    xmin-=dx;xmax+=dx;ymin-=dy;ymax+=dy;
  }}
  const x=v=>left+(v-xmin)/(xmax-xmin)*width, y=v=>top+(ymax-v)/(ymax-ymin)*height;
  ctx.font="12px system-ui";ctx.fillStyle="#3e5768";ctx.strokeStyle="#d6e1e8";
  for(let i=0;i<=4;i++){{
    const u=left+width*i/4,v=top+height*i/4;
    ctx.beginPath();ctx.moveTo(u,top);ctx.lineTo(u,top+height);
    ctx.moveTo(left,v);ctx.lineTo(left+width,v);ctx.stroke();
    ctx.fillText((xmin+(xmax-xmin)*i/4).toFixed(1),u-12,top+height+20);
    ctx.fillText((ymax-(ymax-ymin)*i/4).toFixed(1),12,v+4);
  }}
  ctx.fillText(route?"East (m)":"Recorder time (s)",left,top+height+41);
  if(route)ctx.fillText("North (m)",left+width-58,top+height+41);
  else{{
    ctx.strokeStyle="#798994";ctx.setLineDash([5,4]);ctx.beginPath();
    ctx.moveTo(left,y(5));ctx.lineTo(left+width,y(5));ctx.stroke();ctx.setLineDash([]);
  }}
  let legendX=57;
  for(const [method, values] of Object.entries(series)){{
    if(!values.some(p=>p[1]!==null))continue;
    ctx.strokeStyle=colors[method];ctx.fillStyle=colors[method];ctx.lineWidth=2;
    ctx.fillText(names[method],legendX,441);legendX+=ctx.measureText(names[method]).width+23;
    ctx.beginPath();let fresh=true;
    for(const [a,b,breakBefore] of values){{
      if(b===null){{fresh=true;continue;}}
      if(fresh||breakBefore)ctx.moveTo(x(a),y(b));else ctx.lineTo(x(a),y(b));
      fresh=false;
    }}
    ctx.stroke();
    if(route&&method==="reference")for(const [a,b] of values)ctx.fillRect(x(a)-2,y(b)-2,4,4);
  }}
}}
for(const plot of plots){{draw(plot.key+"-route",plot.tracks,true);draw(plot.key+"-errors",plot.errors,false);}}
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--map", dest="map_path", type=Path, help="Measured north-up map.json")
    parser.add_argument("--map-search", choices=("whole", "tiles", "cnn"), default="whole",
                        help="Search the full map, all overlapping windows, or a CNN shortlist")
    parser.add_argument("--tile-widths-m", type=float, nargs="+", default=(8., 16., 24.))
    parser.add_argument("--top-k", type=int, default=5, help="Number of retrieved windows to verify")
    parser.add_argument("--robust-fit", choices=("ransac", "magsac"), default="magsac")
    parser.add_argument("--fresh-match-indexes", action="store_false", dest="reuse_match_indexes",
                        help="Rebuild feature indexes for each pair for matching comparisons")
    parser.add_argument("--encoders", type=Path, help="Directory containing both ONNX encoders and export.json")
    parser.add_argument("--calibration", type=Path, help="Camera intrinsics from calibrate_camera.py")
    parser.add_argument("--truth", type=Path, help="Independent CSV with seconds,north_m,east_m")
    parser.add_argument("--start-s", type=float, default=0.)
    parser.add_argument("--end-s", type=float)
    parser.add_argument("--max-fps", type=float, default=15.)
    parser.add_argument("--include-disarmed", action="store_true")
    parser.add_argument("--height-source", choices=("range", "pressure", "constant"), default="range")
    parser.add_argument("--agl-m", type=float, help="Measured AGL for a constant-height pass")
    parser.add_argument("--ground-camera-height-m", type=float, default=.20)
    parser.add_argument("--range-id", type=int)
    parser.add_argument("--camera-yaw-deg", type=float, default=0.)
    parser.add_argument("--attitude-offset-ms", type=float, default=0.)
    parser.add_argument("--hfov-deg", type=float, default=66.)
    parser.add_argument("--start-ne-m", type=float, nargs=2, metavar=("NORTH", "EAST"),
                        help="Independently measured camera position at start")
    args = vars(parser.parse_args())
    session = args.pop("session")
    output = args.pop("output") or ROOT / "output/x500_field_replay" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    inputs = {key: args.pop(key) for key in ("map_path", "calibration", "truth", "encoders")}
    if args["map_search"] == "cnn" and inputs["encoders"] is None:
        inputs["encoders"] = ROOT / "weights/onnx"
    try:
        report, summary = review(session, output, options=ReplayOptions(**args), **inputs)
    except (OSError, KeyError, ValueError, cv2.error) as error:
        parser.exit(2, f"Field replay failed. {error}\n")
    print(f"{summary['frames']} frames, {summary['gps']['raw_fixes_in_interval']} raw GPS fixes, "
          f"{summary['corrections'].get('confirmed_correction', 0)} verified corrections")
    print(report)


if __name__ == "__main__":
    main()
