"""Write a local comparison report from completed simulator cases."""

import csv
from html import escape
import json


LABELS = {
    "auto_loiter": "AUTO takeoff → LOITER",
    "guided_takeoff": "GUIDED takeoff → LAND",
    "guided_square": "GUIDED square",
    "guided_loiter": "GUIDED crosshair waypoint → LOITER",
    "camera_hold": "Camera-only crosshair hold",
    "campus_takeoff": "Campus GUIDED takeoff and land",
    "campus_square": "Campus GUIDED square",
    "campus_line": "Campus GUIDED out and back",
    "guided_bench": "GUIDED props-off motor check",
}
CONDITIONS = {
    "clear": "Clear marker",
    "marker_hidden": "Marker hidden, texture visible",
    "low_texture": "Marker hidden, flat image",
    "camera_blackout": "Camera blackout",
}


def measure(value, digits=2):
    return f"{value:.{digits}f}" if value is not None else "—"


def table(headers, rows):
    head = "".join(f"<th scope='col'>{escape(value)}</th>" for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
                   for row in rows)
    return f"<div class='table'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def traces(folder, cases):
    series = {"altitude": [], "camera": []}
    colors = ("#056b88", "#7b4a11", "#8c3f72", "#515f24")
    for index, case in enumerate(cases):
        name = case["case"]
        path = folder / name / "trajectory.csv"
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if name == "camera_hold" and case.get("trials"):
            for color, (condition, label) in zip(colors, CONDITIONS.items()):
                worst = max((trial for trial in case["trials"] if trial["condition"] == condition),
                            key=lambda trial: trial["max_error_m"])
                points = [[float(row["elapsed_s"]), float(row["true_error_m"])] for row in rows
                          if row["condition"] == condition and int(row["seed"]) == worst["seed"]]
                series["camera"].append({"label": label, "color": color, "points": points})
        elif case.get("takeoff_command_elapsed_s") is not None:
            start = case["takeoff_command_elapsed_s"]
            points = [[round(float(row["elapsed_s"]) - start, 3), round(float(row["height_m"]), 3)]
                      for row in rows if row["height_m"] and float(row["elapsed_s"]) >= start]
            series["altitude"].append({"label": LABELS[name], "color": colors[index % len(colors)], "points": points})
    return series


def write_report(folder, report):
    cases = report["cases"]
    flight_rows, camera_rows, evidence = [], [], []
    for case in cases:
        name = case["case"]
        if name == "camera_hold":
            for condition, label in CONDITIONS.items():
                trials = [trial for trial in case.get("trials", []) if trial["condition"] == condition]
                if not trials:
                    continue
                recoveries = [trial["recovery_s"] for trial in trials]
                camera_rows.append((label, len(trials), measure(max(row["max_error_m"] for row in trials)),
                                    measure(max(row["p95_error_m"] for row in trials)),
                                    measure(max(row["tracking_unavailable_s"] for row in trials), 1),
                                    measure(max(row["flow_only_s"] for row in trials), 1),
                                    measure(max(recoveries) if None not in recoveries else None, 1),
                                    "Pass" if all(row["passed"] for row in trials) else "Review"))
        else:
            takeoff = case.get("takeoff_metrics") or {}
            hold = case.get("loiter", {})
            waypoints = [row["horizontal_error_m"] for row in case["waypoints"]]
            flight_rows.append((LABELS[name], "Pass" if case["passed"] else "Review",
                                measure(takeoff.get("liftoff_delay_s")), measure(takeoff.get("settled_delay_s")),
                                measure(takeoff.get("max_hud_throttle_pct"), 0),
                                measure(takeoff.get("max_estimate_disagreement_m")),
                                measure(max(waypoints, default=None)), measure(hold.get("max_drift_m")),
                                measure(hold.get("max_target_error_m")), measure(hold.get("max_altitude_error_m")),
                                "Yes" if case.get("landed_disarmed") else "Review"))
        links = [f"<a href='{name}/result.json'>Result JSON</a>"]
        if (folder / name / "trajectory.csv").is_file():
            links.append(f"<a href='{name}/trajectory.csv'>Trace CSV</a>")
        if case.get("camera_observation"):
            links.append(f"<a href='{name}/loiter_camera.png'>Saved Gazebo frame</a>")
        if case.get("preview"):
            links.append(f"<a href='{name}/preview.png'>Camera sequence</a>")
        if case.get("gazebo_views"):
            links.append(f"<a href='{name}/replay.html'>Gazebo camera replay</a>")
        issue = " · ".join(case[key] for key in ("error", "landing_error") if case.get(key))
        evidence.append(f"<li>{LABELS[name]} · {' · '.join(links)}" +
                        (f" <strong>{escape(issue)}</strong>" if issue else "") + "</li>")

    sections = []
    if flight_rows:
        sections.append("<section><h2>ArduCopter SITL</h2>" + table(
            ("Mode", "Result", "Liftoff s", "Settled s", "Peak HUD throttle %", "Height estimate error m",
             "Waypoint error m", "Hold drift m", "Hold target error m", "Hold height error m", "Landed + disarmed"),
            flight_rows) + """
<p>Liftoff is the first simulator-truth sample at or above 0.20 m. Settled includes the 1.5-second confirmation around the requested height. Height estimate error compares the flight controller’s relative altitude with simulator truth during takeoff. HUD throttle is the flight controller’s reported percentage.</p>
<p>Waypoint error is the largest arrival error. Hold drift is the largest distance from Loiter entry during six seconds. Hold target error is the distance from the requested crosshair waypoint over the same window.</p>
<canvas id="altitude" width="900" height="240" aria-label="Simulator truth height after takeoff command"></canvas><div id="altitude-legend" class="legend"></div></section>""")
    if camera_rows:
        sections.append("<section><h2>Camera-only hold · GPS off</h2>" + table(
            ("View", "Trials", "Worst error m", "Worst p95 m", "No estimate s", "Flow only s", "Recovery s", "Result"),
            camera_rows) + """
<p>The virtual camera moves over a flat, fixed-height scene. Frame-to-frame optical flow carries the marker estimate when the marker is hidden. The virtual correction stops when tracking is unavailable. The trial checks the expected response to each visibility condition.</p>
<p>Errors are measured from 3 s through the end. The marked window from 4–6 s applies the same disturbance in every trial and hides the marker or image in the challenged runs. Recovery is the time after 6 s to return within 0.15 m with the marker visible. Each graph line shows the worst run of its condition.</p>
<canvas id="camera" width="900" height="240" aria-label="True camera offset from marker by visibility condition"></canvas><div id="camera-legend" class="legend"></div>
<a href="camera_hold/preview.png"><img src="camera_hold/preview.png" alt="Camera frames before, during, and after visibility loss"></a></section>""")

    data = json.dumps(traces(folder, cases), allow_nan=False).replace("<", "\\u003c")
    heading = "Passed" if report["passed"] else "Needs review"
    height = measure(cases[0]["target_altitude_m"])
    document = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>X500 simulation results</title>
<style>
body{{margin:0;background:#edf3f7;color:#203345;font:16px/1.5 system-ui,sans-serif}}
main{{max-width:1120px;margin:auto;padding:28px 16px}} h1,h2{{color:#15394c;line-height:1.2}} h1{{margin:0 0 8px}} h2{{font-size:1.25rem;margin:0 0 12px}}
section{{margin:16px 0;padding:16px;background:white;border:1px solid #d5e2ea;border-radius:8px}}
.table{{overflow:auto}} table{{border-collapse:collapse;width:100%;font-size:.91rem}} td,th{{border-bottom:1px solid #d5e2ea;padding:8px;text-align:left}} th{{background:#eff5f8}}
canvas,img{{display:block;width:100%;max-width:900px;height:auto}} img{{margin-top:14px;border-radius:4px}} a{{color:#075c85}}
.legend{{display:flex;flex-wrap:wrap;gap:12px;font-size:.88rem}} .legend span{{border-left:4px solid;padding-left:6px}} p{{max-width:900px}}
</style></head><body><main><h1>X500 simulation results</h1>
<p><strong>{heading}</strong> · {escape(report['engine'])} · {height} m target height</p>
{''.join(sections)}
<section><h2>Run evidence</h2><ul>{''.join(evidence)}</ul><a href="summary.json">Run summary JSON</a></section>
</main><script id="data" type="application/json">{data}</script><script>
const data=JSON.parse(document.getElementById('data').textContent);
for(const [name,series] of Object.entries(data)) {{
  const canvas=document.getElementById(name);
  if(!canvas || !series.length) continue;
  const ctx=canvas.getContext('2d');
  const xs=series.flatMap(s=>s.points.map(p=>p[0]));
  const ys=series.flatMap(s=>s.points.map(p=>p[1]));
  const xmax=Math.max(1,...xs), ymax=Math.max(0.25,...ys)*1.15;
  const x=t=>58+805*t/xmax, y=v=>198-155*v/ymax;
  ctx.font='13px system-ui'; ctx.fillStyle='#263b4e';
  ctx.fillText(name==='altitude'?'Truth height (m)':'True marker error (m)',14,24);
  if(name==='camera') {{ctx.fillStyle='#eef2f6';ctx.fillRect(x(4),y(ymax),x(6)-x(4),155);}}
  for(let i=0;i<=4;i++) {{
    const v=ymax*i/4, t=xmax*i/4;
    ctx.strokeStyle='#dce6ec';ctx.beginPath();ctx.moveTo(x(0),y(v));ctx.lineTo(x(xmax),y(v));ctx.stroke();
    ctx.fillStyle='#425b70';ctx.fillText(v.toFixed(2),17,y(v)+4);ctx.fillText(t.toFixed(1),x(t)-10,218);
  }}
  ctx.fillText('Time (s)',425,237);
  const legend=document.getElementById(name+'-legend');
  for(const s of series) {{
    ctx.beginPath();ctx.strokeStyle=s.color;ctx.lineWidth=2;
    s.points.forEach(([t,v],i)=>i ? ctx.lineTo(x(t),y(v)) : ctx.moveTo(x(t),y(v)));ctx.stroke();
    const item=document.createElement('span');item.textContent=s.label;item.style.borderColor=s.color;legend.append(item);
  }}
}}
</script></body></html>"""
    (folder / "performance.html").write_text(document, encoding="utf-8")
