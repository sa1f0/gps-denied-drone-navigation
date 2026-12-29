"""Local, revision-checked persistence for the recorded-flight labeling tool."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import tempfile
import threading
from urllib.parse import quote


class LabelConflict(ValueError):
    pass


class LabelStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.project = self.root / "experiments/grid_20261105"
        self.template_path = self.project / "labels.template.json"
        self.saved_path = self.project / "labels.json"
        self.template = json.loads(self.template_path.read_text(encoding="utf-8-sig"))
        config = json.loads((self.project / "project.json").read_text(encoding="utf-8-sig"))
        self.work = (self.project / config["work_dir"]).resolve()
        self.frames = self.work / "frames"
        self.expected = {r["sample_id"]: r for r in self.template["rows"]}
        self.point_ids = {p["id"] for p in self.template["points"]}
        refs = json.loads((self.project / "references.json").read_text(encoding="utf-8-sig"))
        points = {p["id"]:p["xyz_m"] for p in self.template["points"]}
        self.references = []
        for ref in refs["images"]:
            cached = self.work / "gallery_sat/images" / (ref["id"] + ".png")
            original = (self.project / ref["image"]).resolve()
            selected = cached if cached.is_file() else original
            self.references.append(dict(id=ref["id"], xyz_m=points[ref.get("coarse_point_id",ref["id"])],
                url=self.url(selected), original_url=self.url(original), available=selected.is_file()))
        self.reference_ids = {r["id"] for r in self.references}
        self.lock = threading.Lock()

    def url(self, path):
        relative = Path(path).resolve().relative_to(self.root)
        return "/" + quote(relative.as_posix(), safe="/")

    def revision(self):
        if not self.saved_path.exists():
            return "new"
        return hashlib.sha256(self.saved_path.read_bytes()).hexdigest()

    def inventory(self):
        missing = [r["image"] for r in self.template["rows"] if not (self.frames/r["image"]).is_file()]
        missing_refs = [r["id"] for r in self.references if not r["available"]]
        return dict(service="grid-labeler", version=3, root=str(self.root),
            frame_count=len(self.template["rows"]), reference_count=len(self.references),
            missing_frames=missing, missing_references=missing_refs,
            ready=not missing and not missing_refs)

    def validate(self, data):
        if not isinstance(data, dict) or data.get("role") != "retrieval_labels":
            raise ValueError("Use a retrieval-label file exported by this tool.")
        if data.get("frames_manifest_sha256") != self.template["frames_manifest_sha256"]:
            raise ValueError("These labels belong to a different recording or frame extraction.")
        rows = data.get("rows")
        if not isinstance(rows, list) or len(rows) != len(self.expected):
            raise ValueError("The saved labels must preserve every extracted frame.")
        seen = set()
        for row in rows:
            sid = row.get("sample_id")
            if type(sid) is not int or sid not in self.expected or sid in seen:
                raise ValueError("Unknown or duplicate frame ID.")
            seen.add(sid)
            expected = self.expected[sid]
            if row.get("image") != expected["image"] or not math.isclose(float(row.get("timestamp_s",-1)), expected["timestamp_s"], abs_tol=1e-6):
                raise ValueError(f"Frame identity or time changed for sample {sid}.")
            if type(row.get("eligible",False)) is not bool or type(row.get("negative",False)) is not bool:
                raise ValueError("Review flags must be true or false.")
            ids = row.get("positive_reference_ids", [])
            if not isinstance(ids,list) or any(v not in self.reference_ids for v in ids) or len(set(ids))!=len(ids):
                raise ValueError(f"Unknown or duplicate reference label on sample {sid}.")
            if row.get("negative") and ids:
                raise ValueError("A frame cannot be both a reference match and no reference visible.")
            if row.get("eligible") and not row.get("negative") and not ids:
                raise ValueError(f"Sample {sid}: choose a reference, No reference, or Unsure.")
            for g in row.get("gcps",[]):
                if g.get("point_id") not in self.point_ids or g.get("role","fit") not in ("fit","check"):
                    raise ValueError("Unknown marker or control role.")
                if not all(isinstance(g.get(k),(int,float)) and math.isfinite(g[k]) and g[k]>=0 for k in ("u","v")):
                    raise ValueError("Marker clicks need finite, nonnegative image coordinates.")
            for g in row.get('ground_hints',[]):
                if not isinstance(g,dict) or g.get('source')!='manual_visual_estimate' or g.get('role')!='development_hint' or g.get('metric_truth_eligible') is not False:
                    raise ValueError('Approximate XY hints must remain development hints, not metric ground truth.')
                if not isinstance(g.get('landmark_id'),str) or not g['landmark_id']:
                    raise ValueError('Ground hints need a landmark ID.')
                if not all(type(g.get(k)) in (int,float) and math.isfinite(g[k]) for k in ('u','v','x_m','y_m','z_m','uncertainty_m')):
                    raise ValueError('Ground hints need finite pixel coordinates, XY and uncertainty.')
                if g['u']<0 or g['v']<0 or not 0<=g['x_m']<=8 or not 0<=g['y_m']<=8 or g['z_m']!=0 or g['uncertainty_m']<=0:
                    raise ValueError('Ground hints require XY within the 8 m grid, Z=0, nonnegative pixels and positive uncertainty.')
        segments=data.get('mission_passes',[])
        if not isinstance(segments,list):raise ValueError('Pass boundaries must be a list.')
        ordered=sorted(segments,key=lambda p:p.get('start_index',-1));pass_ids=set();last=-1
        for p in ordered:
            start,end=p.get('start_index'),p.get('end_index');id=p.get('id')
            if not isinstance(id,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',id) or id in pass_ids:
                raise ValueError('Pass names must be unique letters, digits, underscores or hyphens.')
            if type(start) is not int or type(end) is not int or not 0<=start<=end<len(rows) or start<=last:
                raise ValueError('Pass boundaries must be ordered, within the recording and non-overlapping.')
            if p.get('purpose') not in ('development','orientation_check') or p.get('independent_session') is not False:
                raise ValueError('Video passes are same-session development or orientation checks.')
            if p.get('start_sample_id')!=rows[start]['sample_id'] or p.get('end_sample_id')!=rows[end]['sample_id']:
                raise ValueError('Pass sample IDs disagree with their frame indices.')
            if any(type(p.get(key)) not in (int,float) or not math.isclose(p[key],rows[index]['timestamp_s'],abs_tol=1e-6) for key,index in [('start_time_s',start),('end_time_s',end)]):
                raise ValueError('Pass timestamps disagree with their endpoint frames.')
            pass_ids.add(id);last=end
        json.dumps(data, allow_nan=False)
        return data

    def load(self):
        with self.lock:
            saved = self.saved_path.is_file()
            data = json.loads(self.saved_path.read_text(encoding="utf-8-sig")) if saved else deepcopy(self.template)
            self.validate(data)
            if "_ui" not in data:
                index = min(range(len(data["rows"])),key=lambda i:abs(data["rows"][i]["timestamp_s"]-95.))
                data["_ui"] = dict(cursor_index=index)
            return dict(data=data, revision=self.revision(), resumed=saved,
                frame_base_url=self.url(self.frames)+"/", references=self.references,
                saved_path=str(self.saved_path), inventory=self.inventory())

    def save(self, data, revision):
        self.validate(data)
        with self.lock:
            if revision != self.revision():
                raise LabelConflict("Another tab saved newer labels. Reload saved work before continuing; this tab's draft is retained.")
            value = deepcopy(data)
            value["saved_utc"] = datetime.now(timezone.utc).isoformat()
            content = json.dumps(value, indent=2, allow_nan=False).encode("utf-8")
            if self.saved_path.exists():
                history = self.project / "labels_history"
                history.mkdir(exist_ok=True)
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
                shutil.copy2(self.saved_path, history / f"labels_{stamp}.json")
            with tempfile.NamedTemporaryFile(dir=self.project,prefix=".labels_",suffix=".tmp",delete=False) as f:
                temp = Path(f.name)
                f.write(content)
                f.flush()
                os.fsync(f.fileno())
            try:
                os.replace(temp,self.saved_path)
            finally:
                if temp.exists():temp.unlink()
            return dict(ok=True,revision=self.revision(),saved_utc=value["saved_utc"],
                reviewed=sum(bool(r.get("eligible")) for r in value["rows"]),saved_path=str(self.saved_path))
