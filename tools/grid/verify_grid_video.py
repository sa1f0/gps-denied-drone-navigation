"""Offline video verification: inspect -> extract -> index -> predict -> render -> score.

No MAVLink, flight-controller connection, arm command, or flight guidance is used.
Run from any directory with: python tools/grid/verify_grid_video.py --help
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
if (ROOT / "output/offline_dependencies").is_dir():
    sys.path.insert(0, str(ROOT / "output/offline_dependencies"))

import cv2
import numpy as np
from localnav.grid_validation import (read_json, write_json, sha256, mp4_atoms,
    load_camera, read_image, annotation_points, fit_ground_map, register_ground,
    solve_camera_pose, longest_gap, match_reference_image, transform)
from localnav.grid_reachability import GridMotionPrior

DEFAULT_PROJECT = ROOT / "experiments/grid_20261105/project.json"


def project(path):
    path = Path(path).resolve()
    data = read_json(path)
    base = path.parent
    def resolve(value):
        p = Path(value)
        return p.resolve() if p.is_absolute() else (base / p).resolve()
    data["base"] = base
    data["resolve"] = resolve
    data["work"] = resolve(data["work_dir"])
    data["grid"] = {p["id"]: p["xyz_m"] for p in data["points"]}
    return data


def av_module():
    try:
        import av
        return av
    except ImportError as e:
        raise RuntimeError("Install video tools: python -m pip install '.[video-verification]'") from e


def camera_for(p, key="query_camera"):
    return load_camera(p["resolve"](p[key])) if p.get(key) else None


def fresh(path):
    path = Path(path)
    if path.exists():
        raise ValueError(f"Output already exists: {path}. Choose a new --name; prior runs are preserved.")
    path.mkdir(parents=True)
    return path


def inspect_video(args, p):
    video = p["resolve"](args.video or p["video"])
    if not video.is_file():
        raise FileNotFoundError(video)
    result = dict(video=str(video), inspected_utc=datetime.now(timezone.utc).isoformat(),
                  sha256=sha256(video), **mp4_atoms(video))
    av = av_module()
    try:
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            first = next(container.decode(stream))
            result.update(decodable=True, codec=stream.codec_context.name,
                width=first.width, height=first.height,
                average_fps=float(stream.average_rate) if stream.average_rate else None,
                duration_s=float(container.duration / av.time_base) if container.duration else None,
                first_pts=first.pts, time_base=str(stream.time_base))
    except Exception as e:
        result.update(decodable=False, decode_error=str(e))
        try:
            import imageio_ffmpeg
            r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-v", "error",
                "-i", str(video), "-frames:v", "1", "-f", "null", "-"],
                capture_output=True, text=True, timeout=40)
            result["second_decoder_returncode"] = r.returncode
            result["second_decoder_log"] = r.stderr[-4000:]
        except Exception as second:
            result["second_decoder_log"] = str(second)
        result["next_action"] = ("Re-copy an intact original or export a playable H.264 MP4 from the laptop. "
            "A missing moov index is a container problem; no positions or frames were fabricated.")
    output = p["work"] / "media_audit.json"
    write_json(output, result)
    print(json.dumps(result, indent=2))
    print(f"Audit: {output}")
    return 0 if result["decodable"] else 2


def extract(args, p):
    if args.fps <= 0 or args.max_edge < 256 or args.start < 0 or args.max_frames < 1:
        raise ValueError("Positive fps/frame limit and max edge >=256 required")
    if args.end is not None and args.end <= args.start:
        raise ValueError("--end must follow --start")
    video = p["resolve"](args.video or p["video"])
    av = av_module()
    # Open and decode BEFORE creating a frames folder, so a broken file cannot
    # leave behind a plausible-looking extraction result.
    try:
        container = av.open(str(video))
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        decoder = iter(container.decode(stream))
        first = next(decoder)
    except Exception as e:
        raise ValueError(f"Cannot decode video. Run inspect first. Details: {e}") from e
    if first.pts is None:
        container.close()
        raise ValueError("Video has no presentation timestamps; do not invent timing from frame numbers")
    directory = fresh(p["work"] / args.name)
    offset = float(first.pts * first.time_base)
    next_time, records, reason = args.start, [], "end_of_file"
    previous = -math.inf
    processed_frames, last_pts = 0, None
    import itertools
    try:
        for index, frame in enumerate(itertools.chain([first], decoder)):
            processed_frames += 1
            if frame.pts is None:
                raise ValueError(f"Missing PTS at source frame {index}")
            ts = float(frame.pts * frame.time_base) - offset
            if ts < previous - 1e-6:
                raise ValueError("Nonmonotonic decoded video timestamps")
            previous, last_pts = ts, ts
            if args.end is not None and ts >= args.end:
                reason = "requested_end"
                break
            if ts + 1e-7 < next_time:
                continue
            image = frame.to_ndarray(format="bgr24")
            h, w = image.shape[:2]
            scale = min(1., args.max_edge / max(w, h))
            if scale < 1:
                image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            name = f"frame_{index:08d}.jpg"
            if not cv2.imwrite(str(directory / name), image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
                raise IOError("Could not save a frame")
            records.append(dict(sample_id=len(records), source_frame=index, image=name,
                timestamp_s=ts, pts=int(frame.pts), time_base=str(frame.time_base),
                raw_size=[w, h], saved_size=[image.shape[1], image.shape[0]],
                sharpness=float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()),
                sha256=sha256(directory / name)))
            next_time = args.start + (math.floor((ts - args.start) * args.fps + 1e-6) + 1) / args.fps
            if len(records) % 50 == 0:
                print(f"Extracted {len(records)} frames at video time {ts:.1f}s", flush=True)
            if len(records) >= args.max_frames:
                reason = "frame_limit_not_full_video"
                break
            if shutil.disk_usage(directory).free < 1024 ** 3:
                reason = "disk_reserve_not_full_video"
                break
    except Exception as e:
        reason = f"decode_error_not_full_video: {e}"
    finally:
        container.close()
    result = dict(video=str(video), video_sha256=sha256(video), query_session=p["query_session"],
        time_basis="decoded presentation timestamp relative to first video PTS",
        first_video_pts_s=offset, requested_fps=args.fps, requested_start_s=args.start,
        requested_end_s=args.end, processed_source_frames=processed_frames,
        last_decoded_time_s=last_pts, stop_reason=reason, frames=records,
        blur_policy="All sampled frames retained, including blurry and unusable frames")
    write_json(directory / "manifest.json", result)
    print(f"Saved {len(records)} frames: {directory}\nStop reason: {reason}")
    return 0 if records and not ("error" in reason or "limit" in reason or "reserve" in reason) else 2


def index_gallery(args, p):
    from localnav.retrieval import Encoder
    import faiss
    refs_path = p["resolve"](args.references or p["references"])
    references = read_json(refs_path)
    refs = references["images"]
    if not refs:
        raise ValueError("No reference photos yet. Add labeled independent photos to references.json; the old SITL map is never used here.")
    if references.get("role") != "reference":
        raise ValueError("This file is not a reference-gallery annotation file")
    if any(r.get("session_id", references.get("session_id")) == p["query_session"] for r in refs):
        raise ValueError("Gallery and query session must be separate captures")
    if len({r["id"] for r in refs}) != len(refs):
        raise ValueError("Duplicate reference IDs")
    encoder_path = p["resolve"](p["encoders"][args.branch])
    query_path = p["resolve"](p["encoders"]["drone"])
    encoder = Encoder(encoder_path)
    camera = load_camera(p["resolve"](references["camera"])) if references.get("camera") else None
    processed, embeddings = [], []
    seen = set()
    for r in refs:
        original = p["resolve"](r["image"])
        checksum = sha256(original)
        if checksum in seen:
            raise ValueError("Duplicate reference image bytes would inflate gallery evidence")
        seen.add(checksum)
        image, A, K = read_image(original, args.max_edge, camera)
        row = dict(r, original_image=str(original), sha256=checksum,
            image=f"images/{r['id']}.png", geometry_qualified=False)
        if not r["id"].replace("_", "").replace("-", "").isalnum():
            raise ValueError("Reference IDs must contain letters, numbers, underscores or hyphens")
        if r.get("coarse_point_id"):
            row["coarse_xy_m"] = p["grid"][r["coarse_point_id"]][:2]
        if r.get("anchor_uv"):
            anchor = np.asarray([r["anchor_uv"]],float)
            if camera is not None:
                raw = cv2.imread(str(original))
                from localnav.grid_validation import camera_at_size
                K0,D = camera_at_size(camera,(raw.shape[1],raw.shape[0]))
                anchor = cv2.undistortPoints(anchor.reshape(-1,1,2),K0,D,P=K0).reshape(-1,2)
            row["anchor_processed_uv"] = transform(anchor,A)[0].tolist()
        if len(r.get("gcps", [])) >= 4:
            raw = cv2.imread(str(original))
            uv, xyz, fit = annotation_points(r["gcps"], p["grid"], A, camera,
                                             (raw.shape[1], raw.shape[0]), K)
            H, hull, quality = fit_ground_map(uv, xyz, fit, image.shape)
            row.update(pixel_to_grid=H.tolist(), ground_hull=hull.tolist(), control_fit=quality,
                geometry_qualified=bool(camera is not None or r.get("already_orthorectified", False)))
        else:
            row["geometry_note"] = "Coarse place label only; no continuous metric position mapping"
        processed.append((row, image))
        embeddings.append(encoder(image)[0])
    directory = fresh(p["work"] / f"gallery_{args.branch}")
    (directory / "images").mkdir()
    for r, image in processed:
        cv2.imwrite(str(directory / r["image"]), image)
    fidx = faiss.IndexFlatIP(512)
    fidx.add(np.ascontiguousarray(embeddings, dtype=np.float32))
    faiss.write_index(fidx, str(directory / "gallery.faiss"))
    result = dict(branch=args.branch, gallery_encoder_sha256=sha256(encoder_path),
        query_encoder_sha256=sha256(query_path), references_sha256=sha256(refs_path),
        preprocess="Existing RGB PIL bilinear 256x256 ImageNet normalization",
        gallery_semantics="Independent local photos, not a satellite generalization benchmark",
        references=[r for r, _ in processed])
    write_json(directory / "metadata.json", result)
    print(f"Indexed {len(refs)} independent reference images in {directory}")
    return 0


def predict(args, p):
    from localnav.retrieval import Encoder
    import faiss
    cv2.setNumThreads(2)
    frames_dir = p["work"] / args.frames
    manifest = read_json(frames_dir / "manifest.json")
    gallery_dir = p["work"] / f"gallery_{args.branch}"
    meta = read_json(gallery_dir / "metadata.json")
    model = p["resolve"](p["encoders"]["drone"])
    if sha256(model) != meta["query_encoder_sha256"]:
        raise ValueError("The gallery was generated for a different model")
    index = faiss.read_index(str(gallery_dir / "gallery.faiss"))
    if index.d != 512 or index.ntotal != len(meta["references"]):
        raise ValueError("Inconsistent index metadata")
    camera = camera_for(p)
    encoder = Encoder(model)
    sift = cv2.SIFT_create(nfeatures=2500)
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=48))
    refs = []
    for r in meta["references"]:
        row = dict(r)
        image = cv2.imread(str(gallery_dir / r["image"]))
        row["features"] = sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
        if "pixel_to_grid" in r:
            row["pixel_to_grid"] = np.asarray(r["pixel_to_grid"])
            row["ground_hull"] = np.asarray(r["ground_hull"], np.float32)
        refs.append(row)
    if not manifest["frames"]:
        raise ValueError("Empty frame manifest")
    ref_hashes = {r["sha256"] for r in refs}
    if any(f["sha256"] in ref_hashes for f in manifest["frames"]):
        raise ValueError("A query duplicates a reference image; remove leakage before running the test")
    prior = None
    ref_cells = {r['id']: r.get('coarse_point_id') for r in refs}
    if args.grid_max_speed_mps is not None:
        prior = GridMotionPrior(p['grid'], max_speed_mps=args.grid_max_speed_mps,
                                max_anchor_age_s=args.grid_anchor_age_s, margin_m=args.grid_margin_m)
        start = args.grid_start_cell
        if args.grid_start_xy_m is not None:
            start = start or prior.nearest_cell(args.grid_start_xy_m)
            if start is None:
                raise ValueError('The measured start XY lies outside the grid')
        if start:
            prior.start_at(start, manifest['frames'][0]['timestamp_s'], args.grid_start_xy_m)
    directory = fresh(p["work"] / "runs" / args.name)
    output, accepted = [], []
    cv2.setRNGSeed(7)
    for sample in manifest["frames"]:
        start = time.perf_counter()
        row = {k: sample[k] for k in ("sample_id", "source_frame", "image", "timestamp_s", "sharpness")}
        row.update(status="REJECTED", metric_qualified=False)
        scope = prior.scope(row['timestamp_s']) if prior else None
        observed_cell, observed_xy = None, None
        if scope:
            row['grid_search'] = dict(reason=scope.reason, anchor=scope.anchor, age_s=scope.age_s,
                                      travel_budget_m=scope.travel_budget_m, allowed_cells=sorted(scope.allowed),
                                      anchor_xy_m=scope.anchor_xy_m)
        try:
            image, _, K = read_image(frames_dir / sample["image"], args.max_edge, camera)
            t0 = time.perf_counter()
            embedding = encoder(image)
            size = index.ntotal if scope and scope.reason == 'motion_bounded' else min(args.top_k, index.ntotal)
            scores, ids = index.search(embedding, size)
            row["encoder_ms"] = (time.perf_counter() - t0) * 1000
            shortlist = list(zip(ids[0], scores[0]))
            if scope and scope.reason == 'motion_bounded':
                shortlist = [(i, score) for i, score in shortlist if ref_cells[refs[i]['id']] is None
                             or ref_cells[refs[i]['id']] in scope.allowed]
            shortlist = shortlist[:args.top_k]
            row["candidates"] = [dict(id=refs[i]["id"], cosine=float(s)) for i, s in shortlist]
            if not shortlist:
                raise ValueError('No reference images inside the reachable cells')
            row["coarse_reference_xy_m"] = refs[shortlist[0][0]].get("coarse_xy_m")
            fixes, reasons, place_matches = [], [], []
            features = sift.detectAndCompute(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),None)
            for i, _ in shortlist:
                r = refs[i]
                if "pixel_to_grid" not in r:
                    match = match_reference_image(image,r,sift,matcher,features=features)
                    if match:
                        place_matches.append(match)
                    reasons.append(r["id"] + (":reference_image_match_only" if match else ":no_verified_reference_match"))
                    continue
                fix, reason = register_ground(image, r, sift, matcher, K,features=features)
                reasons.append(r["id"] + ":" + reason)
                if fix:
                    fix["metric_qualified"] = bool(K is not None and r["geometry_qualified"])
                    fixes.append(fix)
            row["candidate_decisions"] = reasons
            if fixes:
                fixes.sort(key=lambda f: f["inliers"] * f["coverage"], reverse=True)
                chosen = fixes[0]
                ambiguous = any(np.linalg.norm(np.asarray(f["ground_xy_m"]) - chosen["ground_xy_m"]) >
                    p["acceptance"]["candidate_disagreement_m"] and f["inliers"] > .7 * chosen["inliers"] for f in fixes[1:])
                if ambiguous:
                    row["reason"] = "Competing geometric locations disagree"
                else:
                    row.update(chosen)
                    if "camera_xyz_m" in chosen:
                        z = chosen["camera_xyz_m"][2]
                        lo, hi = p["acceptance"]["plausible_camera_height_m"]
                        if lo <= z <= hi:
                            row["status"] = "CAMERA_POSE" if chosen["metric_qualified"] else "EXPLORATORY_POSE"
                        else:
                            row["status"], row["reason"] = "REJECTED", "Pose height outside declared physical bounds"
                    else:
                        row["status"] = "GROUND_POINT"
                    if row["status"] == "CAMERA_POSE":
                        observed_cell = prior.nearest_cell(chosen['camera_xyz_m'][:2]) if prior else None
                        if scope and observed_cell not in scope.allowed:
                            row.update(status='REJECTED', reason='Camera pose outside the reachable grid cells')
                            observed_cell = None
                        else:
                            observed_xy = chosen['camera_xyz_m'][:2] if prior else None
                            accepted.append(row["timestamp_s"])
            else:
                row["status"] = "COARSE_ONLY"
                row["reason"] = "Retrieval gives a reference label; continuous camera position was not established"
                if place_matches:
                    place_matches.sort(key=lambda f:f["inliers"]*f["coverage"],reverse=True)
                    row["verified_reference_match"] = place_matches[0]
                    row["status"] = "REFERENCE_MATCH"
                    if prior and args.grid_use_marker_anchor:
                        cells = {ref_cells[match['reference_id']] for match in place_matches}
                        if len(cells) == 1:
                            observed_cell = next(iter(cells))
        except (ValueError, cv2.error) as e:
            row["reason"] = str(e)
        if prior:
            prior.observe(observed_cell, row['timestamp_s'], observed_xy)
            row['grid_search']['verified_cell_observation'] = observed_cell
        row["processing_ms"] = (time.perf_counter() - start) * 1000
        output.append(row)
        if len(output) % 25 == 0:
            print(f"Predicted {len(output)}/{len(manifest['frames'])}, camera fixes {len(accepted)}", flush=True)
    with (directory / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in output:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    duration = max(0., output[-1]["timestamp_s"] - output[0]["timestamp_s"])
    latencies = [r["processing_ms"] for r in output]
    summary = dict(run_name=args.name, query_session=manifest["query_session"], branch=args.branch,
        frames_dir=str(frames_dir), frames_manifest_sha256=sha256(frames_dir / "manifest.json"),
        gallery_dir=str(gallery_dir), gallery_metadata_sha256=sha256(gallery_dir / "metadata.json"),
        model_sha256=sha256(model), platform=platform.platform(), query_camera=p.get("query_camera"),
        opencv_threads=cv2.getNumThreads(),
        query_camera_sha256=sha256(p["resolve"](p["query_camera"])) if p.get("query_camera") else None,
        thresholds=p["acceptance"], samples=len(output), metric_camera_fixes=len(accepted),
        camera_fix_coverage=len(accepted) / len(output), scored_video_span_s=duration,
        camera_fix_rate_hz=len(accepted) / duration if duration > 0 else None,
        longest_camera_gap_s=longest_gap(accepted, output[0]["timestamp_s"], output[-1]["timestamp_s"]),
        processing_ms_p50=float(np.median(latencies)), processing_ms_p95=float(np.percentile(latencies, 95)),
        timing_scope="Offline host CPU including image load and geometry; no Pi or exposure-to-autopilot latency claim",
        position_scope="Camera optical center in grid XY Z-up; no vehicle lever-arm transform",
        accuracy_status="UNSCORED until separate reference labels are supplied to score",
        truth_used_by_estimator=False, temporal_smoothing=False, extraction_stop_reason=manifest["stop_reason"])
    if prior:
        summary['grid_motion_prior'] = dict(max_speed_mps=prior.max_speed_mps, anchor_age_s=prior.max_anchor_age_s,
            margin_m=prior.margin_m, declared_start=args.grid_start_cell, measured_start_xy_m=args.grid_start_xy_m,
            marker_anchor_proxy=args.grid_use_marker_anchor,
            bounded_queries=sum(row['grid_search']['reason']=='motion_bounded' for row in output))
    write_json(directory / "run.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


def predictions(directory):
    return [json.loads(line) for line in (directory / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]


def truth_from_markers(args, p):
    annotations = read_json(p["resolve"](args.annotations))
    if annotations.get("role") != "query_truth":
        raise ValueError("Use a query_truth annotation file, separate from gallery references")
    camera = camera_for(p)
    if camera is None:
        raise ValueError("Camera calibration is required for camera-position reference labels; approximate altitude is insufficient")
    frames_dir = p["work"] / args.frames
    manifest = read_json(frames_dir / "manifest.json")
    by_name = {f["image"]: f for f in manifest["frames"]}
    rows, failures = [], []
    for a in annotations["images"]:
        name = Path(a["image"]).name
        if name not in by_name:
            raise ValueError(f"Annotated frame is absent from this manifest: {name}")
        s = by_name[name]
        if a.get("negative", False):
            rows.append(dict(sample_id=s["sample_id"], timestamp_s=s["timestamp_s"], eligible=True,
                negative=True, reference_source="human_labeled_wrong_map_or_unusable", uncertainty_m=None))
            continue
        image, A, K = read_image(frames_dir / name, 1280, camera)
        raw = cv2.imread(str(frames_dir / name))
        uv, xyz, fit = annotation_points(a.get("gcps", []), p["grid"], A, camera,
                                        (raw.shape[1], raw.shape[0]), K)
        pose = solve_camera_pose(uv[fit], xyz[fit], K, min_inliers=4)
        if pose is None:
            failures.append(dict(image=name, reason="Need four or more spread, noncollinear visible controls and a valid calibrated pose"))
            continue
        rows.append(dict(sample_id=s["sample_id"], timestamp_s=s["timestamp_s"], eligible=True,
            negative=False, camera_xyz_m=pose["camera_xyz_m"],
            reference_source="surveyed_markers_manual_PnP_same_camera",
            uncertainty_m=a.get("uncertainty_m"), pnp_reprojection_p95_px=pose["pnp_reprojection_p95_px"],
            caveat="Shares camera and calibration with estimator; not an independent RTK/mocap trajectory"))
    result = dict(role="evaluation_truth", frames_manifest_sha256=sha256(frames_dir / "manifest.json"),
        annotations_sha256=sha256(p["resolve"](args.annotations)),
        calibration_sha256=sha256(p["resolve"](p["query_camera"])), rows=rows, failures=failures)
    path = p["resolve"](args.output)
    if path.exists():
        raise ValueError("Truth output exists; choose a new output file to preserve labels")
    write_json(path, result)
    print(f"Saved {len(rows)} reference labels and {len(failures)} unusable annotations to {path}")
    return 0 if rows else 2


def score(args, p):
    directory = p["work"] / "runs" / args.name
    run, rows = read_json(directory / "run.json"), predictions(directory)
    labels = read_json(p["resolve"](args.truth))
    if labels.get("role") != "evaluation_truth":
        raise ValueError("Not an evaluation-truth file")
    if labels["frames_manifest_sha256"] != run["frames_manifest_sha256"]:
        raise ValueError("Truth belongs to a different frame extraction; do not align by guess")
    by_id = {r["sample_id"]: r for r in rows}
    if len({x["sample_id"] for x in labels["rows"]}) != len(labels["rows"]):
        raise ValueError("Duplicate reference sample IDs")
    errors, scored, wrong, negatives, false_neg_accept, eligible, rejected, retrieval = [], [], 0, 0, 0, 0, 0, []
    for label in labels["rows"]:
        if not label.get("eligible", True):
            continue
        if label["sample_id"] not in by_id:
            raise ValueError("Truth sample not in predictions")
        row = by_id[label["sample_id"]]
        if abs(row["timestamp_s"] - label["timestamp_s"]) > 1e-4:
            raise ValueError("Truth timestamp disagrees with the exact sample")
        accepted = row["status"] == "CAMERA_POSE" and row["metric_qualified"]
        if label.get("negative", False):
            negatives += 1
            false_neg_accept += accepted
            continue
        target = np.asarray(label["camera_xyz_m"], float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("Invalid camera-position reference label")
        eligible += 1
        if label.get("positive_reference_ids"):
            positive = set(label["positive_reference_ids"])
            ranked = [c["id"] for c in row.get("candidates", [])]
            retrieval.append({str(k): any(v in positive for v in ranked[:k]) for k in (1, 3, 5)})
        if not accepted:
            rejected += 1
            continue
        error = float(np.linalg.norm(np.asarray(row["camera_xyz_m"][:2]) - target[:2]))
        errors.append(error)
        wrong += error > p["acceptance"]["wrong_fix_error_m"]
        scored.append(dict(sample_id=row["sample_id"], timestamp_s=row["timestamp_s"], error_xy_m=error))
    coverage = len(errors) / eligible if eligible else None
    p95 = float(np.percentile(errors, 95)) if errors else None
    gates = dict(enough_labeled_positive_frames=eligible >= p["acceptance"]["min_labeled_frames"],
        enough_negative_frames=negatives >= p["acceptance"]["min_negative_frames"],
        positive_frame_coverage=coverage is not None and coverage >= p["acceptance"]["min_coverage"],
        horizontal_error=p95 is not None and p95 <= p["acceptance"]["p95_error_m"],
        wrong_accepted_locations=bool(errors) and wrong / len(errors) <= p["acceptance"]["max_wrong_fix_fraction"],
        negative_rejection=negatives > 0 and false_neg_accept == 0)
    report = dict(eligible_labeled_positive_frames=eligible, accepted_labeled_positive_frames=len(errors),
        rejected_labeled_positive_frames=rejected, labeled_frame_coverage=coverage,
        horizontal_p50_m=float(np.median(errors)) if errors else None, horizontal_p95_m=p95,
        horizontal_rmse_m=float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
        max_horizontal_error_m=max(errors) if errors else None,
        wrong_accepted_positive_locations=wrong, labeled_negatives=negatives,
        accepted_negative_locations=false_neg_accept, recall={str(k):float(np.mean([r[str(k)] for r in retrieval]))
            for k in (1, 3, 5)} if retrieval else None,
        retrieval_labeled_queries=len(retrieval), gates=gates,
        pilot_dataset_gate_passed=all(gates.values()), flight_readiness=False,
        scope="Only exact labeled samples; no interpolation across unobserved truth and no whole-flight accuracy claim",
        truth_sources=sorted({r["reference_source"] for r in labels["rows"]}),
        truth_uncertainty_known=bool(labels["rows"]) and all(r.get("uncertainty_m") is not None for r in labels["rows"] if not r.get("negative")),
        truth_sha256=sha256(p["resolve"](args.truth)), predictions_sha256=sha256(directory / "predictions.jsonl"), rows=scored)
    write_json(directory / "score.json", report)
    print(json.dumps({k:v for k,v in report.items() if k != "rows"}, indent=2))
    return 0


def label_template(args,p):
    frames_dir=p["work"]/args.frames
    manifest=read_json(frames_dir/"manifest.json")
    path=p["resolve"](args.output)
    if path.exists():raise ValueError("Label template exists; choose a new output file")
    data=dict(role="retrieval_labels",frames_manifest_sha256=sha256(frames_dir/"manifest.json"),
        label_source="human review of independent video against the reference photos",
        points=p["points"],rows=[dict(sample_id=f["sample_id"],image=f["image"],timestamp_s=f["timestamp_s"],
            eligible=False,negative=False,positive_reference_ids=[],gcps=[]) for f in manifest["frames"]])
    write_json(path,data);print(path);return 0


def score_retrieval(args,p):
    directory=p["work"]/"runs"/args.name
    run=read_json(directory/"run.json");rows=predictions(directory)
    labels=read_json(p["resolve"](args.labels))
    policy=read_json(p['resolve'](p['label_policy'])) if p.get('label_policy') else {}
    hard_negatives=policy.get('hard_negative_evaluation_enabled',True)
    if labels.get("role")!="retrieval_labels" or labels["frames_manifest_sha256"]!=run["frames_manifest_sha256"]:
        raise ValueError("These labels do not belong to this frame manifest")
    by_id={r["sample_id"]:r for r in rows};hits={1:0,3:0,5:0};n=neg=false_accept=0;confusion=[]
    used=set()
    for label in labels["rows"]:
        if not label.get("eligible",False):continue
        if label["sample_id"] in used:raise ValueError("Duplicate scored label")
        used.add(label["sample_id"]);r=by_id[label["sample_id"]]
        if abs(label["timestamp_s"]-r["timestamp_s"])>1e-4:raise ValueError("Label timestamp mismatch")
        if label.get("negative",False) and label.get("positive_reference_ids"):
            raise ValueError("A reviewed frame cannot be both a negative and a positive reference label")
        if label.get("negative",False):
            neg+=1;false_accept+=r["status"] in ("REFERENCE_MATCH","CAMERA_POSE","EXPLORATORY_POSE")
            continue
        positive=set(label.get("positive_reference_ids",[]))
        if not positive:raise ValueError("An assigned frame needs at least one intended reference label")
        n+=1;rank=[c["id"] for c in r["candidates"]]
        for k in hits:hits[k]+=bool(positive.intersection(rank[:k]))
        confusion.append(dict(sample_id=r["sample_id"],timestamp_s=r["timestamp_s"],positive_ids=sorted(positive),
            top1=rank[0],verified_reference_id=r.get("verified_reference_match",{}).get("reference_id")))
    result=dict(labeled_positive_queries=n,labeled_negative_queries=neg if hard_negatives else 0,
        reference_assigned_frames=n,unassigned_within_map_frames=neg if not hard_negatives else 0,
        reference_matches_on_unassigned_frames=false_accept if not hard_negatives else None,
        hard_negative_evaluation_enabled=hard_negatives,
        recall={str(k):v/n if n else None for k,v in hits.items()},
        false_verified_reference_acceptances=false_accept if hard_negatives else None,
        negative_false_acceptance_fraction=false_accept/neg if neg and hard_negatives else None,
        labels_sha256=sha256(p["resolve"](args.labels)),
        position_accuracy_established=False,rows=confusion,
        caveat="Nine references only. R@5 is lenient; a unique-positive random top5 has 5/9 recall. Neighboring video frames are correlated."
    )
    write_json(directory/"retrieval_score.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},indent=2));return 0


def put(canvas, message, x, y, color=(230, 230, 230), size=.55):
    import textwrap
    lines = textwrap.wrap(str(message), width=58 if x < 800 else 43) or [""]
    for line in lines:
        cv2.putText(canvas, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)
        y += 23
    return y


def map_pixel(xy):
    return int(870 + (xy[0] + 1) * 34), int(520 - (xy[1] + 1) * 34)


def render(args, p):
    import imageio_ffmpeg
    directory = p["work"] / "runs" / args.name
    run, rows = read_json(directory / "run.json"), predictions(directory)
    manifest = read_json(Path(run["frames_dir"]) / "manifest.json")
    truth = {}
    if args.truth:
        labels = read_json(p["resolve"](args.truth))
        if labels.get("frames_manifest_sha256") != run["frames_manifest_sha256"]:
            raise ValueError("Truth and frame manifests differ")
        truth = {r["sample_id"]:r for r in labels["rows"] if r.get("eligible", True) and not r.get("negative", False)}
    path = directory / "comparison.mp4"
    if path.exists():
        raise ValueError("Comparison already exists; preserve it or choose another run")
    writer = imageio_ffmpeg.write_frames(str(path), (1280, 720), fps=args.fps,
        codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=7,
        output_params=["-movflags", "+faststart"], ffmpeg_log_level="error")
    writer.send(None)
    period = 1 / manifest["requested_fps"]
    start, end = rows[0]["timestamp_s"], rows[-1]["timestamp_s"] + period
    idx, current, trail = -1, None, []
    count = 0
    try:
        for clock in np.arange(start, end, 1 / args.fps):
            j = idx
            while j + 1 < len(rows) and rows[j + 1]["timestamp_s"] <= clock + 1e-6:
                j += 1
            if j != idx:
                idx = j
                row = rows[idx]
                current = cv2.imread(str(Path(run["frames_dir"]) / row["image"]))
                if row["status"] == "CAMERA_POSE":
                    trail.append((row["timestamp_s"], row["camera_xyz_m"][:2]))
                else:
                    trail.append((row["timestamp_s"], None))
            canvas = np.full((720, 1280, 3), (23, 26, 30), np.uint8)
            put(canvas, "OFFLINE MODEL REPLAY    |    1x video time", 20, 30, size=.7)
            put(canvas, f"t={clock:.2f}s  source frame {row['source_frame']}  {row['status']}", 20, 62)
            put(canvas, f"Image time {row['timestamp_s']:.3f}s  sample age {clock-row['timestamp_s']:.3f}s", 20, 88, size=.46)
            ih, iw = current.shape[:2]
            scale = min(780 / iw, 515 / ih)
            image = cv2.resize(current, (round(iw * scale), round(ih * scale)))
            y, x = 100 + (515-image.shape[0])//2, 10 + (780-image.shape[1])//2
            canvas[y:y+image.shape[0], x:x+image.shape[1]] = image
            put(canvas, f"Model/geometry processing {row['processing_ms']:.0f} ms on this host", 20, 650)
            put(canvas, "Playback speed does not prove real-time inference on a Pi", 20, 678, size=.5)
            put(canvas, "Local measured grid in meters", 820, 105, size=.65)
            put(canvas, "X right  Y up  Z above ground", 820, 132)
            for value in (0, 4, 8):
                a, b = map_pixel([value, 0]), map_pixel([value, 8])
                cv2.line(canvas, a, b, (75, 75, 75), 1)
                a, b = map_pixel([0, value]), map_pixel([8, value])
                cv2.line(canvas, a, b, (75, 75, 75), 1)
            for point in p["points"]:
                xy = point["xyz_m"][:2]
                center = map_pixel(xy)
                cv2.circle(canvas, center, 4, (200, 200, 200), -1)
                cv2.putText(canvas, f"{xy[0]:g},{xy[1]:g}", (center[0]+5, center[1]-6), cv2.FONT_HERSHEY_SIMPLEX, .42, (200,200,200),1)
            for a, b in zip(trail, trail[1:]):
                if a[1] is not None and b[1] is not None and b[0]-a[0] < period*1.75:
                    cv2.line(canvas, map_pixel(a[1]), map_pixel(b[1]), (220, 160, 65), 2)
            valid = row["status"] in ("CAMERA_POSE", "EXPLORATORY_POSE") and clock-row["timestamp_s"] <= p["acceptance"]["freshness_s"]
            if valid:
                cv2.circle(canvas, map_pixel(row["camera_xyz_m"][:2]), 7, (255, 170, 40), -1)
                put(canvas, "Blue: estimated camera center", 820, 566, (255,170,40))
                put(canvas, "XYZ " + ", ".join(f"{v:.2f}" for v in row["camera_xyz_m"]) + " m", 820, 590)
                if not row["metric_qualified"]:
                    put(canvas, "Exploratory geometry; reference calibration missing", 820, 615, (0,180,255), .48)
            else:
                put(canvas, "NO VALID CAMERA POSITION", 820, 566, (70, 90, 255))
                if row.get("ground_xy_m") and row["status"] == "GROUND_POINT":
                    cv2.circle(canvas, map_pixel(row["ground_xy_m"]), 8, (230,90,230), 2)
                    put(canvas, "Purple: optical-axis ground point", 820, 591, (230,90,230))
                elif row.get("coarse_reference_xy_m") is not None:
                    cv2.circle(canvas, map_pixel(row["coarse_reference_xy_m"]), 10, (0, 190, 255), 2)
                    put(canvas, "Orange: retrieved reference label", 820, 591, (0,190,255))
                    put(canvas, "This label is not a drone position", 820, 615, (0,190,255), .48)
                if row.get("verified_reference_match"):
                    m = row["verified_reference_match"]
                    if m.get("reference_xy_m") is not None:
                        cv2.drawMarker(canvas,map_pixel(m["reference_xy_m"]),(230,90,230),cv2.MARKER_DIAMOND,18,2)
                    put(canvas,f"SIFT verified reference {m['reference_id']}",820,640,(230,90,230),.45)
            label = truth.get(row["sample_id"])
            if label:
                cv2.drawMarker(canvas, map_pixel(label["camera_xyz_m"][:2]), (80,230,100), cv2.MARKER_CROSS, 20,2)
                put(canvas, "Green: separate reference label", 820, 664, (80,230,100), .48)
            else:
                put(canvas, "Position accuracy: unscored here", 820, 664, size=.48)
            if row.get("candidates"):
                best = row["candidates"][0]
                put(canvas, f"Top reference {best['id']} cosine {best['cosine']:.3f}", 820, 66, size=.48)
            writer.send(np.ascontiguousarray(canvas[:, :, ::-1]))
            if count == 0:
                cv2.imwrite(str(directory / "preview.jpg"), canvas)
            count += 1
    finally:
        writer.close()
    write_json(directory / "render.json", dict(output=str(path), frames=count, fps=args.fps,
        duration_s=count/args.fps, playback="1x original PTS span; sampled camera images held between samples",
        inference_is_offline=True, truth_is_display_only=True))
    print(f"Side-by-side replay: {path}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    sub = parser.add_subparsers(dest="command", required=True)
    q = sub.add_parser("inspect", help="Audit the actual video and first decoded frame")
    q.add_argument("--video")
    q = sub.add_parser("extract", help="Sample frames using decoded presentation timestamps")
    q.add_argument("--video");q.add_argument("--name", default="frames")
    q.add_argument("--fps", type=float, default=5.)
    q.add_argument("--max-edge", type=int, default=1280)
    q.add_argument("--max-frames", type=int, default=3000)
    q.add_argument("--start", type=float, default=0.)
    q.add_argument("--end", type=float)
    q = sub.add_parser("index", help="Build an isolated gallery from independent labeled photos")
    q.add_argument("--references");q.add_argument("--branch", choices=("sat", "drone"), default="sat")
    q.add_argument("--max-edge", type=int, default=1280)
    q = sub.add_parser("predict", help="Run the existing ONNX model plus measured planar geometry")
    q.add_argument("--frames", default="frames");q.add_argument("--name", default="paired")
    q.add_argument("--branch", choices=("sat", "drone"), default="sat")
    q.add_argument("--top-k", type=int, default=5);q.add_argument("--max-edge", type=int, default=1280)
    q.add_argument('--grid-max-speed-mps', type=float, help='Enable time-bounded filtering on a measured cell grid')
    q.add_argument('--grid-start-cell', help='Independently confirmed start-cell ID, for example p00')
    q.add_argument('--grid-start-xy-m', type=float, nargs=2, metavar=('X','Y'),
                   help='Independently measured camera start coordinates in the project grid')
    q.add_argument('--grid-anchor-age-s', type=float, default=3.)
    q.add_argument('--grid-margin-m', type=float, default=.25)
    q.add_argument('--grid-use-marker-anchor', action='store_true',
                   help='Experimental use of verified marker identity as a cell proxy for uncalibrated replay')
    q = sub.add_parser("render", help="Render camera and map at 1x recording time, including rejections")
    q.add_argument("--name", default="paired");q.add_argument("--fps", type=float, default=10.)
    q.add_argument("--truth")
    q = sub.add_parser("truth", help="Create marker-derived evaluation labels using calibrated camera PnP")
    q.add_argument("--annotations", required=True);q.add_argument("--output", default="truth.json")
    q.add_argument("--frames", default="frames")
    q = sub.add_parser("score", help="Score exact labeled frames, coverage, rejections and hard negatives")
    q.add_argument("--name", default="paired");q.add_argument("--truth", default="truth.json")
    q = sub.add_parser("label-template", help="Prepare a label file for the offline annotation page")
    q.add_argument("--frames",default="frames");q.add_argument("--output",default="labels.template.json")
    q = sub.add_parser("score-retrieval",help="Score human place labels without pretending they are camera XYZ")
    q.add_argument("--name",default="paired");q.add_argument("--labels",default="labels.json")
    args = parser.parse_args()
    if args.command=='predict' and args.grid_max_speed_mps is None and (
            args.grid_start_cell or args.grid_start_xy_m is not None or args.grid_use_marker_anchor):
        parser.error('Set --grid-max-speed-mps to enable the grid prior.')
    if hasattr(args, "fps") and args.fps <= 0 or hasattr(args, "top_k") and args.top_k < 1:
        parser.error("fps and top-k must be positive")
    try:
        p = project(args.project)
        return {"inspect":inspect_video, "extract":extract, "index":index_gallery,
                "predict":predict, "render":render, "truth":truth_from_markers, "score":score,
                "label-template":label_template,"score-retrieval":score_retrieval}[args.command](args, p)
    except (ValueError, FileNotFoundError, RuntimeError, KeyError) as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
