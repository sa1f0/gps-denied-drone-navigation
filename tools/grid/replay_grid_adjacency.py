"""Replay global and motion-bounded retrieval on the saved nine-point X500 audit."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from localnav.grid_reachability import GridMotionPrior


def archived_rows():
    project = ROOT/'experiments/grid_20261105/project.json'
    points = {point['id'].removeprefix('p'): point['xyz_m'][:2]
              for point in json.loads(project.read_text(encoding='utf-8'))['points']}
    ranked = ROOT/'output/training/ranked_fallback_20261122/candidate_metrics.csv'
    geometry = ROOT/'output/training/policy_comparison_20261122/all_geometry_candidates.csv'
    with geometry.open(encoding='utf-8', newline='') as stream:
        verdicts = {}
        for row in csv.DictReader(stream):
            accepted = (row['accepted']=='True' and int(row['inliers'])>=16 and float(row['ratio'])>=.45
                        and float(row['query_coverage'])>=.08)
            verdicts[(int(row['sequence']),row['reference_id'])] = accepted
    by_frame = defaultdict(list)
    with ranked.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            by_frame[int(row['sequence'])].append(row)
    frames = []
    for sequence, rows in by_frame.items():
        rows.sort(key=lambda row: int(row['ai_rank']))
        first = rows[0]
        ranking = [row['reference_id'] for row in rows]
        if set(ranking) != set(points) or len(ranking) != len(points):
            raise ValueError(f'Frame {sequence} lacks a full ranking of distinct declared cells.')
        frames.append(dict(sequence=sequence, timestamp_s=float(first['time_s']), label=first['marker_label'] or None,
                           ranking=ranking, geometry={ref for ref in ranking if verdicts[(sequence,ref)]}))
    return points, sorted(frames, key=lambda row: row['timestamp_s'])


def evaluate(frames, points, top_k, prior=None):
    totals = dict(frames=len(frames), labeled=0, bounded_queries=0, raw_top1_excluded=0,
                  label_excluded=0, correct_top1=0, correct_in_shortlist=0, geometry_trials=0,
                  geometry_accepts=0, labeled_geometry_agrees=0, labeled_geometry_disagrees=0)
    records = []
    for frame in frames:
        t = frame['timestamp_s']
        scope = prior.scope(t) if prior else None
        eligible = scope.allowed if scope else points.keys()
        ranking = frame['ranking']
        shortlist = [cell for cell in ranking if cell in eligible][:top_k]
        passing = [cell for cell in shortlist if cell in frame['geometry']]
        first = shortlist[0] if shortlist else None
        chosen = passing[0] if passing else None
        if prior:
            # A single unambiguous geometry result can be confirmed on a subsequent frame.
            # Human labels are used below for scoring and never feed this state.
            prior.observe(chosen if len(passing)==1 else None, t)
        label = frame['label']
        totals['bounded_queries'] += bool(scope and scope.reason=='motion_bounded')
        totals['raw_top1_excluded'] += ranking[0] not in eligible
        totals['geometry_trials'] += len(shortlist)
        totals['geometry_accepts'] += chosen is not None
        if label is not None:
            totals['labeled'] += 1
            totals['label_excluded'] += label not in eligible
            totals['correct_top1'] += first == label
            totals['correct_in_shortlist'] += label in shortlist
            totals['labeled_geometry_agrees'] += chosen == label
            totals['labeled_geometry_disagrees'] += chosen is not None and chosen != label
        records.append(dict(sequence=frame['sequence'], timestamp_s=t, label=label, raw_top1=ranking[0],
                            top1=first, shortlist=' '.join(shortlist), geometry_choice=chosen,
                            gate=scope.reason if scope else 'global', anchor=scope.anchor if scope else None,
                            allowed=' '.join(sorted(eligible)), label_excluded=label is not None and label not in eligible))
    return totals, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--speeds', nargs='+', type=float, default=(1.,2.,4.), help='Hypothetical speed bounds in m/s')
    parser.add_argument('--anchor-age', type=float, default=3.)
    parser.add_argument('--margin', type=float, default=.25)
    parser.add_argument('--top-k', type=int, default=5)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error('Set --top-k to at least one.')
    points, frames = archived_rows()
    summary = dict(scope='Archived image retrieval and geometry from one X500 recording. '
                   'When tracked, the geometrically matched marker is a cell proxy. Human labels score marker identity only.',
                   speed_note='The evaluated speed bounds are hypotheses. This replay has no independently measured speed or XYZ.',
                   anchor_age_s=args.anchor_age, margin_m=args.margin, top_k=args.top_k, policies={})
    policies = [('global', None)]
    for speed in dict.fromkeys(args.speeds):
        prior = GridMotionPrior(points, max_speed_mps=speed, max_anchor_age_s=args.anchor_age, margin_m=args.margin)
        policies.append((f'{speed:g}_m_s', prior))
    args.output.mkdir(parents=True, exist_ok=False)
    for name, prior in policies:
        totals, records = evaluate(frames, points, args.top_k, prior)
        summary['policies'][name] = totals
        with (args.output/f'{name}.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
