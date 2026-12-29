"""Score the selected segment without modifying human annotations or old runs."""
import json
from pathlib import Path
import sys
from collections import Counter
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from localnav.grid_validation import read_json,write_json,sha256
from localnav.retrieval import Encoder
WORK=ROOT/'output/grid_20261105'
OUT=WORK/'label_assessment_20261106'


def score(labels,predictions):
    rows=[r for r in labels['rows'] if 364<=r['sample_id']<=451]
    positive=[r for r in rows if r.get('eligible') and not r.get('negative')]
    negative=[r for r in rows if r.get('eligible') and r.get('negative')]
    counts={str(k):sum(bool(set(r['positive_reference_ids'])&set(c['id'] for c in predictions[r['sample_id']]['candidates'][:k])) for r in positive) for k in (1,3,5)}
    geometry=[]
    for r in positive+negative:
        p=predictions[r['sample_id']];verified=p.get('verified_reference_match',{}).get('reference_id')
        if verified:geometry.append(dict(ui_frame=r['sample_id']+1,reference=verified,
            human_ids=r['positive_reference_ids'],human_negative=r.get('negative',False),
            agrees=verified in r['positive_reference_ids']))
    classes=Counter(id for r in positive for id in r['positive_reference_ids'])
    return dict(selected_frames=len(rows),reviewed=len(positive)+len(negative),positive=len(positive),negative=len(negative),
        unreviewed=len(rows)-len(positive)-len(negative),hits=counts,recall={k:v/len(positive) if positive else None for k,v in counts.items()},
        majority_label_baseline=max(classes.values())/len(positive) if positive else None,
        class_occurrences=dict(classes),verified_reference_matches=geometry,
        position_accuracy_established=False)


def main():
    submissions={name:read_json(OUT/name) for name in ['submitted_labels.json','autosave_labels_snapshot.json']}
    baseline={r['sample_id']:r for r in map(json.loads,(WORK/'runs/paired_checked/predictions.jsonl').read_text().splitlines())}
    cache=OUT/'same_branch_predictions.json'
    if cache.exists():same={int(k):v for k,v in read_json(cache).items()}
    else:
        encoder=Encoder(ROOT/'weights/onnx/drone.onnx');metadata=read_json(WORK/'gallery_sat/metadata.json')
        refs=metadata['references'];gallery=np.array([encoder(cv2.imread(str(WORK/'gallery_sat'/r['image'])))[0] for r in refs])
        same={}
        for f in read_json(WORK/'frames/manifest.json')['frames'][364:452]:
            embedding=encoder(cv2.imread(str(WORK/'frames'/f['image'])))[0]
            scores=gallery@embedding;rank=np.argsort(-scores)
            same[f['sample_id']]=dict(sample_id=f['sample_id'],candidates=[dict(id=refs[i]['id'],cosine=float(scores[i])) for i in rank[:5]])
        write_json(cache,same)
    marks=read_json(OUT/'submitted_marker_annotations.json')
    inconsistencies={}
    for name,labels in submissions.items():
        by={r['image']:r for r in labels['rows']}
        inconsistencies[name]=[dict(image=r['image'],ui_frame=by[r['image']]['sample_id']+1,
            marker_ids=[g['point_id'] for g in r['gcps']],reference_ids=by[r['image']]['positive_reference_ids'],
            negative=by[r['image']].get('negative',False)) for r in marks['images']
            if 364<=by[r['image']]['sample_id']<=451 and any(g['point_id'] not in by[r['image']]['positive_reference_ids'] for g in r['gcps'])]
    result=dict(scope=dict(first_ui_frame=365,last_ui_frame=452,sample_ids=[364,451],
                          start_s=182.01516666666666,end_s=225.50861666666665),
        input_sha256={name:sha256(OUT/name) for name in [*submissions,'submitted_marker_annotations.json']},
        paired_baseline={name:score(labels,baseline) for name,labels in submissions.items()},
        drone_gallery_ablation={name:score(labels,same) for name,labels in submissions.items()},
        annotation_inconsistencies=inconsistencies,
        ablation_note='Same drone encoder for phone gallery and FPV queries. Exploratory domain ablation; no training or geometry fixes. These labels cannot serve as a final held-out test after choosing a model with them.',
        label_note='Submissions retained verbatim. Recognition labels and pixel-marker annotations sometimes disagree; no silent correction was applied.')
    write_json(OUT/'segment_score.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
