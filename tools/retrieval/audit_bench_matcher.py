"""Check whether cheaper feature matching preserves replay geometry on labeled images."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.retrieval.compare_verification_policies import ROOT, geometry, read_image, root_features
from localnav.feature_matching import flann, trained_flann


def index(features):
    descriptors = features[1]
    return trained_flann(descriptors) if descriptors is not None and len(descriptors)>=12 else None


def accepted(row):
    return row['accepted'] and row['inliers']>=16 and row['ratio']>=.45 and row['query_coverage']>=.08


def check(profile, queries, references):
    max_edge, features, cached = profile
    sift = cv2.SIFT_create(nfeatures=features, contrastThreshold=.015)
    matcher = flann()
    gallery = {}
    for name, path in references:
        image = read_image(path, max_edge=max_edge)[0]
        root = root_features(image, sift)
        gallery[name] = dict(image=image, root=root, index=index(root) if cached else None)

    def match(image, feature_data, query_index, ref, seed):
        indices = (query_index, ref['index']) if cached and query_index is not None and ref['index'] is not None else None
        return geometry(image, ref, feature_data, matcher, seed, indices=indices, threshold=3.*max_edge/960)

    rows = []
    for item, filename in queries:
        image = read_image(filename, max_edge=max_edge)[0]
        start = perf_counter()
        points = root_features(image, sift)
        query_index = index(points) if cached else None
        shortlist = []
        for ref_id in item['ranking'][:5]:
            tested = match(image, points, query_index, gallery[ref_id], 781+item['sample']*10+int(ref_id))
            if accepted(tested):
                shortlist.append(ref_id)
        rows.append(dict(sample=item['sample'], expected=item['label'], selected=next(iter(shortlist), None),
                         accepted_gallery=shortlist, elapsed_ms=(perf_counter()-start)*1000))
    ref = gallery['44']
    height, width = ref['image'].shape[:2]
    transform = cv2.getRotationMatrix2D(((width-1)/2, (height-1)/2), 3., .93)
    transform[:, 2] += [10*max_edge/960, -8*max_edge/960]
    positive = cv2.warpAffine(ref['image'], transform, (width,height))
    negative = positive.copy()
    negative.fill(128)
    controls = []
    for image in (positive, negative):
        root = root_features(image, sift)
        controls.append(accepted(match(image, root, index(root) if cached else None, ref, 18)))
    score = Counter('abstained' if row['selected'] is None else 'agreeing' if row['selected']==row['expected']
                    else 'disagreeing' for row in rows)
    return dict(profile=dict(max_edge=max_edge, features=features, cached=cached), counters=dict(score),
                positive_control=controls[0], blank_control_rejected=not controls[1],
                median_pc_ms=median(row['elapsed_ms'] for row in rows), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path, help='Workbench output folder')
    args = parser.parse_args()
    cv2.setNumThreads(2)
    field = args.session/'model_eval'
    rankings = json.loads((field/'comparison.json').read_text())['resnet50']['field']['rows']
    files = {seq: field/'field_queries'/Path(name).name
             for seq, name in json.loads((field/'frame_paths.json').read_text(encoding='utf-8-sig'))}
    references = [(path.stem,path) for path in sorted((ROOT/'data/grid_labels_20261120').glob('*.jfif'))]
    queries = [(row,files[row['sample']]) for row in rankings]
    profiles = [(960,4000,False),(960,4000,True),(960,2400,True),(768,2400,True),(640,1600,True)]
    result = []
    for profile in profiles:
        entry = check(profile, queries, references)
        result.append(entry)
        print({key:value for key,value in entry.items() if key!='rows'}, flush=True)
    baseline = result[0]
    for profile in result:
        profile['selection_changed'] = sum(a['selected'] != b['selected']
                                           for a,b in zip(baseline['rows'],profile['rows']))
    data = dict(scope='One labeled flight, same ranking and image gates across profiles. Feature index construction uses approximate neighbours. PC timings exclude gallery preparation.',
                profiles=result)
    (args.session/'matcher_comparison.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
