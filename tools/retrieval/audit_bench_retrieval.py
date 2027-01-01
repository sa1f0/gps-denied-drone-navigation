"""Compare two exported retrieval models on frozen offline test image groups."""

import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from localnav.grid_validation import read_image
from localnav.retrieval import Encoder, digest


def paired_encoders(path):
    manifest = json.loads((path/'export.json').read_text(encoding='utf-8-sig'))
    for name in ('sat', 'drone'):
        if digest(path/f'{name}.onnx') != manifest[f'{name}_sha256']:
            raise ValueError(f'{path} is missing the matched {name} branch.')
    return Encoder(path/'drone.onnx', spinning=False), Encoder(path/'sat.onnx', spinning=False)


def compare(model, queries, gallery, gate):
    query_encoder, reference_encoder = paired_encoders(model)
    keys = [key for key, _ in gallery]
    gallery_vectors = np.vstack([reference_encoder(read_image(image, max_edge=960)[0])[0] for _, image in gallery])
    results = []
    for seq, truth, path in queries:
        vector = query_encoder(read_image(path, max_edge=960)[0])[0]
        scores = gallery_vectors @ vector
        order = np.argsort(-scores, kind='stable')
        ranking = [keys[index] for index in order]
        results.append(dict(sample=seq, label=truth, ranking=ranking,
                            rank=ranking.index(truth)+1, top_score=float(scores[order[0]])))
    counts = {f'top{k}': sum(row['rank'] <= k for row in results) for k in (1, 3, 5) if k <= len(keys)}
    counts.update(queries=len(results), gallery=len(gallery))
    if gate is not None:
        counts['geometry_by_k'] = {}
        for k in (1, 3, 5, len(keys)):
            answers = [next((ref for ref in row['ranking'][:k] if (row['sample'], ref) in gate), None) for row in results]
            counts['geometry_by_k'][str(k)] = dict(
                agreeing=sum(answer == row['label'] for row, answer in zip(results, answers)),
                disagreeing=sum(answer is not None and answer != row['label'] for row, answer in zip(results, answers)),
                abstained=answers.count(None))
    return counts | {'rows': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--field-images', type=Path, required=True)
    parser.add_argument('--field-paths', type=Path, required=True)
    parser.add_argument('--compact', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    cv2.setNumThreads(1)
    field_labels = json.loads((root/'output/real_flights/x500_20261117_review/marker_audit.json').read_text())['marker_ids']
    field_queries = [(int(seq), field_labels[str(seq)], args.field_images/Path(original).name)
                     for seq, original in json.loads(args.field_paths.read_text(encoding='utf-8-sig'))]
    if len(field_queries) != len(field_labels) or {str(q[0]) for q in field_queries} != set(field_labels):
        raise ValueError('Expected the complete 29-frame frozen marker audit.')
    field_gallery = [(image.stem, image) for image in sorted((root/'data/grid_labels_20261120').glob('*.jfif'))]
    with (root/'output/training/policy_comparison_20261122/all_geometry_candidates.csv').open(newline='') as stream:
        gate = {(int(row['sequence']), row['reference_id']) for row in csv.DictReader(stream)
                if row['accepted']=='True' and int(row['inliers'])>=16 and float(row['ratio'])>=.45
                and float(row['query_coverage'])>=.08}
    hk = root/'data/hong_kong/images'
    hk_gallery = [(path.parent.name, path) for path in sorted((hk/'satelite').glob('*/*')) if path.is_file()]
    hk_queries = [(str(path.relative_to(hk)), path.parent.name, path)
                  for path in sorted((hk/'drone perspective').glob('*/*')) if path.is_file()]
    report = dict(status='completed', scope='Marker identity in one field recording and site identity in four HK views. '
                  'These images score retrieval and fixed geometry decisions, without surveyed camera position.')
    for name, model in [('resnet50', root/'weights/onnx'), ('compact', args.compact)]:
        field = compare(model, field_queries, field_gallery, gate)
        external = compare(model, hk_queries, hk_gallery, None)
        report[name] = dict(field=field, hk=external, query_model_bytes=(model/'drone.onnx').stat().st_size)
        print(name, {k: v for k, v in field.items() if k!='rows'},
              {k: v for k, v in external.items() if k!='rows'}, flush=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
