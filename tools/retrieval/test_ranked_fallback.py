"""Offline ranked-candidate experiment on the November 17 Pi recording.

Uses the field-review sample manifest, model pair, gallery and frozen gates.
All nine candidates are evaluated for diagnostics. Each top-K policy selects
the first passing candidate in AI order, or abstains. No aircraft connection.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from localnav.retrieval import Encoder, digest
from localnav.grid_validation import read_image, match_reference_image, transform
from tools.field.review_x500_field import plausible_footprint

OUT = ROOT / 'output/training/ranked_fallback_20261122'
DATA = Path('E:/geolocalization/datasets/20261117_154145_159924')
PRIOR = ROOT / 'output/real_flights/x500_20261117_review'


def evaluate(image, reference, features, matcher, seed):
    """Diagnostic equivalent of match_reference_image + plausible_footprint."""
    cv2.setRNGSeed(seed)
    kp, desc = features
    rk, rd = reference['features']
    result = dict(good_matches=0, inliers=None, inlier_ratio=None, coverage=None,
                  basic_pass=False, accepted=False, reason='too few features')
    if desc is None or rd is None or min(len(desc), len(rd)) < 16:
        return result
    pairs = matcher.knnMatch(desc, rd, k=2)
    good = [a for pair in pairs if len(pair) == 2 for a,b in [pair] if a.distance < .8*b.distance]
    result['good_matches'] = len(good)
    if len(good) < 16:
        return result | dict(reason='too few ratio matches')
    src = np.float32([kp[m.queryIdx].pt for m in good])
    dst = np.float32([rk[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3., maxIters=3000, confidence=.999)
    if H is None or mask is None or not np.isfinite(H).all():
        return result | dict(reason='homography failed')
    keep = mask.ravel().astype(bool)
    count, ratio = int(keep.sum()), float(keep.mean())
    result.update(inliers=count, inlier_ratio=ratio)
    if count < 16 or ratio < .45:
        return result | dict(reason='weak RANSAC consensus')
    coverage = cv2.contourArea(cv2.convexHull(src[keep])) / (image.shape[0]*image.shape[1])
    result['coverage'] = float(coverage)
    if coverage < .08:
        return result | dict(reason='clustered inliers')
    result['basic_pass'] = True
    passed = plausible_footprint(dict(query_to_reference=H.tolist()), image.shape, reference['image'].shape)
    return result | dict(accepted=bool(passed), reason='accepted' if passed else 'implausible footprint')


def write_csv(file, rows):
    with file.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    sift = cv2.SIFT_create(nfeatures=2000)
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
    manifest = list(csv.DictReader((PRIOR/'model_predictions.csv').open(newline='')))
    selected = {int(r['sequence']):r for r in manifest}
    images = {}
    for line in (DATA/'frames.jsonl').open(encoding='utf-8'):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row['sequence'] in selected:
            images[row['sequence']] = DATA/row['image']
    if set(images) != set(selected):
        raise ValueError('Missing selected raw images')
    export = json.loads((ROOT/'weights/onnx/export.json').read_text())
    for branch in ('drone','sat'):
        assert digest(ROOT/f'weights/onnx/{branch}.onnx') == export[f'{branch}_sha256']
    drone, sat = Encoder(ROOT/'weights/onnx/drone.onnx'), Encoder(ROOT/'weights/onnx/sat.onnx')
    gallery, embeddings, ref_hashes = {}, [], {}
    for file in sorted((ROOT/'data/grid_labels_20261120').glob('*.jfif')):
        image,_,_ = read_image(file,max_edge=960)
        gallery[file.stem] = dict(id=file.stem,image=image,features=sift.detectAndCompute(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),None))
        embeddings.append(sat(image)[0])
        ref_hashes[file.name] = digest(file)
    ids = list(gallery)
    assert len(ids)==9
    # Known-answer positive control, excluded from field statistics.
    ref = gallery[ids[4]]
    h,w = ref['image'].shape[:2]
    affine = cv2.getRotationMatrix2D((w/2,h/2),2.,.96)
    affine[:,2] += [12,-8]
    control = cv2.warpAffine(ref['image'],affine,(w,h))
    features = sift.detectAndCompute(cv2.cvtColor(control,cv2.COLOR_BGR2GRAY),None)
    positive = evaluate(control,ref,features,matcher,781)
    assert positive['accepted'], positive
    empty = np.zeros_like(control)
    negative = evaluate(empty,ref,sift.detectAndCompute(cv2.cvtColor(empty,cv2.COLOR_BGR2GRAY),None),matcher,781)
    assert not negative['accepted']
    pairs, queries = [], []
    for index,(seq,old) in enumerate(selected.items()):
        image,_,_ = read_image(images[seq],max_edge=960)
        features = sift.detectAndCompute(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),None)
        scores = np.asarray(embeddings) @ drone(image)[0]
        ranked = np.argsort(scores)[::-1]
        batch = []
        for rank,j in enumerate(ranked,1):
            ref_id = ids[j]
            seed = 781 + seq*10+rank
            metrics = evaluate(image,gallery[ref_id],features,matcher,seed)
            if index==0:
                cv2.setRNGSeed(seed)
                base = match_reference_image(image,gallery[ref_id],sift,matcher,features=features)
                assert bool(base) == metrics['basic_pass'], (rank,metrics)
            row = dict(sequence=seq,time_s=float(old['time_s']),marker_label=old['marker_label'],
                       ai_rank=rank,reference_id=ref_id,cosine=float(scores[j]),**metrics)
            pairs.append(row); batch.append(row)
        first = next((r for r in batch if r['accepted']),None)
        first_basic = next((r for r in batch if r['basic_pass']),None)
        label_rank = next((r['ai_rank'] for r in batch if r['reference_id']==old['marker_label']),None)
        queries.append(dict(sequence=seq,marker_label=old['marker_label'],label_rank=label_rank,
                            first_accepted_rank=first['ai_rank'] if first else None,
                            first_accepted_reference=first['reference_id'] if first else '',
                            first_basic_rank=first_basic['ai_rank'] if first_basic else None))
        if (index+1)%15==0:
            print(f'{index+1}/{len(selected)} frames; {len(pairs)} candidates',flush=True)
    policies=[]
    labelled=[q for q in queries if q['marker_label']]
    for k in range(1,10):
        chosen=[q for q in queries if q['first_accepted_rank'] is not None and q['first_accepted_rank']<=k]
        audited=[q for q in chosen if q['marker_label']]
        policies.append(dict(top_k=k,query_frames=len(queries),
            basic_geometry_frames=sum(q['first_basic_rank'] is not None and q['first_basic_rank']<=k for q in queries),
            accepted_frames=len(chosen),abstained_frames=len(queries)-len(chosen),
            labelled_frames=len(labelled),label_in_shortlist=sum(q['label_rank']<=k for q in labelled),
            accepted_label_agreements=sum(q['marker_label']==q['first_accepted_reference'] for q in audited),
            accepted_label_disagreements=sum(q['marker_label']!=q['first_accepted_reference'] for q in audited),
            mean_candidates_tried=float(np.mean([min(q['first_accepted_rank'] or 9,k) for q in queries]))))
    write_csv(OUT/'candidate_metrics.csv',pairs)
    write_csv(OUT/'frame_results.csv',queries)
    write_csv(OUT/'top_k_results.csv',policies)
    summary=dict(dataset=str(DATA),sample_manifest=str(PRIOR/'model_predictions.csv'),
        samples=len(queries),labelled_samples=len(labelled),candidate_pairs=len(pairs),
        algorithm='First full-gate pass in AI order; otherwise abstain. All ranks evaluated offline for audit.',
        model_pair='drone query / sat reference, unchanged from November 20 field review',
        model_export=export,gallery_sha256=ref_hashes,
        gates=dict(sift_features=2000,lowe_ratio=.8,ransac_px=3,min_inliers=16,min_inlier_ratio=.45,min_query_coverage=.08,
                   footprint_area_relative_to_reference=[.03,5],min_reference_overlap=.04),
        controls=dict(known_affine_warp=positive,blank_query=negative),
        policy_results=policies,rejection_counts=dict(Counter(r['reason'] for r in pairs)),
        limitations=['Same-session exploratory data; thresholds not independently calibrated.',
                    'Manual marker visibility is not surveyed camera pose or exhaustive overlap truth.',
                    'No metric accuracy or real-time Pi performance is established.'])
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    plot(policies,pairs,queries)
    print(json.dumps(dict(policies=policies,rejections=summary['rejection_counts']),indent=2),flush=True)


def plot(policies,pairs,queries):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,4.8),layout='constrained')
    x=np.arange(1,10)
    ax=axes[0]
    basic=[p['basic_geometry_frames'] for p in policies]
    valid=[p['accepted_frames'] for p in policies]
    ax.plot(x,basic,'o-',color='#B87333',label='SIFT / RANSAC gates only',lw=2)
    ax.plot(x,valid,'s-',color='#244C6A',label='Plus footprint check',lw=2)
    ax.set(title=f'Geometry passes across {len(queries)} field frames',xlabel='Maximum AI rank tried (K)',ylabel='Frames with a passing candidate',xticks=x,
           ylim=(-.5,max(max(basic),max(valid),2)+2))
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.grid(axis='y',alpha=.2);ax.legend(loc='upper left',fontsize=9)
    ax.annotate(f'Top-9: {valid[-1]} accepted, {len(queries)-valid[-1]} no match',xy=(9,valid[-1]),xytext=(.37,.25),textcoords='axes fraction',
                color='#244C6A',arrowprops=dict(arrowstyle='-',color='#244C6A'))
    ax=axes[1]
    counts=[p['label_in_shortlist'] for p in policies]
    ax.plot(x,counts,'o-',color='#244C6A',lw=2)
    for rank,count in zip(x,counts):ax.annotate(str(count),(rank,count),xytext=(0,7),textcoords='offset points',ha='center',fontsize=10)
    ax.set(title=f'Labelled reference available ({policies[0]["labelled_frames"]} audited frames)',xlabel='AI shortlist size (K)',ylabel='Frames whose visible marker ID is in shortlist',xticks=x,
           ylim=(0,policies[0]['labelled_frames']+5))
    ax.grid(axis='y',alpha=.2)
    fig.suptitle('Ranked fallback: more candidates still need geometric verification',fontsize=16,weight='bold')
    fig.savefig(OUT/'ranked_fallback.png',dpi=210,facecolor='white')
    fig.savefig(OUT/'ranked_fallback.pdf',facecolor='white');plt.close(fig)
    # Show the strongest deceptive candidate, so a large inlier count is not read as certainty.
    strongest=max(pairs,key=lambda r:(r['basic_pass'],r['inliers'] or 0))
    batch=[r for r in pairs if r['sequence']==strongest['sequence']]
    fig,axes=plt.subplots(2,1,figsize=(10,4.5),sharex=True,gridspec_kw={'height_ratios':[2,.75]},layout='constrained')
    colors=['#244C6A' if r['accepted'] else '#B87333' if r['basic_pass'] else '#AEB6BC' for r in batch]
    axes[0].bar(x,[r['inliers'] or 0 for r in batch],color=colors,width=.65)
    axes[0].axhline(16,color='#555555',ls='--',lw=1,label='16-inlier minimum (other gates also apply)')
    axes[0].set(ylabel='RANSAC inliers');axes[0].grid(axis='y',alpha=.2);axes[0].legend(fontsize=9)
    for j,r in enumerate(batch):
        axes[0].text(j+1,(r['inliers'] or 0)+2,str(r['inliers']) if r['inliers'] is not None else 'not run',ha='center',fontsize=9)
    axes[0].set_ylim(0,max(r['inliers'] or 0 for r in batch)*1.22+5)
    axes[1].set(ylim=(0,1),yticks=[],xticks=x,xticklabels=[f'{r["ai_rank"]}\nref {r["reference_id"]}' for r in batch],xlabel='AI rank and candidate reference')
    short={'too few features':'Few\nfeatures','too few ratio matches':'Few\nmatches','weak RANSAC consensus':'Weak\nconsensus',
           'clustered inliers':'Clustered\ninliers','implausible footprint':'Footprint\nrejected','homography failed':'No\nhomography','accepted':'Accepted'}
    for j,r in enumerate(batch):axes[1].text(j+1,.50,short[r['reason']],ha='center',va='center',fontsize=9,color='#8F4F20' if r['basic_pass'] else '#555555')
    axes[1].spines[['left','right','top']].set_visible(False)
    fig.suptitle(f'Example fallback: frame {strongest["sequence"]} (no rank accepted)',fontsize=15,weight='bold')
    fig.savefig(OUT/'candidate_example.png',dpi=210,facecolor='white')
    fig.savefig(OUT/'candidate_example.pdf',facecolor='white');plt.close(fig)


if __name__=='__main__':
    main()
