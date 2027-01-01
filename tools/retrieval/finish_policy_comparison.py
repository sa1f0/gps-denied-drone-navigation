"""Extend the frozen matcher comparison to all 165 samples, reusing measured pairs."""
import csv
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
import tools.retrieval.compare_verification_policies as comparison
from localnav.grid_validation import read_image

OUT=comparison.OUT


def conservative(row):
    return row['accepted'] and row['inliers']>=16 and row['ratio']>=.45 and row['query_coverage']>=.08


def main():
    cv2.setNumThreads(2)
    measured=list(csv.DictReader((OUT/'geometry_candidates.csv').open(newline='')))
    for r in measured:
        for key in ('sequence','query_features','reference_features','matches','inliers'):
            r[key]=int(r[key]) if r[key] else None
        for key in ('ratio','query_coverage','reference_coverage','symmetric_error_px'):
            r[key]=float(r[key]) if r[key] else None
        r['accepted']=r['accepted']=='True'
    lookup={(r['sequence'],r['reference_id']):r for r in measured}
    ranked=list(csv.DictReader((ROOT/'output/training/ranked_fallback_20261122/candidate_metrics.csv').open(newline='')))
    sequences=sorted({int(r['sequence']) for r in ranked})
    orders={seq:sorted([r for r in ranked if int(r['sequence'])==seq],key=lambda r:int(r['ai_rank'])) for seq in sequences}
    paths={}
    for line in (comparison.DATA/'frames.jsonl').open(encoding='utf-8'):
        try:r=json.loads(line)
        except json.JSONDecodeError:continue
        if r['sequence'] in orders:paths[r['sequence']]=comparison.DATA/r['image']
    sift=cv2.SIFT_create(nfeatures=4000,contrastThreshold=.015)
    matcher=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=64))
    gallery={}
    for file in sorted((ROOT/'data/grid_labels_20261120').glob('*.jfif')):
        image,_,_=read_image(file,max_edge=960)
        gallery[file.stem]=dict(image=image,root=comparison.root_features(image,sift))
    ids=list(gallery)
    for index,seq in enumerate(sequences):
        if (seq,ids[0]) in lookup:continue
        image,_,_=read_image(paths[seq],max_edge=960);features=comparison.root_features(image,sift)
        for j,ref in enumerate(ids):
            r=dict(sequence=seq,marker_label=orders[seq][0]['marker_label'],reference_id=ref,
                   **comparison.geometry(image,gallery[ref],features,matcher,781+seq*10+j))
            measured.append(r);lookup[seq,ref]=r
        if (index+1)%20==0:print(f'Full sample geometry {index+1}/{len(sequences)}',flush=True)
    comparison.write_csv(OUT/'all_geometry_candidates.csv',sorted(measured,key=lambda r:(r['sequence'],r['reference_id'])))
    policies=[];frame_rows=[]
    for k in range(1,10):
        chosen=[];old_chosen=[]
        for seq in sequences:
            candidates=orders[seq][:k]
            old=next((r for r in candidates if r['accepted']=='True'),None)
            current=next((lookup[seq,r['reference_id']] for r in candidates if conservative(lookup[seq,r['reference_id']])),None)
            if old:old_chosen.append(old)
            if current:chosen.append(current)
            if k==9:
                frame_rows.append(dict(sequence=seq,marker_label=candidates[0]['marker_label'],
                    selected_reference=current['reference_id'] if current else '',
                    selected_rank=next((int(r['ai_rank']) for r in candidates if current and r['reference_id']==current['reference_id']),None)))
        audit=[r for r in chosen if r['marker_label']]
        policies.append(dict(top_k=k,all_frames=len(sequences),accepted_all=len(chosen),abstained_all=len(sequences)-len(chosen),
                audited_frames=29,accepted_audited=len(audit),marker_agreement=sum(r['marker_label']==r['reference_id'] for r in audit),
                marker_disagreement=sum(r['marker_label']!=r['reference_id'] for r in audit),
                accepted_unlabelled=sum(not r['marker_label'] for r in chosen),old_accepted=len(old_chosen)))
    comparison.write_csv(OUT/'conservative_policy_by_k.csv',policies)
    comparison.write_csv(OUT/'conservative_frame_results.csv',frame_rows)
    result=dict(policy='AI-ranked fallback with CLAHE, mutual RootSIFT and MAGSAC; retain original 16 / 45% / 8% minimums and footprint checks.',
                additional_checks='At least 4% reference inlier coverage and <=2.5 px normalized median symmetric transfer error.',
                model_weights_changed=False,summary=policies,
                limits=['Same-session exploratory comparison. This audit already informed earlier analysis.',
                        'Visible marker identity is not surveyed camera position or exhaustive overlap ground truth.',
                        'Unlabelled accepted pairs have not been assigned correctness labels.',
                        'No Pi timing benchmark or flight deployment.'])
    (OUT/'conservative_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    profile=dict(status='offline experiment only; not deployed',query_branch='drone',reference_branch='sat',
        candidate_policy='Try references in AI rank order; accept first passing candidate; otherwise return no match',
        sift=dict(nfeatures=4000,contrastThreshold=.015),clahe=dict(clipLimit=2.,tileGridSize=[8,8]),
        descriptor='RootSIFT: square root of L1-normalized SIFT',mutual_ratio_threshold=.8,
        homography=dict(method='USAC_MAGSAC',threshold_px=3.,max_iterations=5000,confidence=.999),
        min_inliers=16,min_inlier_ratio=.45,min_query_coverage=.08,min_reference_coverage=.04,
        max_normalized_median_symmetric_error_px=2.5,full_query_footprint_check=True,
        footprint_area_relative_to_reference=[.03,5.],min_reference_overlap=.04,
        footprint_other_checks=['same-sign perspective divisors','finite convex polygon','positive orientation'],
        resize_max_edge=960,model_weights_changed=False,
        top5_audited=policies[4],top9_audited=policies[8],
        caution='Image association only. Manual marker agreement does not establish surveyed camera pose.')
    (OUT/'conservative_policy.json').write_text(json.dumps(profile,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(10,5.3),layout='constrained')
    k=np.arange(1,10)
    ax.plot(k,[0]*9,'o--',color='#999999',label='Original matcher',lw=1.8)
    ax.plot(k,[r['marker_agreement'] for r in policies],'o-',color='#245875',label='Improved matcher, original minimums',lw=2.4)
    for x in (1,3,5,9):
        y=policies[x-1]['marker_agreement'];ax.annotate(f'{y}/29',(x,y),xytext=(0,9),textcoords='offset points',ha='center')
    ax.set(title='29 labelled frames from the same recording',xlabel='Maximum AI candidate rank tried',ylabel='Accepted matches agreeing with visible marker ID',
           xticks=k,ylim=(-1,29),yticks=np.arange(0,30,5))
    ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.legend(loc='upper left')
    fig.suptitle('Improved geometric matching without retraining',fontsize=16,weight='bold')
    fig.savefig(OUT/'improved_verification.png',dpi=210,facecolor='white');fig.savefig(OUT/'improved_verification.pdf');plt.close(fig)
    # One actual, marker-labelled positive example for visual verification.
    seq,ref=5218,'48'
    image,_,_=read_image(paths[seq],max_edge=960);features=comparison.root_features(image,sift)
    detail=comparison.geometry(image,gallery[ref],features,matcher,781+seq*10+ids.index(ref),details=True)
    assert conservative(detail)
    (OUT/'example_match.json').write_text(json.dumps(dict(sequence=seq,reference=ref,**detail),indent=2),encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    axes[0].imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB));axes[1].imshow(cv2.cvtColor(gallery[ref]['image'],cv2.COLOR_BGR2RGB))
    axes[0].set_title(f'Pi flight frame {seq}');axes[1].set_title(f'Phone reference {ref}')
    a=np.asarray(detail['inlier_query_points']);b=np.asarray(detail['inlier_reference_points'])
    for i in np.linspace(0,len(a)-1,min(22,len(a)),dtype=int):
        fig.add_artist(ConnectionPatch(xyA=a[i],xyB=b[i],coordsA='data',coordsB='data',axesA=axes[0],axesB=axes[1],color='#20775B',lw=.65,alpha=.45))
        axes[0].plot(*a[i],'.',color='#20A479',ms=4);axes[1].plot(*b[i],'.',color='#20A479',ms=4)
    for ax in axes:ax.axis('off')
    fig.suptitle(f'{detail["inliers"]} mutual geometric inliers; footprint check passed',fontsize=15,weight='bold')
    fig.savefig(OUT/'accepted_match_example.png',dpi=180,facecolor='white');plt.close(fig)
    print(json.dumps(policies,indent=2),flush=True)


if __name__=='__main__':main()
