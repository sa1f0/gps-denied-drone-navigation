"""Offline policy comparison; no training, deployed configuration or aircraft writes."""
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from localnav.grid_validation import read_image,transform
from localnav.field_registration import mutual_ratio_matches, root_features
from localnav.feature_matching import indexed_ratio_matches
from localnav.retrieval import Encoder,digest
from tools.field.review_x500_field import plausible_footprint

OUT=ROOT/'output/training/policy_comparison_20261122'
PRIOR=ROOT/'output/real_flights/x500_20261117_review'
DATA=Path('E:/geolocalization/datasets/20261117_154145_159924')
NAMES={'paired':'Paired encoder','same':'Same encoder','rotation':'Same + rotations','temporal':'Rotations + smoothing'}


def write_csv(file,rows):
    with file.open('w',newline='',encoding='utf-8') as s:
        w=csv.DictWriter(s,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def geometry(image,reference,features,matcher,seed,details=False,*,indices=None,threshold=3.):
    """Mutual RootSIFT plus MAGSAC and nondegenerate geometry. Knobs frozen in plan.json."""
    kp,desc=features;rk,rd=reference['root']
    result=dict(query_features=len(kp),reference_features=len(rk),matches=0,inliers=None,
                ratio=None,query_coverage=None,reference_coverage=None,symmetric_error_px=None,
                accepted=False,reason='too few features')
    if desc is None or rd is None or min(len(desc),len(rd))<12:return result
    cv2.setRNGSeed(seed)
    good=(mutual_ratio_matches(matcher,desc,rd) if indices is None
          else indexed_ratio_matches(*indices,desc,rd))
    result['matches']=len(good)
    if len(good)<12:return result|dict(reason='too few mutual matches')
    src=np.float32([kp[m.queryIdx].pt for m in good]);dst=np.float32([rk[m.trainIdx].pt for m in good])
    H,mask=cv2.findHomography(src,dst,cv2.USAC_MAGSAC,threshold,maxIters=5000,confidence=.999)
    if H is None or mask is None or not np.isfinite(H).all():return result|dict(reason='no homography')
    keep=mask.ravel().astype(bool);count=int(keep.sum());ratio=float(keep.mean())
    result.update(inliers=count,ratio=ratio)
    if count<12 or ratio<.35:return result|dict(reason='weak consensus')
    qc=cv2.contourArea(cv2.convexHull(src[keep]))/(image.shape[0]*image.shape[1])
    rc=cv2.contourArea(cv2.convexHull(dst[keep]))/(reference['image'].shape[0]*reference['image'].shape[1])
    result.update(query_coverage=float(qc),reference_coverage=float(rc))
    if min(qc,rc)<.04:return result|dict(reason='clustered inliers')
    try:
        backward_H=np.linalg.inv(H)
        # Normalize both directions to a common 960-pixel image scale.
        a=np.linalg.norm(transform(src[keep],H)-dst[keep],axis=1)*960/max(reference['image'].shape[:2])
        b=np.linalg.norm(transform(dst[keep],backward_H)-src[keep],axis=1)*960/max(image.shape[:2])
        error=float(np.median(np.maximum(a,b)))
        footprint=plausible_footprint(dict(query_to_reference=H.tolist()),image.shape,reference['image'].shape)
    except (ValueError,np.linalg.LinAlgError,cv2.error):return result|dict(reason='degenerate geometry')
    result['symmetric_error_px']=error
    if error>2.5:return result|dict(reason='large symmetric error')
    if not footprint:return result|dict(reason='implausible footprint')
    result=result|dict(accepted=True,reason='accepted')
    if details:
        result.update(query_to_reference=H.tolist(),inlier_query_points=src[keep].tolist(),inlier_reference_points=dst[keep].tolist())
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    manifest=list(csv.DictReader((PRIOR/'model_predictions.csv').open(newline='')))
    wanted={int(r['sequence']):r for r in manifest}
    plan=dict(samples=list(wanted),primary_comparison='paired vs same; no fitting on labels',
              retrieval_variants=NAMES,rotation_degrees=[0,90,180,270],temporal_time_constant_s=1.,temporal_reset_gap_s=2.,
              geometric_parameters=dict(clahe_clip=2.,sift_features=4000,sift_contrast=.015,ratio=.8,
                  mutual=True,estimator='USAC_MAGSAC',ransac_px=3.,min_inliers=12,min_ratio=.35,
                  min_hull_coverage_each_image=.04,max_median_symmetric_error_px=2.5,
                  unchanged_full_footprint_check=True),
              evaluation='First Alt Hold pass (7 labels) and second pass (22 labels), same session. Prior baseline labels already inspected; exploratory, not a sealed final test.',
              training='None. Existing model weights remain unchanged.')
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    paths={}
    for line in (DATA/'frames.jsonl').open(encoding='utf-8'):
        try:r=json.loads(line)
        except json.JSONDecodeError:continue
        if r['sequence'] in wanted:paths[r['sequence']]=DATA/r['image']
    assert set(paths)==set(wanted)
    export=json.loads((ROOT/'weights/onnx/export.json').read_text())
    for branch in ('drone','sat'):assert digest(ROOT/f'weights/onnx/{branch}.onnx')==export[f'{branch}_sha256']
    drone,sat=Encoder(ROOT/'weights/onnx/drone.onnx'),Encoder(ROOT/'weights/onnx/sat.onnx')
    sift=cv2.SIFT_create(nfeatures=4000,contrastThreshold=.015)
    matcher=cv2.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=64))
    gallery={};same=[];paired=[];rotations=[]
    for file in sorted((ROOT/'data/grid_labels_20261120').glob('*.jfif')):
        image,_,_=read_image(file,max_edge=960)
        gallery[file.stem]=dict(image=image,root=root_features(image,sift))
        same.append(drone(image)[0]);paired.append(sat(image)[0])
        rotations.append([drone(np.ascontiguousarray(np.rot90(image,k)))[0] for k in range(4)])
    ids=list(gallery);same=np.asarray(same);paired=np.asarray(paired);rotations=np.asarray(rotations)
    # Positive known-warp control and a featureless negative, excluded from field metrics.
    ref=gallery[ids[4]];h,w=ref['image'].shape[:2]
    A=cv2.getRotationMatrix2D((w/2,h/2),3.,.93);A[:,2]+=[15,-10]
    positive_img=cv2.warpAffine(ref['image'],A,(w,h))
    positive=geometry(positive_img,ref,root_features(positive_img,sift),matcher,781)
    blank=np.zeros_like(positive_img)
    negative=geometry(blank,ref,root_features(blank,sift),matcher,781)
    assert positive['accepted'] and not negative['accepted'],(positive,negative)
    rows=[];scores_cache={};last_time=None;state=None
    for index,(seq,old) in enumerate(wanted.items()):
        image,_,_=read_image(paths[seq],max_edge=960)
        q=drone(image)[0]
        current={'paired':paired@q,'same':same@q,'rotation':np.max(rotations@q,axis=1)}
        time=float(old['time_s'])
        if last_time is None or time-last_time>2.:state=current['rotation'].copy()
        else:
            alpha=math.exp(-(time-last_time))
            state=alpha*state+(1-alpha)*current['rotation']
        current['temporal']=state.copy();last_time=time
        scores_cache[seq]=current
        for policy,scores in current.items():
            order=np.argsort(scores)[::-1];label=old['marker_label']
            rows.append(dict(sequence=seq,time_s=time,pass_id=1 if time<200 else 2,marker_label=label,policy=policy,
                top1=ids[order[0]],top3=' '.join(ids[j] for j in order[:3]),
                correct_rank=[ids[j] for j in order].index(label)+1 if label else None,
                top1_score=float(scores[order[0]]),margin=float(scores[order[0]]-scores[order[1]])))
        if (index+1)%30==0:print(f'Retrieval {index+1}/{len(wanted)}',flush=True)
    metrics=[]
    for split in ('all','pass1','pass2'):
        for policy in NAMES:
            batch=[r for r in rows if r['marker_label'] and r['policy']==policy and (split=='all' or r['pass_id']==int(split[-1]))]
            metrics.append(dict(split=split,policy=policy,n=len(batch),top1=sum(r['correct_rank']==1 for r in batch),
                                top3=sum(r['correct_rank']<=3 for r in batch),top5=sum(r['correct_rank']<=5 for r in batch)))
    write_csv(OUT/'retrieval_predictions.csv',rows);write_csv(OUT/'retrieval_metrics.csv',metrics)
    print('RETRIEVAL '+json.dumps(metrics),flush=True)
    # Keep the full all-nine geometry audit on the labelled subset only.
    geometry_rows=[]
    labelled=[(seq,r) for seq,r in wanted.items() if r['marker_label']]
    for index,(seq,old) in enumerate(labelled):
        image,_,_=read_image(paths[seq],max_edge=960);features=root_features(image,sift)
        for j,refid in enumerate(ids):
            result=geometry(image,gallery[refid],features,matcher,781+seq*10+j)
            geometry_rows.append(dict(sequence=seq,marker_label=old['marker_label'],reference_id=refid,**result))
        if (index+1)%5==0:print(f'Geometry {index+1}/{len(labelled)}',flush=True)
    write_csv(OUT/'geometry_candidates.csv',geometry_rows)
    paired_lookup={(r['sequence'],r['reference_id']):r for r in geometry_rows}
    geometry_metrics=[]
    for policy in NAMES:
        selected=[]
        for seq,old in labelled:
            order=np.argsort(scores_cache[seq][policy])[::-1]
            first=next((paired_lookup[seq,ids[j]] for j in order if paired_lookup[seq,ids[j]]['accepted']),None)
            if first:selected.append(first)
        geometry_metrics.append(dict(policy=policy,n=len(labelled),accepted=len(selected),
                marker_agreement=sum(r['reference_id']==r['marker_label'] for r in selected),
                marker_disagreement=sum(r['reference_id']!=r['marker_label'] for r in selected)))
    result=dict(retrieval_metrics=metrics,geometry_metrics=geometry_metrics,geometry_reasons=dict(Counter(r['reason'] for r in geometry_rows)),
                controls=dict(known_affine_warp=positive,blank_image=negative),model_export=export,
                limits=['Marker ID agreement only, not metric positioning accuracy.',
                        'No independent test session, no trained weight updates.',
                        'No Pi latency benchmark and no deployment changes.'])
    (OUT/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    plot(metrics,geometry_metrics)
    print('GEOMETRY '+json.dumps(geometry_metrics),flush=True)


def plot(metrics,geometry_metrics):
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(12,4.9),layout='constrained')
    for ax,split,title in zip(axes,['all','pass2'],['All 29 audited frames','Second pass: 22 audited frames']):
        batch=[r for r in metrics if r['split']==split];x=np.arange(len(batch))
        a=ax.bar(x-.18,[100*r['top1']/r['n'] for r in batch],width=.35,color='#244C6A',label='Top-1 marker agreement')
        b=ax.bar(x+.18,[100*r['top3']/r['n'] for r in batch],width=.35,color='#ABBCCA',label='Marker in top 3')
        for bars,key in [(a,'top1'),(b,'top3')]:
            for bar,r in zip(bars,batch):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+2,f'{r[key]}/{r["n"]}',ha='center',fontsize=9)
        ax.set(title=title,ylabel='Audited frames (%)',ylim=(0,110),xticks=x,xticklabels=['Paired','Same\nencoder','Same +\nrotations','Rotations +\nsmoothing'])
        ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    axes[0].legend(loc='upper left',fontsize=9)
    fig.suptitle('Retrieval policy comparison without retraining',fontsize=16,weight='bold')
    fig.savefig(OUT/'policy_comparison.png',dpi=210,facecolor='white');fig.savefig(OUT/'policy_comparison.pdf');plt.close(fig)


if __name__=='__main__':main()
