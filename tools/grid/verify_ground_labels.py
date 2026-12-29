"""Audit approximate ground-corner labels and build a local visual reviewer.

Image-consistency checks use only the video images; human XY is not used to
estimate the pair homography. Reprojection discrepancies are pixel diagnostics,
not camera-position error in meters or evidence of working VIO.
"""
import argparse
from collections import Counter,defaultdict
import itertools
import json
from pathlib import Path
import shutil
import sys
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from localnav.grid_validation import read_json,write_json,sha256
from localnav.grid_labeling import LabelStore
WORK=ROOT/'output/grid_20261105'


def transform(H,p):
    q=H@np.array([p[0],p[1],1.]);return q[:2]/q[2] if abs(q[2])>1e-9 else None


def collect(data,manifest,first=365,last=452):
    expected={f['sample_id']:f for f in manifest['frames']};hints=[];issues=[]
    for row in data['rows']:
        if not first<=row['sample_id']+1<=last:continue
        f=expected[row['sample_id']]
        if row['image']!=f['image'] or abs(row['timestamp_s']-f['timestamp_s'])>1e-6:
            raise ValueError('Frame identity or timestamp differs from the original manifest')
        current=[]
        for n,g in enumerate(row.get('ground_hints',[])):
            if not (0<=g['u']<1280 and 0<=g['v']<720):raise ValueError('Click is outside the cached 1280x720 image')
            h=dict(g,image=row['image'],sample_id=row['sample_id'],ui_frame=row['sample_id']+1,
                timestamp_s=row['timestamp_s'],annotation_index=n)
            hints.append(h);current.append(h)
        for a,b in itertools.combinations(current,2):
            distance=float(np.hypot(a['u']-b['u'],a['v']-b['v']))
            if distance<12 and (a['x_m'],a['y_m'])!=(b['x_m'],b['y_m']):
                issues.append(dict(type='near_duplicate_click',ui_frame=row['sample_id']+1,
                    pixel_separation=distance,ids=[a['landmark_id'],b['landmark_id']],
                    note='Nearby pixels have different coordinate labels; inspect whether a stale estimate remains.'))
    return hints,issues


def check_pairs(hints,threshold=25):
    groups=defaultdict(list)
    for h in hints:groups[h['landmark_id']].append(h)
    features={};sift=cv2.SIFT_create(nfeatures=2600,contrastThreshold=.025)
    matcher=cv2.BFMatcher(cv2.NORM_L2);cache={};pairs=[]
    def image_features(name):
        if name not in features:
            gray=cv2.imread(str(WORK/'frames'/name),0)
            if gray is None:raise ValueError('Frame image could not load: '+name)
            kp,desc=sift.detectAndCompute(gray,None)
            features[name]=(np.array([k.pt for k in kp],np.float32),desc)
        return features[name]
    def match(a,b):
        key=(a,b)
        if key in cache:return cache[key]
        ua,da=image_features(a);ub,db=image_features(b)
        result=dict(status='UNVERIFIED_PAIR',reason='Insufficient distributed feature support')
        if da is not None and db is not None and len(db)>1:
            good=[m for m,n in matcher.knnMatch(da,db,k=2) if m.distance<.75*n.distance]
            unique={}
            for m in sorted(good,key=lambda m:m.distance):unique.setdefault(m.trainIdx,m)
            good=list(unique.values())
            if len(good)>=20:
                src=np.array([ua[m.queryIdx] for m in good]);dst=np.array([ub[m.trainIdx] for m in good])
                H,mask=cv2.findHomography(src,dst,cv2.USAC_MAGSAC,3.,maxIters=4000,confidence=.999)
                if H is not None and mask is not None:
                    keep=mask.ravel().astype(bool);a_hull=cv2.convexHull(src[keep]);b_hull=cv2.convexHull(dst[keep])
                    coverage=min(cv2.contourArea(a_hull),cv2.contourArea(b_hull))/(1280*720)
                    if keep.sum()>=20 and keep.mean()>=.4 and coverage>=.08 and np.linalg.cond(H)<1e8:
                        result=dict(status='IMAGE_PAIR_SUPPORTED',H=H.tolist(),inliers=int(keep.sum()),
                            inlier_fraction=float(keep.mean()),coverage=float(coverage),
                            hull_a=a_hull.reshape(-1,2).tolist(),hull_b=b_hull.reshape(-1,2).tolist())
        cache[key]=result;return result
    for id,observations in groups.items():
        observations.sort(key=lambda h:h['sample_id'])
        for a,b in zip(observations,observations[1:]):
            item=dict(id=id,frame_a=a['ui_frame'],frame_b=b['ui_frame'],image_a=a['image'],image_b=b['image'],
                uv_a=[a['u'],a['v']],uv_b=[b['u'],b['v']],xy_m=[a['x_m'],a['y_m']],
                identity_is_assumed=True,ground_truth_error_m=None)
            if b['timestamp_s']-a['timestamp_s']>1.1:
                item.update(status='UNVERIFIED_GAP',reason='More than 1.1 s between observations; not a local consistency test')
            else:
                matched=match(a['image'],b['image']);item.update({k:v for k,v in matched.items() if k not in ('hull_a','hull_b','H')})
                if matched['status']=='IMAGE_PAIR_SUPPORTED':
                    H=np.array(matched['H']);predicted=transform(H,item['uv_a'])
                    back=transform(np.linalg.inv(H),item['uv_b'])
                    if predicted is None or back is None:item.update(status='UNVERIFIED_PROJECTION')
                    else:
                        error=float((np.linalg.norm(predicted-item['uv_b'])+np.linalg.norm(back-item['uv_a']))/2)
                        inside=all(cv2.pointPolygonTest(np.array(matched[key],np.float32).reshape(-1,1,2),tuple(point),False)>=0
                            for key,point in [('hull_a',item['uv_a']),('hull_b',item['uv_b'])])
                        item.update(projected_uv_b=predicted.tolist(),symmetric_pixel_error=error,inside_feature_hulls=inside,
                            status=('REVIEW_POINT_PAIR' if error>threshold else 'CONSISTENT_IN_IMAGE') if inside else 'UNVERIFIED_EXTRAPOLATION',
                            reason='Same coordinate ID may refer to different tile corners; a homography may also be imperfect.')
            pairs.append(item)
    return pairs


def contact_sheet(hints,directory):
    by_frame=defaultdict(list)
    for h in hints:by_frame[h['image']].append(h)
    cols=6;rows=(len(by_frame)+cols-1)//cols;sheet=Image.new('RGB',(cols*280,rows*205),'#192b3b')
    draw=ImageDraw.Draw(sheet);font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',14)
    for index,(name,points) in enumerate(by_frame.items()):
        x=index%cols*280;y=index//cols*205;im=Image.open(WORK/'frames'/name).convert('RGB').resize((280,158))
        sheet.paste(im,(x,y))
        for p in points:
            u=x+p['u']*280/1280;v=y+p['v']*158/720;draw.ellipse((u-5,v-5,u+5,v+5),outline='#37e5ff',width=2)
        draw.text((x+5,y+160),f"Frame {points[0]['ui_frame']} · "+' / '.join(f"({p['x_m']},{p['y_m']})" for p in points),font=font,fill='white')
        draw.text((x+5,y+181),'estimated uncertainty '+','.join(str(p['uncertainty_m']) for p in points)+' m',font=font,fill='#9db8cf')
    sheet.save(directory/'contact_sheet.jpg')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--labels',type=Path,required=True)
    p.add_argument('--name',default='ground_labels_20261107');a=p.parse_args()
    data=read_json(a.labels);LabelStore(ROOT).validate(data)
    directory=WORK/a.name;directory.mkdir(exist_ok=True)
    previous=directory/'report.json'
    if previous.exists() and read_json(previous).get('source_labels_sha256')!=sha256(a.labels):
        p.error('This output name belongs to another label snapshot; choose a new --name')
    snapshot=directory/f'labels_{sha256(a.labels)[:12]}.json'
    if not snapshot.exists():shutil.copy2(a.labels,snapshot)
    cv2.setNumThreads(2);cv2.setRNGSeed(7)
    manifest=read_json(WORK/'frames/manifest.json');hints,issues=collect(data,manifest)
    if not hints:raise ValueError('No ground hints in the selected interval')
    pairs=check_pairs(hints)
    for i,r in enumerate(pairs):r['pair_index']=i
    statuses=Counter(r['status'] for r in pairs)
    groups=defaultdict(list)
    for h in hints:groups[h['landmark_id']].append(h)
    result=dict(created_utc=datetime.now(timezone.utc).isoformat(),source_labels_sha256=sha256(a.labels),
        source_manifest_sha256=sha256(WORK/'frames/manifest.json'),first_ui_frame=365,last_ui_frame=452,
        annotations=len(hints),annotated_frames=len({h['sample_id'] for h in hints}),coordinate_labels=len(groups),
        estimated_uncertainty_counts=dict(Counter(str(h['uncertainty_m']) for h in hints)),
        pair_status_counts=dict(statuses),pair_review_threshold_px=25,issues=issues,
        reference_camera_prior='User reports most iPhone reference photos were taken nadir, directly centered over their crosshair. Exceptions are not identified per photo.',
        model_weights_changed=False,submeter_accuracy_established=False,vio_tested=False,
        limitations=['Ground labels are estimates of tile-corner coordinates, not camera positions.',
          'A repeated XY ID does not guarantee the same physical tile corner.',
          'Pixel checks use natural feature homographies estimated without human XY; they are conditional image-consistency checks.',
          'The stated uncertainty is subjective, including values below one meter; it is not a measured confidence bound.',
          'This recording has no synchronized IMU dataset supplied, so visual-inertial accuracy cannot be evaluated.'],
        hints=hints,pairs=pairs,landmarks=[dict(id=id,xy_m=[hs[0]['x_m'],hs[0]['y_m']],observations=len(hs),
          metric_truth_eligible=False) for id,hs in groups.items()])
    write_json(directory/'report.json',result)
    contact_sheet(hints,directory)
    frames=[]
    for f in manifest['frames'][364:452]:
        row=data['rows'][f['sample_id']];frames.append(dict(ui_frame=f['sample_id']+1,image=f['image'],timestamp_s=f['timestamp_s'],
            hints=row.get('ground_hints',[]),intended_reference_ids=row.get('positive_reference_ids',[])))
    references=read_json(WORK/'gallery_sat/metadata.json')['references']
    ref_views=[]
    for ref in references:
        image=cv2.imread(str(WORK/'gallery_sat'/ref['image']));h,w=image.shape[:2]
        ref_views.append(dict(id=ref['id'],path='../gallery_sat/'+ref['image'],width=w,height=h,
            image_center=[(w-1)/2,(h-1)/2],suggested_marker_uv=ref.get('anchor_processed_uv'),
            anchor_reviewed=False))
    payload=json.dumps(dict(report=result,frames=frames,references=ref_views),allow_nan=False).replace('</','<\\/')
    template=(ROOT/'experiments/grid_20261105/ground_review.template.html').read_text(encoding='utf-8')
    (directory/'index.html').write_text(template.replace('__REVIEW_DATA__',payload),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('hints','pairs','landmarks')},indent=2))
    print(directory/'index.html')


if __name__=='__main__':main()
