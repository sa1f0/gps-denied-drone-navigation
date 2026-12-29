"""Offline planar video mosaic with surveyed fit controls and withheld checks.

Only the explicitly selected one-based labeler frames enter the image graph.
Homographies describe a ground plane, never a 3D camera position. No GPS,
altitude, neural retrieval labels, or check-point coordinates enter matching.
"""
import argparse
import heapq
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'output/offline_dependencies'))
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from localnav.grid_validation import read_json, write_json, sha256

WORK = ROOT / 'output/grid_20261105'
FIT_IDS = ('p00', 'p08', 'p80', 'p88')


def project(H, uv):
    p = np.c_[np.asarray(uv).reshape(-1, 2), np.ones(len(uv))] @ H.T
    den = p[:, 2:3]
    den = np.where(abs(den) < 1e-8, np.where(den < 0, -1e-8, 1e-8), den)
    return p[:, :2] / den


def point_role(point_id):
    # Declared before fitting: every observation of a point has the same role.
    return 'fit' if point_id in FIT_IDS else 'check'


def connect(n, edges):
    adjacency = [[] for _ in range(n)]
    for k, e in enumerate(edges):
        adjacency[e['i']].append((e['j'], k, False))
        adjacency[e['j']].append((e['i'], k, True))
    # Maximum-quality spanning tree, image transforms into the root image.
    root = max(range(n), key=lambda i: len(adjacency[i]))
    transforms = {root: np.eye(3)}
    queue = []
    def push(i):
        for j, k, reverse in adjacency[i]:
            if j not in transforms:
                heapq.heappush(queue, (-edges[k]['inliers'], i, j, k, reverse))
    push(root)
    while queue:
        _, i, j, k, reverse = heapq.heappop(queue)
        if j in transforms:
            continue
        H = np.asarray(edges[k]['H'])  # i_original -> j_original
        transforms[j] = transforms[i] @ (H if reverse else np.linalg.inv(H))
        transforms[j] /= transforms[j][2, 2]
        push(j)
    return transforms


def match_images(frames, directory):
    cache = directory / 'matches.json'
    if cache.exists():
        saved=read_json(cache)
        if saved.get('images') != [f['image'] for f in frames]:
            raise ValueError('Cached matches have a different frame scope; choose a new output name')
        return saved['edges']
    sift = cv2.SIFT_create(nfeatures=2600, contrastThreshold=.025)
    features = []
    for f in frames:
        gray = cv2.imread(str(WORK / 'frames' / f['image']), 0)
        kp, desc = sift.detectAndCompute(gray, None)
        features.append((np.array([k.pt for k in kp], np.float32), desc))
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=48))
    edges = []
    pairs = [(i, j) for i in range(len(frames)) for j in range(i+1, len(frames))
             if j-i <= 5 or j-i in (8, 12, 16, 24, 32, 48, 64)]
    for count, (i, j) in enumerate(pairs):
        a, da = features[i]; b, db = features[j]
        if da is None or db is None:
            continue
        matches = matcher.knnMatch(da, db, k=2)
        good = [m for m, other in matches if m.distance < .70*other.distance]
        # Unique destination features avoid many-to-one tile matches.
        good = sorted(good, key=lambda m: m.distance)
        used = set(); unique = []
        for m in good:
            if m.trainIdx not in used:
                unique.append(m); used.add(m.trainIdx)
        if len(unique) < 30:
            continue
        uv = np.array([a[m.queryIdx] for m in unique]); xy = np.array([b[m.trainIdx] for m in unique])
        H, mask = cv2.findHomography(uv, xy, cv2.USAC_MAGSAC, 2.5, maxIters=4000, confidence=.999)
        if H is None:
            continue
        mask = mask.ravel().astype(bool); uv = uv[mask]; xy = xy[mask]
        if len(uv) < 30 or mask.mean() < .35:
            continue
        areas = [cv2.contourArea(cv2.convexHull(v.astype(np.float32)))/(1280*720) for v in (uv, xy)]
        if min(areas) < .10:
            continue
        # Spread representative inliers spatially; don't overweight one feature patch.
        cells = {}; order = np.argsort(np.linalg.norm(project(H, uv)-xy, axis=1))
        for q in order:
            cell = tuple((uv[q]/[160, 90]).astype(int))
            if cell not in cells:
                cells[cell] = int(q)
        ids = list(cells.values())[:60]
        edges.append(dict(i=i, j=j, H=H.tolist(), inliers=len(uv), ratio=float(mask.mean()),
                          area=areas, uv=uv[ids].tolist(), xy=xy[ids].tolist()))
        if count % 100 == 0:
            print(f'Matched {count}/{len(pairs)} pairs; {len(edges)} accepted', flush=True)
    write_json(cache, dict(images=[f['image'] for f in frames],edges=edges, parameters=dict(ratio=.70, ransac_px=2.5, min_inliers=30, min_area=.10)))
    return edges


def flow_edges(frames, directory, edges):
    """Forward/backward checked LK links across adjacent feature-match gaps."""
    cache=directory/'flow_edges.json'
    if cache.exists():
        saved=read_json(cache)
        if saved.get('images') != [f['image'] for f in frames]:
            raise ValueError('Cached flow has a different frame scope; choose a new output name')
        return saved['edges']
    found=[];existing={(e['i'],e['j']) for e in edges}
    for i in range(len(frames)-1):
        if (i,i+1) in existing:continue
        images=[cv2.resize(cv2.imread(str(WORK/'frames'/f['image']),0),(640,360)) for f in frames[i:i+2]]
        a=cv2.goodFeaturesToTrack(images[0],1000,.01,8)
        if a is None:continue
        options=dict(winSize=(31,31),maxLevel=5,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.01))
        b,status,_=cv2.calcOpticalFlowPyrLK(images[0],images[1],a,None,**options)
        back,back_status,_=cv2.calcOpticalFlowPyrLK(images[1],images[0],b,None,**options)
        mask=(status.ravel()>0)&(back_status.ravel()>0)&(np.linalg.norm(a-back,axis=2).ravel()<1.)
        uv=a.reshape(-1,2)[mask]*2;xy=b.reshape(-1,2)[mask]*2
        if len(uv)<50:continue
        H,mask=cv2.findHomography(uv,xy,cv2.USAC_MAGSAC,2.5,maxIters=4000,confidence=.999)
        if H is None:continue
        mask=mask.ravel().astype(bool);uv=uv[mask];xy=xy[mask]
        areas=[cv2.contourArea(cv2.convexHull(v.astype(np.float32)))/(1280*720) for v in (uv,xy)]
        if len(uv)<50 or mask.mean()<.55 or min(areas)<.15:continue
        ids=np.linspace(0,len(uv)-1,min(60,len(uv))).astype(int)
        found.append(dict(i=i,j=i+1,H=H.tolist(),inliers=len(uv),ratio=float(mask.mean()),area=areas,
            uv=uv[ids].tolist(),xy=xy[ids].tolist(),method='LK forward-backward checked, then homography RANSAC'))
    write_json(cache,dict(images=[f['image'] for f in frames],edges=found));return found


def dense_motion_bridges(frames, edges):
    """Reuse measured 10 Hz increments only between selected ROI endpoints.

    Synthetic grid samples encode the measured composed transform, not new
    feature observations. They are used only across missing adjacent links.
    Any reset inside a bridge rejects the entire bridge.
    """
    path=WORK/'motion/motion/motion.jsonl'
    rows=[json.loads(line) for line in path.open()]
    by_source={r['source_frame']:k for k,r in enumerate(rows)}
    existing={(e['i'],e['j']) for e in edges};found=[]
    for i in range(len(frames)-1):
        if (i,i+1) in existing:continue
        start=by_source.get(frames[i]['source_frame']);end=by_source.get(frames[i+1]['source_frame'])
        if start is None or end is None:continue
        chain=rows[start+1:end+1]
        if not chain or any(not r['tracked'] for r in chain):continue
        H=np.eye(3)
        for r in chain:H=np.asarray(r['incremental_homography'])@H
        S=np.diag([2.,2.,1.]);H=S@H@np.linalg.inv(S);H/=H[2,2]
        uv=np.array([[x,y] for x in np.linspace(40,1240,9) for y in np.linspace(30,690,7)])
        xy=project(H,uv);keep=(xy[:,0]>0)&(xy[:,0]<1280)&(xy[:,1]>0)&(xy[:,1]<720)
        uv=uv[keep];xy=xy[keep]
        if len(uv)<8:continue
        found.append(dict(i=i,j=i+1,H=H.tolist(),inliers=min(r['inliers'] for r in chain),
            uv=uv.tolist(),xy=xy.tolist(),method='Composed measured 10 Hz homographies; grid samples are derived constraints',
            steps=len(chain),minimum_step_coverage=min(r['coverage'] for r in chain),
            minimum_step_inlier_ratio=min(r['inlier_ratio'] for r in chain)))
    return found


def optimize(initial, edges, controls, grid):
    indices = sorted(initial); slot = {v:k for k,v in enumerate(indices)}
    # Normalized image coordinates improve numerical conditioning.
    N = np.array([[1/640, 0, -1], [0, 1/640, -720/1280], [0, 0, 1.]])
    invN = np.linalg.inv(N)
    matrices = [initial[i] @ invN for i in indices]
    x0 = np.array([(H/H[2,2]).ravel()[:8] for H in matrices]).ravel()
    pairs = [(slot[e['i']],slot[e['j']],project(N,e['uv']),project(N,e['xy']))
             for e in edges if e['i'] in slot and e['j'] in slot]
    fits = [(slot[c['frame']], project(N, [[c['u'],c['v']]]), np.asarray(grid[c['point_id']])[:2])
            for c in controls if c['frame'] in slot and point_role(c['point_id'])=='fit']
    m = sum(2*len(u) for _,_,u,v in pairs)+2*len(fits)+len(x0)
    sparsity = lil_matrix((m, len(x0)), dtype=int); offset=0
    for i,j,u,v in pairs:
        size=2*len(u);sparsity[offset:offset+size,i*8:i*8+8]=1;sparsity[offset:offset+size,j*8:j*8+8]=1;offset+=size
    for i,u,v in fits:
        sparsity[offset:offset+2,i*8:i*8+8]=1;offset+=2
    sparsity[offset:,:]=__import__('scipy').sparse.eye(len(x0),format='csr')
    def unpack(x):
        return np.c_[x.reshape(-1,8),np.ones(len(indices))].reshape(-1,3,3)
    def residual(x):
        H=unpack(x)
        values=[(project(H[i],u)-project(H[j],v)).ravel() for i,j,u,v in pairs]
        values += [((project(H[i],u)[0]-v)*5).ravel() for i,u,v in fits]
        values.append((x-x0)*1e-4)
        return np.concatenate(values)
    result=least_squares(residual,x0,jac_sparsity=sparsity.tocsr(),loss='soft_l1',f_scale=.04,
                         max_nfev=160,ftol=1e-6,xtol=1e-7,gtol=1e-6,verbose=1)
    return {i:H@N for i,H in zip(indices,unpack(result.x))}, dict(success=bool(result.success),
        message=result.message,nfev=result.nfev,cost=result.cost)


def render_mosaic(frames, matrices, directory, checked):
    # Local meters, no geographic CRS. Output limited to a 12 x 12 m window.
    ppm=150; bounds=[-2.,10.,-2.,10.];size=1800
    world_to_png=np.array([[ppm,0,300],[0,-ppm,1500],[0,0,1.]])
    canvas=np.zeros((size,size,3),np.uint8);best=np.zeros((size,size),np.float32)
    yy,xx=np.mgrid[:720,:1280]
    weight=(np.maximum(0,1-((xx-640)/640)**2)*np.maximum(0,1-((yy-360)/360)**2)).astype(np.float32)
    footprints=[]
    for i,H in matrices.items():
        im=cv2.imread(str(WORK/'frames'/frames[i]['image']))
        corners=project(H,[[0,0],[1279,0],[1279,719],[0,719]])
        if not np.isfinite(corners).all() or np.max(abs(corners))>40:
            continue
        T=world_to_png@H
        w=cv2.warpPerspective(weight,T,(size,size))
        warped=cv2.warpPerspective(im,T,(size,size))
        take=w>best;canvas[take]=warped[take];best[take]=w[take]
        footprints.append(dict(ui_frame=frames[i]['sample_id']+1,image=frames[i]['image'],
            timestamp_s=frames[i]['timestamp_s'],ground_center_xy_m=project(H,[[640,360]])[0].tolist(),
            corners_xy_m=corners.tolist()))
    valid=(best>0).astype(np.uint8)*255
    cv2.imwrite(str(directory/'mosaic.png'),np.dstack([canvas,valid]))
    # A readable overview with axes. Unobserved pixels are deliberately blank.
    canvas[valid==0]=[37,30,22]
    for x in (0,4,8):
        for y in (0,4,8):
            u,v=np.round(project(world_to_png,[[x,y]])[0]).astype(int)
            cv2.circle(canvas,(u,v),9,(255,220,30),2)
            cv2.putText(canvas,f'({x},{y})',(u+12,v-12),0,.65,(255,235,90),2,cv2.LINE_AA)
    cv2.rectangle(canvas,(0,0),(1800,62),(37,30,22),-1)
    caption='EXPLORATORY PLANAR MAP' if checked else 'FAILED CONTROL CHECK - DIAGNOSTIC ONLY'
    cv2.putText(canvas,caption+' | unobserved areas blank',(22,40),0,.8,(245,240,230),2,cv2.LINE_AA)
    cv2.imwrite(str(directory/'map_overview.jpg'),canvas)
    write_json(directory/'map_coordinates.json',dict(bounds_xy_m=bounds,pixels_per_meter=ppm,
        world_xy_to_png=world_to_png.tolist(),geographic_crs=None,footprints=footprints,
        trajectory_semantics='Image-center intersections with fitted ground plane; not 3D camera centers'))
    return footprints


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first',type=int,default=365);parser.add_argument('--last',type=int,default=452)
    parser.add_argument('--name',default='high_quality_365_452');a=parser.parse_args()
    if a.first<1 or a.last<a.first:raise ValueError('Use an inclusive one-based frame range')
    directory=WORK/'map2d'/a.name;directory.mkdir(parents=True,exist_ok=True)
    manifest=read_json(WORK/'frames/manifest.json');frames=manifest['frames'][a.first-1:a.last]
    marks_path=WORK/'label_assessment_20261106/submitted_marker_annotations.json'
    marks=read_json(marks_path); names={f['image']:i for i,f in enumerate(frames)}
    grid={p['id']:p['xyz_m'] for p in read_json(ROOT/'experiments/grid_20261105/project.json')['points']}
    controls=[dict(g,frame=names[r['image']],image=r['image'],role=point_role(g['point_id']))
              for r in marks['images'] if r['image'] in names for g in r['gcps']]
    write_json(directory/'inputs.json',dict(first_ui_frame=a.first,last_ui_frame=a.last,
        first_time_s=frames[0]['timestamp_s'],last_time_s=frames[-1]['timestamp_s'],
        manifest_sha256=sha256(WORK/'frames/manifest.json'),controls_sha256=sha256(marks_path),
        fit_ids=FIT_IDS,check_ids=sorted(set(grid)-set(FIT_IDS)),controls=controls,
        method='SIFT planar image graph, global homography optimization; offline, not neural navigation'))
    start=time.perf_counter();cv2.setNumThreads(2);cv2.setRNGSeed(7)
    edges=match_images(frames,directory)
    edges += flow_edges(frames,directory,edges)
    bridges=dense_motion_bridges(frames,edges)
    write_json(directory/'dense_bridges.json',dict(edges=bridges,source_sha256=sha256(WORK/'motion/motion/motion.jsonl'),
        scope='Only increments after the first selected endpoint and through the next selected endpoint are composed. No earlier trajectory coordinates are used.'))
    edges += bridges
    initial=connect(len(frames),edges)
    fit=[c for c in controls if c['frame'] in initial and c['role']=='fit']
    source=np.array([project(initial[c['frame']],[[c['u'],c['v']]])[0] for c in fit])
    target=np.array([grid[c['point_id']][:2] for c in fit])
    if len(set(c['point_id'] for c in fit))<4:raise ValueError('Connected component lacks four distinct fit corners; cannot claim a grid map')
    metric,_=cv2.findHomography(source,target,0)
    if metric is None:raise ValueError('Metric anchor fit is degenerate')
    initial={i:metric@H for i,H in initial.items()}
    print(f'{len(edges)} graph edges, {len(initial)}/{len(frames)} connected views',flush=True)
    matrices,opt=optimize(initial,edges,controls,grid)
    errors=[]
    for c in controls:
        if c['frame'] not in matrices:continue
        predicted=project(matrices[c['frame']],[[c['u'],c['v']]])[0]
        errors.append(dict(image=c['image'],ui_frame=frames[c['frame']]['sample_id']+1,
            point_id=c['point_id'],role=c['role'],predicted_xy_m=predicted.tolist(),
            target_xy_m=grid[c['point_id']][:2],error_m=float(np.linalg.norm(predicted-grid[c['point_id']][:2]))))
    def stats(role):
        values=[e['error_m'] for e in errors if e['role']==role]
        return dict(observations=len(values),rmse_m=float(np.sqrt(np.mean(np.square(values)))),
                    median_m=float(np.median(values)),p95_m=float(np.percentile(values,95)),max_m=float(max(values))) if values else None
    # Produce diagnostic mosaic even on a failed check, label it explicitly.
    checks=stats('check');passed=checks is not None and checks['p95_m']<=.5 and opt['success']
    footprints=render_mosaic(frames,matrices,directory,passed)
    result=dict(status='EXPLORATORY_PLANAR_MAP' if passed else 'DIAGNOSTIC_MAP_CHECK_FAILED',
        elapsed_s=time.perf_counter()-start,selected_frames=len(frames),connected_frames=len(matrices),
        rendered_frames=len(footprints),edges=len(edges),fit=stats('fit'),check=checks,
        map_check_threshold_m=.5,check_passed=passed,optimization=opt,
        controls=errors,independent_camera_truth=False,gps_used=False,
        limitations=['Checks are unused grid markers, not independent camera trajectory truth.',
        'Flat-plane assumption distorts poles, benches, walls and nonplanar objects.',
        'Action camera intrinsics and stabilization are uncalibrated; local warp and seams remain.',
        'Marker identities follow pixel annotation export; recognition-label conflicts are preserved separately.',
        'This same-flight map is not a held-out navigation test.'])
    write_json(directory/'result.json',result)
    write_json(directory/'homographies.json',{frames[i]['image']:H.tolist() for i,H in matrices.items()})
    print(json.dumps({k:v for k,v in result.items() if k!='controls'},indent=2))


if __name__=='__main__':main()
