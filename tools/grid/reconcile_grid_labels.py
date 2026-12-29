"""Apply the user's reference-label precedence without inventing metric truth.

Raw label files remain unchanged. A corrected intended ID does not establish
that the original clicked pixel was the physical surveyed marker center.
"""
from pathlib import Path
import sys
import shutil
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from localnav.grid_validation import read_json,write_json,sha256


def reconcile(labels,annotations):
    by_name={r['image']:r for r in labels['rows']};rows=[];corrected=[];unassigned=[]
    for record in annotations['images']:
        r=by_name[record['image']];ids=r.get('positive_reference_ids',[]);clicks=[]
        for old in record.get('gcps',[]):
            canonical=ids[0] if len(ids)==1 else old['point_id'] if old['point_id'] in ids else None
            click=dict(original_point_id=old['point_id'],intended_reference_id=canonical,u=old['u'],v=old['v'],
                metric_truth_eligible=False,identity_status='reference_choice_authoritative_pixel_identity_unverified',
                reason='Reference choices describe intended place; clicked-pixel physical identity requires separate review.')
            clicks.append(click)
            if canonical is not None and canonical!=old['point_id']:
                corrected.append(dict(ui_frame=r['sample_id']+1,image=r['image'],old_id=old['point_id'],intended_id=canonical))
            if not ids:unassigned.append(dict(ui_frame=r['sample_id']+1,image=r['image'],original_point_id=old['point_id']))
        rows.append(dict(sample_id=r['sample_id'],ui_frame=r['sample_id']+1,image=r['image'],
            intended_reference_ids=ids,pixel_clicks=clicks))
    active=[r for r in labels['rows'] if 364<=r['sample_id']<=451]
    counts=dict(reference_assigned=sum(bool(r.get('eligible')) and bool(r.get('positive_reference_ids')) for r in active),
        reviewed_without_reference_assignment=sum(bool(r.get('eligible')) and bool(r.get('negative')) for r in active),
        unreviewed_or_unsure=sum(not bool(r.get('eligible')) for r in active),selected_frames=len(active))
    return dict(role='reconciled_development_annotations',counts_selected_interval=counts,
        precedence='positive_reference_ids are the authoritative intended place labels',
        negative_semantics='No visible crosshair; user reports these flight frames are within the 8x8 area. No hard-negative interpretation.',
        metric_truth_eligible=False,corrected_intended_ids=corrected,clicks_without_reference_assignment=unassigned,
        rows=rows)


def main():
    project=ROOT/'experiments/grid_20261105';work=ROOT/'output/grid_20261105'
    destination=work/'revision_20261107';destination.mkdir(exist_ok=True)
    labels_path=project/'labels.json';annotation_path=Path.home()/'Downloads/query_marker_annotations.json'
    for name,source in [('reference_labels',labels_path),('original_pixel_annotations',annotation_path)]:
        target=destination/f'{name}_{sha256(source)[:12]}.json'
        if not target.exists():shutil.copy2(source,target)
    result=reconcile(read_json(labels_path),read_json(annotation_path))
    result['input_sha256']=dict(reference_labels=sha256(labels_path),pixel_annotations=sha256(annotation_path))
    result['created_utc']=datetime.now(timezone.utc).isoformat()
    write_json(destination/'reconciled_annotations.json',result)
    print({k:v for k,v in result.items() if k!='rows'})


if __name__=='__main__':main()
