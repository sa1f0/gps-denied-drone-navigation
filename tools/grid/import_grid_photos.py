"""Copy the nine labeled reference photos and detect tape centers for review."""
import argparse
from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import cv2
import numpy as np
from localnav.grid_validation import write_json,sha256


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--project-dir",type=Path,default=Path("experiments/grid_20261105"))
    a=parser.parse_args()
    out=a.project_dir/"references"
    if (a.project_dir/"references.json").exists():
        parser.error("Reference annotations already exist; preserve them before importing another capture")
    out.mkdir(parents=True,exist_ok=True)
    atlas=np.full((1150,1200,3),245,np.uint8)
    rows=[]
    for x in (0,4,8):
        for y in (0,4,8):
            source=next((a.directory/f"{x}{y}{e}" for e in (".jfif",".jpg",".jpeg",".png") if (a.directory/f"{x}{y}{e}").is_file()),None)
            if source is None: raise FileNotFoundError(f"Missing {x}{y} photo")
            target=out/source.name
            shutil.copy2(source,target)
            image=cv2.imread(str(source));h,w=image.shape[:2]
            hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
            mask=cv2.inRange(hsv,np.array([35,110,45]),np.array([140,255,255]))
            mask|=cv2.inRange(hsv,np.array([0,125,45]),np.array([12,255,255]))
            mask|=cv2.inRange(hsv,np.array([167,125,45]),np.array([180,255,255]))
            n, labels, stats, centers=cv2.connectedComponentsWithStats(mask)
            valid=[i for i in range(1,n) if stats[i,cv2.CC_STAT_AREA]>.0003*w*h]
            if not valid: raise ValueError(f"Could not find tape in {source.name}; mark it manually")
            i=max(valid,key=lambda j:stats[j,cv2.CC_STAT_AREA])
            center=centers[i]
            # The centroid is an annotation suggestion, never a camera position.
            rows.append(dict(id=f"p{x}{y}",image=f"references/{source.name}",session_id="reference_photos_20261105",
                coarse_point_id=f"p{x}{y}",anchor_uv=center.tolist(),anchor_reviewed=False,
                anchor_note="Automatic saturated-tape centroid; inspect against the intended physical marker center",
                gcps=[],sha256_original=sha256(source)))
            cv2.drawMarker(image,tuple(center.astype(int)),(0,0,255),cv2.MARKER_CROSS,max(30,w//30),4)
            s=min(375/w,305/h); thumb=cv2.resize(image,(round(w*s),round(h*s)))
            left=(x//4)*400+(400-thumb.shape[1])//2
            top=((8-y)//4)*365+43
            atlas[top:top+thumb.shape[0],left:left+thumb.shape[1]]=thumb
            cv2.putText(atlas,f"({x},{y})  reference photo",((x//4)*400+20,top-13),cv2.FONT_HERSHEY_SIMPLEX,.58,(30,30,30),1,cv2.LINE_AA)
    cv2.putText(atlas,"Independent photo atlas at known marker labels. Not an orthomosaic.",(25,1120),cv2.FONT_HERSHEY_SIMPLEX,.65,(25,25,25),1,cv2.LINE_AA)
    write_json(a.project_dir/"references.json",dict(role="reference",session_id="reference_photos_20261105",camera=None,
        coordinate_semantics="Names label ground tape markers, not camera centers. Photos are disconnected local patches.",images=rows))
    audit=Path("output/grid_20261105/audit");audit.mkdir(parents=True,exist_ok=True)
    cv2.imwrite(str(audit/"reference_atlas.jpg"),atlas)
    print(f"Imported {len(rows)} photos. Their reference points are coarse labels until local ground geometry is measured.")


if __name__=="__main__":main()
