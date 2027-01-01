"""Export a 16:9 figure from measured policy-comparison results."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/training/policy_comparison_20261122'
rows=list(csv.DictReader((OUT/'conservative_policy_by_k.csv').open(newline='')))
k=[int(r['top_k']) for r in rows]
matches=[int(r['marker_agreement']) for r in rows]
assert len(rows)==9 and all(int(r['audited_frames'])==29 for r in rows)
assert all(int(r['marker_disagreement'])==0 for r in rows)
assert all(int(r['old_accepted'])==0 for r in rows)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':15,'svg.fonttype':'none','pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(12.8,7.2))
fig.subplots_adjust(left=.105,right=.965,bottom=.21,top=.78)
ax.plot(k,[0]*9,'o--',lw=2,color='#929AA1',ms=5,label='Original verification')
ax.plot(k,matches,'o-',lw=3,color='#205A7A',ms=7,label='Enhanced geometric verification')
ax.set(xlim=(.7,9.3),ylim=(-1,30),xticks=k,yticks=[0,5,10,15,20,25,29])
ax.set_xlabel('Maximum AI candidate rank checked',labelpad=12,fontsize=16)
ax.set_ylabel('Accepted reference matches (out of 29)',labelpad=12,fontsize=16)
ax.tick_params(labelsize=14)
ax.spines[['top','right']].set_visible(False)
ax.spines[['left','bottom']].set_color('#77818A')
ax.grid(axis='y',color='#E4E7E9',lw=.8)
ax.legend(loc='upper left',frameon=False,fontsize=14)
ax.annotate('2/29',(1,2),xytext=(0,12),textcoords='offset points',ha='center',fontsize=15,color='#205A7A')
ax.annotate('Top 5: 15/29',(5,15),xytext=(4.1,21),fontsize=17,weight='bold',color='#205A7A',
            arrowprops=dict(arrowstyle='-',color='#205A7A',lw=1.2))
ax.annotate('16/29',(9,16),xytext=(-8,14),textcoords='offset points',ha='right',fontsize=15,color='#205A7A')
fig.text(.105,.93,'Ranked geometric verification',fontsize=26,weight='bold',ha='left',color='#202830')
fig.text(.105,.865,'The matcher checks each AI candidate and keeps only geometrically plausible matches.',fontsize=15,ha='left',color='#47545E')
fig.text(.105,.075,'29 manually labelled frames from the same recording. CNN weights unchanged.',fontsize=12,color='#47545E')
fig.text(.105,.035,'Exploratory reference-ID agreement. This does not measure position accuracy in meters.',fontsize=12,color='#47545E')
for suffix in ['png','pdf','svg']:
    fig.savefig(OUT/f'verification_slide_plot.{suffix}',dpi=300,facecolor='white')
plt.close(fig)
print('Exported 3840 x 2160 PNG, PDF and SVG.')
