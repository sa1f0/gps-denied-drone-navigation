"""Draw docs/images/results.png. The numbers are typed in from the tests named in docs/results/pi_and_real_flight.md."""
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
INK,SOFT,GRID='#191919','#666666','#e4e4e4';SIM,REC,PI,PUB='#00b894','#257de0','#f47230','#9a9a9a'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'text.color':INK,'axes.labelcolor':SOFT,'xtick.color':SOFT,'ytick.color':INK,'axes.edgecolor':GRID})
f,ax=plt.subplots(3,2,figsize=(15.5,14.5));f.subplots_adjust(left=.155,right=.985,top=.875,bottom=.075,hspace=.45,wspace=.5)
def base(a,title,sub,axis='x'):
    x=-.36 if axis=='x' else -.09;a.text(x,1.105,title,transform=a.transAxes,fontsize=13,fontweight='bold');a.text(x,1.04,sub,transform=a.transAxes,color=SOFT,fontsize=9.8)
    for s in('top','right','left'):a.spines[s].set_visible(False)
    a.grid(axis=axis,color=GRID,lw=.8);a.set_axisbelow(True);a.tick_params(length=0)
def spans(a,rows,color,title,sub):
    base(a,title,sub)
    for i,(n,lo,hi) in enumerate(rows):
        a.plot([lo,hi],[i,i],color=color,lw=2,solid_capstyle='round');a.plot([lo],[i],'o',ms=9,color=color,mec='white',mew=1.5);a.plot([hi],[i],'o',ms=9,mfc='white',mec=color,mew=2)
        a.text(hi+.022,i,f'{lo:.2f} to {hi:.2f} m',va='center',fontsize=9.8,color=SOFT,bbox=dict(fc='white',ec='none',pad=1.5),zorder=5)
    a.axvline(.5,color='#ec4647',lw=1.3,ls=(0,(4,3)),zorder=1);a.text(.505,-.72,'0.5 m limit',color=SOFT,fontsize=9.3,va='center')
    a.set_yticks(range(len(rows)),[r[0] for r in rows]);a.set_ylim(len(rows)-.4,-1.05);a.set_xlim(0,1.0);a.set_xlabel('metres')
spans(ax[0,0],[('Hold 60 s, optical flow',.036,.156),('Hold 60 s, flow + map',.07,.10),('40 m route, optical flow',.15,.75),('40 m route, flow + map',.06,.12),('40 m route, own map',.19,.36)],SIM,'Position error in simulation','Largest error of each flight. Full dot: best flight, open dot: worst flight')
spans(ax[0,1],[('Optical flow, over 8 m*',.15,.29),('Place on old map, one photo',.07,.10),('Place on old map, 4 s of photos',.10,.38),('Live map, each piece**',.07,.15),('Map of the courtyard, marks***',.09,.16)],REC,'Position error on recorded real flights','Full dot: typical error, open dot: 95% of cases are better than this')
b=ax[1,0];base(b,'Finding the right satellite photo out of 951','University-1652 test photos of new buildings, right first time')
N=[('ResNet-50 (first version)',8.9),('MobileNetV4 Medium',74.2),('MobileNetV4 Small',78.8),('HGNetV2-B0',84.5),('RepViT',85.2),('HGNetV2-B1',85.6)]
b.barh(range(6),[x[1] for x in N],height=.55,color=PUB)
for i,x in enumerate(N):b.text(x[1]+1,i,f'{x[1]:.1f}%',va='center',fontsize=9.8)
b.set_yticks(range(6),[x[0] for x in N]);b.set_ylim(5.6,-.6);b.set_xlim(0,100);b.set_xlabel('% right')
c=ax[1,1];base(c,'Place found on a 12-day-old map, out of 40 moments','Recorded real flight, rough position given. None of the places found was wrong')
G=[('West side, one photo',33,31),('West side, 4 s of photos',34,32),('East side, one photo',1,0),('East side, 4 s of photos',9,0)]
for i,(n,p,q) in enumerate(G):
    for d,v,col in((-.19,p,REC),(.19,q,'#a9cbf3')):c.barh(i+d,v,height=.34,color=col);c.text(v+.5,i+d,str(v),va='center',fontsize=9.8)
c.set_yticks(range(4),[g[0] for g in G]);c.set_ylim(3.6,-.6);c.set_xlim(0,40);c.set_xlabel('moments found')
c.legend([plt.Rectangle((0,0),1,1,color=REC),plt.Rectangle((0,0),1,1,color='#a9cbf3')],['Heading right within about 5°','Heading as the Pixhawk gave it'],loc='lower right',frameon=False,fontsize=9.8)
d=ax[2,0];base(d,'Time on the Raspberry Pi 5','Middle value, one job at a time. The first version of matching took 8,050 ms')
P=[('Network, Small',26),('Network, HGNetV2-B0',37),('Optical flow, one photo',38),('Live map, one photo',71),('Network, ResNet-50',226),('Place on old map, one photo',447),('Network + 5 map pieces',680)]
d.barh(range(7),[x[1] for x in P],height=.55,color=PI)
for i,x in enumerate(P):d.text(x[1]+8,i,f'{x[1]} ms',va='center',fontsize=9.8)
d.set_yticks(range(7),[x[0] for x in P]);d.set_ylim(6.6,-.6);d.set_xlim(0,780);d.set_xlabel('milliseconds')
e=ax[2,1];base(e,'Our height sensor fails above about 1 m','Recorded real flight, share of photos with a height reading, by true height','y')
H=[('0–0.6',100),('0.6–0.8',95),('0.8–1.0',85),('1.0–1.2',70),('1.2–1.4',43),('1.4–1.6',36),('1.6–1.8',9),('1.8+',9)]
e.bar(range(8),[x[1] for x in H],width=.6,color=REC)
for i,x in enumerate(H):e.text(i,x[1]+1.5,f'{x[1]}%',ha='center',fontsize=9.8)
e.set_xticks(range(8),[x[0] for x in H],color=SOFT);e.set_ylim(0,110);e.set_yticks([0,50,100],['0','50','100%'],color=SOFT);e.set_xlabel('true height in metres')
f.text(.017,.968,'What the X500 navigation can do so far',fontsize=19,fontweight='bold',va='center')
x=.017
for col,t,w in((SIM,'Simulation',.085),(REC,'Recorded real flights, worked out afterwards',.265),(PI,'Measured on the Raspberry Pi',.18),(PUB,'Public test photos',.1)):
    f.text(x,.940,'■',color=col,fontsize=13,va='center');f.text(x+.014,.940,t,fontsize=10.8,va='center',color=SOFT);x+=w+.025
f.text(.017,.008,'* Given the true height and heading, flying 0.65 to 3.1 m high. Errors are sideways, not in height.   ** After fitting its size and direction to the known positions.   *** Full dot: RMS error, open dot: largest.\nThe drone has not yet flown by camera alone.',fontsize=9.6,color=SOFT)
f.savefig('docs/images/results.png',dpi=110,facecolor='white')
