"""Keep the nerve conflict visible on a common scale."""
import json
import sys
from io import BytesIO
from zipfile import ZipFile
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

with ZipFile(sys.argv[1]) as z:
    info = json.loads(z.read('foreleg-nerve/nerve.json'))
    orig = np.load(BytesIO(z.read('foreleg-coverage/foreleg.npz')),allow_pickle=False)
    filt = np.load(BytesIO(z.read('foreleg-nerve/nerve.npz')),allow_pickle=False)

ink, grey, cold, warm = '#182f43', '#526779', '#047876', '#b54729'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':grey,'axes.titlecolor':ink,
    'xtick.color':grey,'ytick.color':grey,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True})
fig, ax = plt.subplots(2,2,figsize=(11.2,7.8),sharex=True,sharey='row')
fig.subplots_adjust(left=.127,right=.95,top=.75,bottom=.17,wspace=.125,hspace=.17)
fig.text(.044,.93,'The reversal depends on two disputed muscle assignments',fontsize=17,weight='bold')
fig.text(.044,.881,'Archived spikes    /    Mirrored forelegs    /    Same 350 ms of mechanics    /    No learning',fontsize=11)
styles=[(warm,'Group label only','-'),(cold,'Group and exit nerve','-'),(grey,'Exit nerve, opposite schedule','--')]
fig.legend(handles=[Line2D([],[],lw=2.3,ls=ls,color=c,label=t) for c,t,ls in styles],loc='upper left',
           ncol=3,frameon=False,bbox_to_anchor=(.03,.85))
for j,(pose,other,angle) in enumerate([('minus','plus','−12°'),('plus','minus','+12°')]):
    a,b = ax[:,j]
    a.set_title('Initial pitch    '+angle,loc='left',weight='bold')
    records=[orig[pose+'_group_craft'],filt[pose+'_'+pose+'_intact_craft'],filt[pose+'_'+other+'_intact_craft']]
    for i,(record,(col,title,ls)) in enumerate(zip(records,styles)):
        t=record[:,0]*5
        a.step(t,record[:,1],color=col,where='pre',lw=4 if i==0 else 1.85,ls=ls)
        b.plot(t,np.degrees(abs(record[:,2]))-abs(info['cases'][pose+'_'+pose+'_intact']['pose_deg']),color=col,lw=4 if i==0 else 1.85,ls=ls)
    for x in (a,b):
        x.set_xlim(0,t[-1])
        x.axhline(0,c=grey,lw=.8)
        x.tick_params(length=0,pad=6)
        x.grid(axis='y',color='#e0e8ec',lw=.8)
    b.set_xlabel('Elapsed time (ms)',labelpad=6)
ax[0,0].set_ylabel('Applied pitch',labelpad=13)
ax[1,0].set_ylabel('Absolute error Δ\nfrom start (°)',labelpad=13)
fig.text(.04,.061,'The applied signal includes passive drift. Lower panels show change from the initial absolute angle.',color=grey)
fig.text(.04,.029,'Matched traces overlap at −12°. The +12° improvement disappears when the two disputed units are excluded.',color=grey)
fig.savefig('visual.png',dpi=175)
