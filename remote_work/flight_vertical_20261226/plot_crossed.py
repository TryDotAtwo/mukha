"""One shared scale for motor commands, independent scales for the two pitch errors."""
import json
import sys
from io import BytesIO
from zipfile import ZipFile
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

with ZipFile(sys.argv[1]) as z:
    stats = json.loads(z.read('crossed/crossed.json'))['physical']
    data = np.load(BytesIO(z.read('crossed/crossed.npz')), allow_pickle=False)

ink, grey, cold, warm = '#182f43', '#526779', '#047876', '#b54729'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':grey,'axes.titlecolor':ink,
    'xtick.color':grey,'ytick.color':grey,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True})
fig, axs = plt.subplots(2, 2, figsize=(11.4,7.7), sharex=True)
fig.subplots_adjust(left=.125, right=.945, top=.745, bottom=.17, wspace=.22, hspace=.2)
axs[0,1].sharey(axs[0,0])
fig.text(.045,.927,'Both spike trains move the pitch lever in one direction',fontsize=18,weight='bold')
fig.text(.045,.875,'The sign of the error change follows the initial pose. Timing affects the size of the change.',fontsize=12)
keys = [('minus', warm, 'Recorded at −12°'), ('plus', cold, 'Recorded at +12°')]
fig.legend(handles=[Line2D([],[],c=c,lw=2.3,label=label) for _,c,label in keys],
           ncol=2,loc='upper left',frameon=False,bbox_to_anchor=(.032,.858))
for j, pose in enumerate(['minus', 'plus']):
    base = data[pose+'_silent_vehicle']
    ax, bx = axs[:,j]
    ax.set_title(f"Initial pitch   {stats[pose+'_'+pose]['pose_deg']:+g}°",loc='left',weight='bold')
    for k,color,_ in keys:
        tag=pose+'_'+k
        trace=data[tag+'_vehicle']
        x=trace[:,0]
        delta=np.degrees(abs(trace[:,2])-abs(base[:,2]))*1000
        ax.step(x,trace[:,1]-base[:,1],where='pre',lw=1.9,c=color)
        bx.plot(x,delta,lw=2,c=color)
    for a in (ax,bx):
        a.set_xlim(0,x[-1])
        a.axhline(0,c=grey,lw=.9)
        a.tick_params(length=0,pad=6)
        a.grid(axis='y',color='#e3e9ee',lw=.8)
    bx.set_xlabel('Vehicle step')
axs[0,0].set_ylabel('Applied pitch Δ',labelpad=15)
axs[1,0].set_ylabel('Absolute error Δ\n(millidegrees)',labelpad=15)
fig.text(.045,.06,'Changes relative to motors off at the same pose. Positive error change means worse alignment.',color=grey)
fig.text(.045,.027,'The lower panels use different scales. Each train contains three measured spikes. No reinforcement or new induction.',color=grey)
fig.savefig('visual.png',dpi=170)
