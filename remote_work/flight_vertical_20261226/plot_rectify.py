"""Two different observables, with distinct scales and direction conventions."""
import json,sys
from zipfile import ZipFile
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

with ZipFile(sys.argv[1]) as z:
    obs=json.loads(z.read('t5-static-pairs/static-pairs.json'))
    model=json.loads(z.read('vertical-rectification/rectification.json'))

ink,grey,teal,red='#13283b','#526779','#097673','#b74a31'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':grey,'axes.titlecolor':ink,
    'xtick.color':grey,'ytick.color':grey,'font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'font.family':'DejaVu Sans','axes.axisbelow':True})
fig,ax=plt.subplots(2,2,figsize=(11.5,7.8),sharey=True)
fig.subplots_adjust(left=.1,right=.97,top=.79,bottom=.17,wspace=.1,hspace=.4)
fig.text(.04,.93,'T5 voltage during motion falls short of the sum of flashes',weight='bold',fontsize=18)
fig.text(.04,.875,'Response to the moving pattern minus the summed responses to the same frames in isolation',fontsize=12)
handles=[Line2D([],[],color=c,marker=m,lw=2,label=k) for m,c,k in [('o',teal,'Preferred direction'),('s',red,'Opposite direction')]]
ax[0,1].legend(handles=handles,loc='lower right',bbox_to_anchor=(1.03,1.08),ncol=2,frameon=False)
for i,w in enumerate([9,13]):
    for j,ms in enumerate([40,160]):
        a=ax[i,j]
        d=obs['groups'][f'{w}pos-{ms}ms']
        x=np.arange(1,d['shared_frames']+1)
        a.axvspan(.6,1.4,color='#e4ecf3')
        a.axhline(0,c=grey,lw=.9)
        for k,c,m in [('pd',teal,'o'),('nd',red,'s')]:
            a.plot(x,d[k]['residual'],color=c,marker=m,linewidth=2,markersize=5)
        title='Cardinal' if i==0 else 'Diagonal'
        a.set(title=f"{title} • {ms} ms/step • {d['records']} recordings",xticks=x,xlim=(.6,x[-1]+.4))
        a.grid(axis='y',color='#dce5ea')
        if not j:a.set_ylabel('Mean voltage residual')
        if i:a.set_xlabel('Physical frame')
fig.text(.04,.07,'Shaded frame precedes motion. Only frames with complete static response tails are shown.',fontsize=10)
fig.text(.04,.035,'Gruntman, Romani & Reiser (2019)  •  Somatic recordings, deposited voltage units, paired starting phases, no latency correction.',color=grey,fontsize=9)
fig.savefig('visual.png',dpi=160)
plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(11.5,5.5),sharex=True)
fig.subplots_adjust(left=.11,right=.98,top=.72,bottom=.26,wspace=.28)
fig.text(.04,.90,'The modeled mean voltage favors the opposite direction',weight='bold',fontsize=18)
fig.text(.04,.84,'Quadratic coefficient of the preferred minus opposite response at the 18° fundamental',fontsize=12)
keys=['T5c_L','T5c_R','T5d_L','T5d_R']
for i,a in enumerate(axes):
    s=model['variants']
    y=np.arange(len(keys))
    for tag,c,m,label in [('intact',teal,'o','Intact circuit'),('held_AXON',red,'s','LPi return held tonic')]:
        f=s[tag]['stimuli'][i]
        x=np.array([f['rows'][k]['mean_gap'] for k in keys])*1e6
        a.scatter(x,y,color=c,marker=m,label=label,s=48,zorder=4)
    a.axvline(0,c=ink,lw=1.)
    a.set_yticks(y,[k.replace('_',' • ') for k in keys])
    a.set_ylim(len(y)-.5,-.5)
    a.set_title(f"{f['frequency_hz']:g} Hz")
    a.grid(axis='both',color='#dce5ea')
    a.set_xlabel('nV / mV² of receptor amplitude')
axes[1].legend(loc='lower right',bbox_to_anchor=(1.02,1.08),ncol=2,frameon=False)
fig.text(.04,.085,'Model calculation only  •  Group means over all rows of each subtype and side  •  No somatic or optical calibration',fontsize=10)
fig.text(.04,.035,'Small sine waves at the receptor voltage boundary differ from the finite rectangular stimulus and soma readout in the experiments.',color=grey,fontsize=9)
fig.savefig('response.png',dpi=160)
