"""Render the exact observed optical and neural contrasts from the archive."""
import json
import sys
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import matplotlib.pyplot as plt

with ZipFile(sys.argv[1]) as z:
    trial=json.loads(z.read('continuous-photons/cockpit.json'))
    freq=json.loads(z.read('vertical-frequency/frequency.json'))
    with np.load(BytesIO(z.read('continuous-photons/channel.npz')),allow_pickle=False) as p:
        curves={k:p['plus_'+k+'_VS']-p['minus_'+k+'_VS']
                for k in ('intact','held_T4','held_T5','held_both')}
    with np.load(BytesIO(z.read('continuous-photons/cockpit.npz')),allow_pickle=False) as p:
        peak={k:np.amax(abs(p['delta_'+k][:,:2]),axis=1) for k in ('R','Mi1','T4','T5','VS')}
        eyes=[p[x+'_eyes'][0] for x in ('minus','plus')]

navy='#182F42'
blue='#1D6795'
red='#BB4E2E'
green='#0B8076'
muted='#677887'
gold='#9F7A1F'
plt.rcParams.update({'font.size':10,'text.color':navy,'axes.labelcolor':navy,'axes.spines.right':False,
    'axes.spines.top':False,'xtick.color':muted,'ytick.color':muted,'axes.edgecolor':'#ADB7C0',
    'axes.titleweight':'bold','axes.titlecolor':navy,'axes.titlepad':11})
def field(ax):
    ax.grid(axis='y',alpha=.18)
    ax.set_axisbelow(True)
def finish(fig,name):
    fig.savefig(name,dpi=160,facecolor='white')
    plt.close(fig)
fig=plt.figure(figsize=(12,8))
fig.text(.075,.937,'MaleCNS    /    From light to vertical motion cells',fontsize=21,weight='bold')
fig.text(.075,.897,'Two physical pitch starts at −12° and +12°     •     3,012 registered receptors     •     two 20 ms exposures',fontsize=11)
axes=fig.subplots(2,2,gridspec_kw=dict(left=.083,right=.963,top=.81,bottom=.141,hspace=.65,wspace=.29))
a=axes[0,0]
frames=trial['census']['frames']
bins=sum(np.array(t['minus_only'])+np.array(t['plus_only']) for t in frames)
counts=[int(bins[i,i]) for i in (3,1,2)]+[int(bins.sum()-np.trace(bins))]
bars=a.barh(['Attitude','Window','Other gauges','Changed region'],counts,color=[blue,green,gold,muted],height=.58)
a.invert_yaxis()
a.bar_label(bars,padding=5)
a.margins(x=.18)
a.set_title('Which incident photons changed?',loc='left')
a.set_xlabel('Absorptions gained or lost, both exposures')
a=axes[0,1]
t=np.arange(trial['ticks'])*trial['dt_ms']
for (k,series),color in zip(peak.items(),[navy,green,blue,gold,red]):
    a.plot(t,np.where(series>0,series,np.nan),label=k,color=color,lw=2)
a.set_yscale('log')
a.set_ylim(top=10)
a.set_xlabel('Neural tick time  (ms)')
a.set_ylabel('Peak absolute difference  (mV)')
a.set_title('Signal by population',loc='left')
a.legend(ncol=2,frameon=False,loc='upper left',fontsize=9)
field(a)
a=axes[1,0]
for (k,v),name,col in zip(curves.items(),['Intact','T4 held','T5 held','Both held'],[navy,blue,red,green]):
    a.plot(t,1e6*np.linalg.norm(v,axis=1),lw=2,label=name,color=col)
a.set_title('Vertical system  /  18 cells',loc='left')
a.set_xlabel('Neural tick time  (ms)')
a.set_ylabel('Norm of voltage difference  (nV)')
a.legend(frameon=False,loc='upper left',fontsize=9)
field(a)
a=axes[1,1]
names=['T5c_L','T5c_R','T5d_L','T5d_R']
x=np.arange(len(names))
a.axhline(0,color=muted,lw=.9)
for shift,tag,label,color in [(-.18,'intact','Intact',navy),(.18,'held_AXON','LPi return held',green)]:
    r=freq['variants'][tag]['gratings']['25.0']
    a.bar(x+shift,[r[k]['mean_gap']*1e3 for k in names],width=.33,color=color,label=label)
a.set_xticks(x,[k.replace('_',' · ') for k in names])
a.set_ylabel('Mean amplitude gap  (µV / mV)')
a.set_title('Independent grating  /  25° at 1 Hz',loc='left')
a.legend(frameon=False,ncol=2,fontsize=9,loc='lower right')
field(a)
fig.text(.075,.054,'The pitch trial elicited no motor spikes. The grating probes a linearized receptor boundary, with c assigned up and d down.',fontsize=10)
fig.text(.075,.028,'Holds remove phasic release on specified outputs only. The optical flux, membrane gains and synaptic strengths remain conditional.',color=muted,fontsize=9.5)
finish(fig,'visual.png')

fig=plt.figure(figsize=(12,7.4))
fig.text(.065,.94,'The first cockpit view    /    two pitch starts',fontsize=20,weight='bold')
fig.text(.065,.893,'Orientation reference from the eye centres. The pilot receives discrete molecular absorptions along individual column rays.',fontsize=10.5)
axes=fig.subplots(2,2,gridspec_kw=dict(left=.06,right=.94,top=.802,bottom=.111,hspace=.26,wspace=.08))
for i,(arm,images) in enumerate(zip(('minus','plus'),eyes)):
    for j,im in enumerate(images):
        a=axes[i,j]
        a.imshow(np.clip(im,0,1)**(1/2.2),interpolation='nearest',aspect='equal')
        a.set_axis_off()
        a.set_title(('−12°' if i==0 else '+12°')+'   /   '+('Left' if j==0 else 'Right')+' eye',loc='left',fontsize=11,pad=5)
fig.text(.065,.033,'Display gamma 2.2 for these panoramas only. Neither the rendered panorama nor any instrument value enters the molecular transducer.',fontsize=9.5,color=muted)
finish(fig,'response.png')
