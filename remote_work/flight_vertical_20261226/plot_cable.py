"""Plot only the public numerical summaries, including inconclusive sections."""
from zipfile import ZipFile
import json,sys
import matplotlib.pyplot as plt
import numpy as np

with ZipFile(sys.argv[1]) as archive:
    def load(name):
        return json.loads(archive.read(name))
    power=load('vertical-power/power.json')['summaries']['25.0']
    sites=load('vertical-sites/sites.json')
    ports=load('vertical-ports/port.json')['cells']
    complete=load('vertical-completion/completed.json')['recomputed']
    sec=load('vertical-sections/sections.json')['cells']
    slab=load('vertical-slab/slab.json')['cells']
    runs=load('t5-complement/complement.json')['groups']
ports.update(complete)
if not all(c['compatible'] for c in ports.values()):raise ValueError('incomplete source reconstruction')
navy,blue,red,green,slate='#132D3E','#236B98','#C24C26','#087E73','#60748A'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#B9C7CE','axes.titleweight':'bold','axes.titlecolor':navy,
    'axes.labelcolor':navy,'xtick.color':slate,'ytick.color':slate,'text.color':navy,'axes.titlepad':10})
fig=plt.figure(figsize=(13,8.2))
axes=fig.subplots(2,2,gridspec_kw=dict(left=.09,right=.966,bottom=.147,top=.813,wspace=.31,hspace=.64))
fig.text(.065,.935,'T5    /    Local feedback and measured anatomy',fontsize=21,weight='bold')
fig.text(.065,.892,'MaleCNS v1     •     Four right T5c and two right T5d selected by the negative phase interaction at 25° per cycle, 1 Hz',fontsize=11)
names=['T5c_L','T5c_R','T5d_L','T5d_R']
a=axes[0,0]
x=np.arange(len(names))
a.axhline(0,color=slate,lw=.8)
for j,(k,c) in enumerate(zip(['Direct','Return','Cross term'],[blue,green,red])):
    a.bar(x+(j-1)*.238,[power[t]['avg_terms'][j]*1e3 for t in names],width=.224,label=k,color=c)
a.scatter(x,[power[t]['mean_gap']*1e3 for t in names],c=navy,marker='D',s=19,label='Sum',zorder=4)
a.set_xticks(x,[k.replace('_',' · ') for k in names])
a.set_ylim(top=1.1)
a.set_ylabel('Gap contribution  (µV / mV)')
a.set_title('A    Directional response in the full groups',loc='left')
a.legend(ncol=4,frameon=False,fontsize=8.5,loc='upper center',columnspacing=1.1)
keys=list(ports)
x=np.arange(len(keys))
a=axes[0,1]
for k,c,j in [('TM',blue,-.16),('LPi',green,.16)]:
    paths=np.array([sites['cells'][b]['path'][k]['distance_um'] for b in keys])
    a.vlines(x+j,paths[:,0],paths[:,2],color=c,alpha=.67,lw=1.5)
    a.scatter(x+j,paths[:,1],label=('Tm inputs' if k=='TM' else 'LPi inputs'),c=c,s=25)
a.set_ylabel('Path length  (µm)')
a.set_xticks(x,keys,fontsize=8.5)
a.set_title('B    Input to output sites, median and range',loc='left')
a.legend(ncol=2,frameon=False,fontsize=9,loc='upper center')
a.set_ylim(bottom=0,top=max(max(q['path']['TM']['distance_um']) for q in sites['cells'].values())*1.27)
a=axes[1,0]
for j,(label,d,c) in enumerate([('Point','recorded',blue),('Cable hypothesis','terminal',red)]):
    a.bar(x+(j-.5)*.37,[ports[b]['comparisons']['25.0'][d] for b in keys],width=.36,color=c,label=label)
a.axhline(0,lw=.8,color=slate)
a.set_xticks(x,keys,fontsize=8.5)
a.set_ylim(top=.065)
a.legend(frameon=False,ncol=2,loc='upper center',fontsize=9)
a.set_title('C    Gap with the recorded input held fixed',loc='left')
a.set_ylabel('Preferred − opposite  (mV / mV)')
a=axes[1,1]
a.axhline(1,color=slate,lw=1.2,linestyle='--')
for j,b in enumerate(keys):
    q=slab[b]
    if q['through_clipped']:
        a.text(j,.46,'Clipped',ha='center',fontsize=8,color=slate)
        continue
    lo,hi=q['lower_over_swc'],q['upper_over_swc']
    a.plot([j,j],[lo,hi],color=red if hi<1 else green,lw=2.5,marker='_',ms=10)
a.set_ylim(bottom=-.092)
a.set_xlim(-.5,len(keys)-.5)
a.set_xticks(x,keys,fontsize=8.5)
a.set_title('D    Bounds from the 8 nm segmentation',loc='left')
a.set_ylabel('Voxel conductance / SWC estimate')
for a in axes.ravel():
    a.grid(axis='y',alpha=.18)
    a.set_axisbelow(True)
fig.text(.068,.061,'B–D show a targeted diagnostic sample. The cable uses coarse radii and passive assumptions. The dashed line denotes the local 1D estimate.',fontsize=10)
fig.text(.068,.033,'Janelia FlyEM Male CNS v1, CC BY 4.0    •    Adapted Eyemap Archive by Arthur Zhao / Reiser Lab, CC BY-SA 4.0    •    Generated model responses',color=slate,fontsize=9)
fig.savefig('visual.png',dpi=160,facecolor='white')
plt.close(fig)

fig,axes=plt.subplots(1,2,figsize=(12.2,5.6))
fig.subplots_adjust(left=.078,right=.967,top=.748,bottom=.215,wspace=.28)
fig.text(.062,.899,'Somatic recordings    /    Complementary phase test',fontsize=19,weight='bold')
fig.text(.062,.838,'T5 cells    •    9 positions, 5 records    /    13 positions, 6 records    •    each recording covers both step durations',fontsize=10.5)
for a in axes:
    a.set_xticks([1,2,3])
    a.set_xlabel('Complete drift cycle')
    a.grid(axis='y',alpha=.18)
for n,step,c in [(9,40,blue),(9,160,red),(13,40,green),(13,160,'#8B60A6')]:
    q=runs[f'{n}pos-{step}ms-25lag-3cycles']
    axes[0].plot([1,2,3],q['mean_by_cycle'],marker='o',color=c,lw=1.7,label=f'{n} positions, {step} ms')
    axes[1].plot([1,2,3],q['rms_median_by_cycle'],marker='o',color=c,lw=1.7)
    axes[1].axhline(q['pre_rms_median'],color=c,lw=1,ls=':')
axes[0].axhline(0,ls='--',color=navy,lw=.9)
axes[0].legend(ncol=2,fontsize=8.3,frameon=False,loc='upper left')
axes[0].set_ylim(-.12,2.54)
axes[0].set_ylabel('Mean signed gap  (source voltage units)')
axes[1].set_ylabel('Median RMS gap  (source voltage units)')
axes[0].set_title('A    Direction gap after phase averaging',loc='left')
axes[1].set_title('B    Waveform gap and prestimulus scale',loc='left')
fig.text(.062,.079,'Dashed line = exact linear prediction. Dotted lines = prestimulus RMS. Repeated cycles are not independent experimental units.',fontsize=9.4)
fig.text(.062,.038,'Derived from Gruntman, Romani & Reiser (2019), eLife 50706. Measured responses only, 25 ms analysis offset. No recovered fly IDs.',color=slate,fontsize=9)
fig.savefig('response.png',dpi=160,facecolor='white')
