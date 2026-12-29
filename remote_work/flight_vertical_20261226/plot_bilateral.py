"""Mechanical response to a replay and its explicit counterfactual."""
import json
import sys
from io import BytesIO
from zipfile import ZipFile
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

with ZipFile(sys.argv[1]) as z:
    data = np.load(BytesIO(z.read('mirrored-foreleg/muscle.npz')), allow_pickle=False)

ink, grey, cold, warm = '#182f43', '#526779', '#047876', '#b54729'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':grey,'axes.titlecolor':ink,
    'xtick.color':grey,'ytick.color':grey,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True})
fig, axs = plt.subplots(3,2, figsize=(11,9.6), sharex=True, sharey='row')
fig.subplots_adjust(left=.14, right=.946, top=.799, bottom=.133, wspace=.12, hspace=.165)
fig.text(.044,.935,'The stick can move both ways. The recorded drive is one-sided.',fontsize=16,weight='bold')
fig.text(.044,.89,'Mirrored foreleg     /     Mechanical replay over 350 ms     /     Changes from silent at the same pose',fontsize=11)
keys = [('recorded',cold,'Recorded drive to the extensor'), ('other_muscle',warm,'Same drive rerouted to the flexor (control)')]
fig.legend(handles=[Line2D([],[],c=c,lw=2.4,label=label) for _,c,label in keys],ncol=2,
           loc='upper left',frameon=False,bbox_to_anchor=(.032,.877))
for j, (key, angle) in enumerate([('minus','−12°'),('plus','+12°')]):
    pose = key+'_linked_'
    a,b,c = axs[:,j]
    a.set_title('Initial pitch    '+angle,loc='left',weight='bold')
    zero,off = data[pose+'silent_body'],data[pose+'silent_craft']
    for k,col,_ in keys:
        leg,craft = data[pose+k+'_body'],data[pose+k+'_craft']
        a.plot(leg[:,0]*.1,np.degrees(leg[:,3]-zero[:,3]),color=col,lw=1.9)
        t=craft[:,0]*5
        b.step(t,craft[:,1]-off[:,1],where='pre',color=col,lw=1.9)
        c.plot(t,np.degrees(abs(craft[:,2])-abs(off[:,2])),color=col,lw=2.2)
    for ax in (a,b,c):
        ax.set_xlim(0,t[-1])
        ax.axhline(0,c=grey,lw=.85)
        ax.tick_params(length=0,pad=6)
        ax.grid(axis='y',color='#dfe8ee',lw=.85)
    c.set_xlabel('Elapsed time (ms)',labelpad=6)
for ax, label in zip(axs[:,0],['Knee opening Δ (°)','Applied pitch Δ','Absolute error Δ (°)']):
    ax.set_ylabel(label,labelpad=13)
fig.text(.04,.049,'Negative error change means better alignment. Both effects disappeared when contact was removed.',color=grey)
fig.text(.04,.022,'The right leg uses reflected left-leg anatomy. No active neural feedback or learning was simulated in this replay.',color=grey)
fig.savefig('visual.png',dpi=175)
