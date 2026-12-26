"""Make a public plot from the measured release arrays, without simulations."""
from io import BytesIO
import json
import sys
from zipfile import ZipFile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

with ZipFile(sys.argv[1]) as pack:
    info=json.loads(pack.read('l1-offset/on_flash.json'))
    held=json.loads(pack.read('l1-continued/held.json'))
    recordings=json.loads(pack.read('retinal-range/range.json'))
    trace=np.load(BytesIO(pack.read('l1-offset/on_flash.npz')))
    other=np.load(BytesIO(pack.read('l1-continued/held.npz')))

dark='#007871'
lit='#C75919'
navy='#162F45'
muted='#466073'
grey='#D9E1E8'
plt.rcParams.update({'font.size':11,'text.color':navy,'axes.labelcolor':navy,
                     'ytick.color':muted,'xtick.color':muted,'axes.edgecolor':grey,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
fig=plt.figure(figsize=(14,8.6),facecolor='white')
fig.text(.06,.934,'Смена знака сохраняется при постоянном освещении',fontsize=22,weight='bold')
fig.text(.06,.886,'Полный MaleCNS   /   модель relay   /   два продолжения одного снимка   /   индукция выключена',
         color=muted,fontsize=12)
grid=fig.add_gridspec(2,2,width_ratios=[2.05,1],left=.074,right=.967,bottom=.145,top=.80,
                      hspace=.49,wspace=.21)
flash=info['flash']
dt=info['dt_ms']
for row,k in enumerate(('Mi1','Tm3')):
    ax=fig.add_subplot(grid[row,0])
    t=(trace['tick']-flash)*dt
    prefix=trace[k+'_mean_mv'][:flash]
    v=other[k+'_dark_mv']
    w=other[k+'_mean_mv']
    ax.axhline(0,color=grey,lw=1)
    ax.axvspan(t[0],0,facecolor='#FFF5DB')
    ax.axvline(0,color=muted,lw=1)
    ax.plot(t[:flash],prefix,color=navy,lw=1.8)
    ax.plot(t[flash:],w,color=lit,lw=1.9,linestyle='--',label='Свет оставлен')
    ax.plot(t[flash:],v,color=dark,lw=1.8,label='Свет выключен')
    ax.set_xlim(t[0],-t[0])
    ax.set_title(f'{k}    ·    {info["groups"][k]["bodies"]:,} клеток'.replace(',',' '),loc='left',pad=10)
    ax.set_ylabel('Среднее ΔV, мВ')
    if row:ax.set_xlabel('Время относительно выключения, мс')
    else:ax.legend(frameon=False,loc='lower right',ncol=2,bbox_to_anchor=(1.02,1.005),fontsize=10)
    if k=='Mi1':
        zoom=fig.add_subplot(grid[row,1])
        cutoff=held['first_point_difference'][0]-flash
        n=np.arange(cutoff)
        for data,color,style in ((w,lit,'--'),(v,dark,'-')):
            zoom.plot(n*dt,data[:cutoff],color=color,lw=2,linestyle=style)
        zero=held['groups'][k]['off_first_below']*dt
        zoom.set_title('Первый переход Mi1 через фон',loc='left',pad=10)
        zoom.set_ylabel('ΔV, мВ')
        zoom.axhline(0,color=grey,lw=1)
        zoom.plot([zero],[v[int(round(zero/dt))]],'o',color=navy,ms=6)
        zoom.annotate(f'Оба варианта\n{zero:.1f} мс'.replace('.',','),(zero,0),xytext=(5,1),
                      arrowprops=dict(arrowstyle='->',color=navy),fontsize=10)
        zoom.set_xlabel('Время от развилки, мс')
        zoom.set_xlim(0,cutoff*dt)
    else:
        b=fig.add_subplot(grid[row,1])
        b.set_title('Рецептор R1–R6  ·  размах ΔV',loc='left',pad=10)
        vals=recordings['observations']
        positions=np.arange(len(vals))
        peaks=[x['peak_to_peak'] for x in vals]
        b.bar(positions,peaks,color=navy,width=.65)
        for i,z in enumerate(peaks):
            b.text(i,z+1,f'{z:.1f}'.replace('.',','),ha='center',fontsize=10)
        value=recordings['model']['range_mv']
        b.axhline(value,color='#EC8E34',lw=2.6)
        b.set_ylim(0,max(peaks)*1.15)
        b.set_xticks(positions,[x['sheet'].split('Hz')[0] for x in vals])
        b.set_xlabel('Полоса стимула BG0, Гц')
        b.set_ylabel('Размах, мВ')
        b.text(.99,.89,'Один рецептор, 20 повторов',ha='right',fontsize=9,color=muted,transform=b.transAxes)
        b.text(.99,.78,'Линия — предел камеры 5,01 мВ',ha='right',fontsize=9,color=lit,transform=b.transAxes)
fig.text(.06,.042,'Слева и вверху справа показаны модельные напряжения. Внизу справа — отдельный опыт Juusola et al., eLife 26117, рис. 1B.',
         fontsize=10.4,color=muted)
fig.savefig('visual.png',dpi=160)
