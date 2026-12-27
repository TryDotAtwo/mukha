"""Use frozen generated arrays. The empirical detector is not reconstructed."""
from io import BytesIO
import json
import sys
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np


def main(path):
    with ZipFile(path) as z:
        meta=json.loads(z.read('intrinsic-retina/intrinsic.json'))
        chem=json.loads(z.read('dark-gq/gq_clamp.json'))
        with np.load(BytesIO(z.read('intrinsic-retina/intrinsic.npz')),allow_pickle=False) as a:
            dark=a['before_l2_from_dark_mV'][:,0]
            source=a['before_receptors_from_dark_mV']
            trial=a['pulse_l2_from_dark_mV'][:,0]
            sham=a['control_l2_from_dark_mV'][:,0]
        with np.load(BytesIO(z.read('dark-gq/gq_clamp.npz')),allow_pickle=False) as a:
            starts=a['start']
            peaks=a['peak_pA']
    dt=meta['dt_ms']
    t=(np.arange(len(dark))+1)*dt
    tt=(np.arange(len(trial))+1)*dt
    teal,red,blue,grey,ink='#007970','#B14C27','#2B5392','#55677D','#18293D'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.2,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.labelcolor':ink,'text.color':ink,
                         'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':'#C1CCD4'})
    fig,ax=plt.subplots(2,2,figsize=(13.5,8.3))
    fig.subplots_adjust(top=.82,bottom=.14,left=.083,right=.975,wspace=.23,hspace=.52)
    fig.text(.04,.941,'Темновая активность в модели глаза мухи',size=21,weight='bold')
    fig.text(.04,.892,'Вверху слева напряжение удерживается на −70 мВ.    На остальных графиках напряжение меняется свободно.',color=grey)
    a,b,c,d=ax.flat
    for panel in ax.flat:
        panel.grid(axis='y',color='#E1E7EA',lw=.7)
        panel.set_axisbelow(True)
    a.set_title('Одна клетка при фиксации напряжения',weight='bold',loc='left')
    a.scatter(starts*chem['step_seconds'],peaks,s=7,color=blue,alpha=.6,edgecolor='none')
    a.set(ylabel='Пик тока по модулю, пА',xlabel='С начала темновой записи, с',xlim=(0,chem['seconds']),ylim=(0,None))
    a.text(.03,.89,f"{len(peaks)} превышения порога {chem['threshold_pa']} пА за {chem['seconds']} с",
        transform=a.transAxes,color=blue,bbox=dict(fc='white',ec='none',alpha=.9))
    b.set_title('Пять независимых рецепторов в темноте',weight='bold',loc='left')
    b.plot(t,source,lw=1.35)
    b.set(xlim=(0,t[-1]),xlabel='Время, мс',ylabel='Отклонение R1–6, мВ')
    c.set_title('Отклик L2 в той же темноте',weight='bold',loc='left')
    c.plot(t,dark,color=teal,lw=1.8)
    c.set(ylabel='Отклонение L2, мВ',xlabel='Время, мс',xlim=(0,t[-1]))
    d.set_title('Одинаковое состояние в момент разделения',weight='bold',loc='left')
    d.axvspan(0,meta['pulse_ticks']*dt,color='#F6DF9B',alpha=.55)
    d.plot(tt,trial,label='Вспышка',color=red,lw=2.2)
    d.plot(tt,sham,label='Темнота',color=teal,lw=2.0)
    d.set(xlim=(0,tt[-1]),ylabel='Отклонение L2, мВ',xlabel='После разделения, мс')
    d.legend(loc='lower left',frameon=False)
    fig.text(.045,.048,'Указаны модельные величины.   Число превышений зависит от способа регистрации.   Отбор событий в эксперименте воспроизведён частично.',
             color=grey,size=10.3)
    fig.savefig('visual.png',dpi=155,facecolor='white')


if __name__=='__main__':main(sys.argv[1])
