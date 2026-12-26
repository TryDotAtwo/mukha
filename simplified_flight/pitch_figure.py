"""Plot recorded optical frames and synchronized responses. No model steps."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from .pitch_readout import observations


def srgb(x):
    # The simulation stores linear-light RGB in [0,1].
    return np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)


def collect():
    frames={}
    traces={}
    for meta,z in observations():
        condition=meta['condition']
        arm,meaning=condition.split('-unclear_')
        dt=meta['dt_s']*1000
        n=meta['ticks']
        poses=sorted([k for k in meta['episodes'] if k!='blind'],key=int)
        outcomes={}
        for j,k in enumerate(poses):
            if k not in frames: frames[k]=z[k+'_eyes'][0]
            control='blind' if j==0 else k+'_control'
            base=z[control+'_vehicle']
            craft=z[k+'_vehicle']
            if not np.array_equal(craft[:,0],base[:,0]): raise ValueError('different clocks')
            row=meta['episodes'][k]
            contrast=craft[:,1]-base[:,1]
            if max(abs(contrast))!=row['mechanics']['peak_applied_delta']:
                raise ValueError('wrong control or axis')
            # Command in vehicle row i is applied over that integration step.
            x=np.linspace(0,n*dt,len(contrast)+1)
            outcomes[k]=(x,contrast,row['motor'],row['vs_blind'])
        traces[arm,meaning]=dict(outcomes=outcomes,blind=meta['episodes']['blind']['motor'],
                                 first=meta['opposite']['earliest'],end=n*dt,dt=dt)
    return poses,frames,traces


def run(dest):
    labels,frames,traces=collect()
    colors=['#0c7898','#c95024']
    ink,muted='#102e43','#455d71'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,
        'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
        'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,'text.color':ink})
    fig=plt.figure(figsize=(15,11.2),facecolor='#f6f9fb')
    fig.text(.055,.946,'От изображения до команды рычага',fontsize=24,weight='bold')
    fig.text(.055,.912,'Модель MaleCNS   /   167 216 узлов   •   стенд тангажа   •   индукция выключена',fontsize=13,color=muted)
    for j,k in enumerate(labels):
        for eye in range(2):
            a=fig.add_axes([.055+j*.465+eye*.219,.72,.207,.139])
            a.imshow(srgb(frames[k][eye]),interpolation='nearest')
            a.set_axis_off()
            a.set_title(f'{int(k):+d}°   ·   '+('левый' if not eye else 'правый')+' глаз, 0 мс',
                        color=colors[j],size=11,pad=6)
    fig.text(.055,.68,'Когда меняются спайки и что доходит до ракеты',fontsize=16,weight='bold')
    fig.text(.055,.65,'Метки сверху — все спайки колена. Линии ниже — применённая команда минус контроль без зрительного контраста.',color=muted,fontsize=11)
    peak=max(np.max(abs(row[1])) for trace in traces.values() for row in trace['outcomes'].values())
    signs=[('inhibitory','тормозной'),('excitatory','возбуждающий')]
    for i,(arm,title) in enumerate([('sham','Фон'),('warm','Нагрев с 70 мс')]):
        for j,(meaning,sign) in enumerate(signs):
            x0=.089+j*.463
            y=.392-i*.263
            r=traces[arm,meaning]
            ms=r['dt']
            fig.text(x0,y+.197,title+'   /   '+sign+' знак неясных связей',size=12,weight='bold')
            a=fig.add_axes([x0,y+.104,.385,.075],facecolor='white')
            b=fig.add_axes([x0,y,.385,.096],facecolor='white')
            for ax in (a,b):
                ax.set_xlim(0,r['end'])
                ax.grid(axis='x',alpha=.25)
                ax.tick_params(length=0,labelsize=9)
            a.tick_params(labelbottom=False)
            for h,k in enumerate(labels):
                x,signal,spikes,details=r['outcomes'][k]
                times=[t*ms for t,cell in spikes]
                a.plot(times,[2-h]*len(times),'|',ms=12,markeredgewidth=2.4,color=colors[h])
                b.stairs(signal,x,baseline=None,color=colors[h],lw=1.6,linestyle='-' if h==0 else '--')
            a.plot([t*ms for t,cell in r['blind']],[0]*len(r['blind']),'|',ms=12,markeredgewidth=2.4,color=muted)
            a.set_ylim(-.58,2.58)
            a.set_yticks([0,1,2],['контроль',f'{int(labels[1]):+d}°',f'{int(labels[0]):+d}°'])
            b.set_ylim(-1.12*peak,1.12*peak)
            b.axhline(0,linewidth=.5,color=muted,zorder=0)
            if i: b.set_xlabel('Время, мс',size=10)
            for name,style in [('VPN',':'),('decoded','--')]:
                if name in r['first']:
                    x=r['first'][name][0]*ms
                    for ax in (a,b): ax.axvline(x,color='#8071a4',lw=1.1,ls=style,alpha=.85)
    handles=[Line2D([],[],color=c,ls=s,label=l,lw=2) for c,s,l in
             [(colors[0],'-',f'{int(labels[0]):+d}°'),(colors[1],'--',f'{int(labels[1]):+d}°'),
              ('#8071a4',':','первое различие LLPC3 между позами'),
              ('#8071a4','--','первое различие в мотонейронах')]]
    fig.legend(handles=handles,ncol=4,loc='lower left',bbox_to_anchor=(.05,.044),frameon=False,fontsize=11)
    fig.text(.055,.023,'Команда дана в долях полного отклонения. Масштаб по вертикали общий. Тест чувствительности на одном графе, без обучения.',color=muted,size=10)
    fig.savefig(dest,dpi=145,facecolor=fig.get_facecolor())
    print('PITCH_FIGURE',dest,peak,len(traces),labels,flush=True)


if __name__=='__main__':
    dest=Path('vertical')
    dest.mkdir(exist_ok=True)
    run(dest/'response.png')
