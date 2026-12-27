"""Locality, operating-point sensitivity and resistance readouts in reported units."""
from io import BytesIO
from zipfile import ZipFile
import sys
import json
import numpy as np
import matplotlib.pyplot as plt


def main(path):
    with ZipFile(path) as z:
        def data(name):
            with np.load(BytesIO(z.read(name)),allow_pickle=False) as group:
                return dict(group)
        raw=data('relay-causal/circuit.npz')
        out=data('relay-live/conditional.npz')
        op=data('relay-operating/operating.npz')
        bound=json.loads(z.read('relay-operating/operating.json'))
        cells=json.loads(z.read('relay-live/conditional.json'))
        tested=json.loads(z.read('t4-limit/limit.json'))
        cab=data('cockpit-molecular/cockpit.npz')
        info=json.loads(z.read('cockpit-molecular/cockpit.json'))
    dt=cells['dt_ms']
    colors=['#00668A','#BE5023','#29826D','#83609A']
    plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                         'axes.edgecolor':'#9AA8AD','axes.titlepad':13,'axes.titleweight':'bold',
                         'axes.titlelocation':'left','axes.labelcolor':'#364B56','text.color':'#112F3C'})
    fig,((p,q),(r,s))=plt.subplots(2,2,figsize=(14,9))
    fig.subplots_adjust(top=.85,bottom=.12,left=.079,right=.97,hspace=.56,wspace=.28)
    fig.text(.037,.94,'Как исходное напряжение меняет передачу зрительного сигнала',fontsize=19,weight='bold')
    fig.text(.039,.90,'Модель полного MaleCNS и отдельное сравнение с записями T4   /   Groschner и соавт., Nature, 2022',size=11,color='#576F7B')
    p.set_title('A    Рост после фиксации выхода рецепторов')
    for i,(name,label) in enumerate([('normal','Исходный профиль'),('into_L1','Постоянный вход в L1'),('relay_to_relay','Постоянные связи внутри Mi1/Tm3')]):
        y=raw[name+'_held'][:,0]
        p.semilogy(np.arange(len(y))*dt,np.where(y>0,y,np.nan),lw=1.75,c=colors[i],label=label)
    p.set(xlim=(0,len(y)*dt),xlabel='Время, мс',ylabel='Норма отклонения, мВ')
    p.legend(loc='upper left',frameon=False,fontsize=8.7)
    q.set_title('B    Зависимость наклона выброса от усреднения')
    for i,(name,label) in enumerate([('voltage','Среднее напряжение'),('release','Средний выброс')]):
        y=np.maximum(op[f'on_{name}_Mi1'][:,1],op[f'on_{name}_Tm3'][:,1])
        q.plot(op['on_time_s'],y,c=colors[i],label=label,lw=1.5)
    q.axhline(bound['common_gain_sufficient_below'],color='#415966',lw=1.35,ls='--',label='Достаточная общая граница')
    q.set(ylim=(0,1.08),xlim=(0,op['on_time_s'][-1]),xlabel='Время записи ON, с',ylabel='Доля максимального наклона')
    q.legend(loc='upper left',frameon=False,fontsize=8.6)
    r.set_title('C    Вспышка после 500 мс темноты')
    for i,k in enumerate(['Mi1','Tm3','T4','VS']):
        y=np.max(abs(out['effect_'+k]),axis=1)
        r.semilogy(dt*np.arange(len(y)),np.where(y>0,y,np.nan),label=k,lw=1.9,color=colors[i])
    r.set(xlim=(0,dt*len(y)),xlabel='Время после разделения, мс',ylabel='Максимум |ΔV|, мВ')
    r.legend(loc='upper left',frameon=False,ncols=2)
    s.set_title('D    Пики среднего сопротивления T4')
    rows=[tested['conditions'][k+' GFP'] for k in ['On PD','On ND','Off PD','Off ND']]
    val=[a['peak_GOhm'] for a in rows]
    err=[a['companion_at_peak'] for a in rows]
    s.errorbar(np.arange(len(val)),val,yerr=err,fmt='o',ms=7,c=colors[0],capsize=4,label='GFP ± SEM в точке пика')
    for i,(k,l) in enumerate([('fixed','Предел модели'),('arithmetic','Среднее пределов клеток')]):
        s.axhline(tested[k+'_ceiling_GOhm'],ls=['--',':'][i],lw=1.8,c=colors[i+1],label=l)
    s.set(xlim=(-.55,3.55),xticks=np.arange(4),xticklabels=['ON PD','ON ND','OFF PD','OFF ND'],ylabel='Сопротивление, ГОм')
    s.legend(loc='upper right',frameon=False,fontsize=8.5)
    for ax in [p,q,r,s]:
        ax.grid(axis='y',alpha=.14)
        ax.set_axisbelow(True)
    fig.text(.04,.042,'A–C    Изменение выброса — гипотеза. На C показана разность с тёмной пробой.    D    PD и ND обозначают предпочтительное и обратное направления.',size=9.5,color='#576F7B')
    fig.savefig('visual.png',dpi=165,facecolor='white')


    fig=plt.figure(figsize=(14,8))
    grid=fig.add_gridspec(2,3,left=.074,right=.973,top=.835,bottom=.138,
                          width_ratios=[.78,1.,1.02],hspace=.48,wspace=.34)
    fig.text(.039,.936,'Первые два кадра из кабины  /  40 мс',size=20,weight='bold')
    fig.text(.04,.889,'Зрение через 3 012 молекулярных рецепторов. Два положения стенда, общий старт сети, обучение выключено.',size=11,color='#536E7B')
    t=np.arange(info['ticks'])*info['dt_ms']
    for j,(a,name) in enumerate(zip(info['angles_deg'],('minus','plus'))):
        ax=fig.add_subplot(grid[j,0])
        pic=cab[name+'_eyes'][0,1]
        h,w=pic.shape[:2]
        # Central 120 x 90 degrees. Gamma only changes the preview.
        ax.imshow(pic[h//4:-h//4,w//3:2*w//3]**(1/2.2),interpolation='nearest')
        ax.set_title(f'{a:+}°    Правый глаз, центр',size=11)
        ax.set_axis_off()
    for j,(keys,title) in enumerate([(['R','L2','Mi1'],'Рецепторы и первые слои'),(['T4','T5','LLPC3','VS'],'Глубже в зрительном тракте')]):
        ax=fig.add_subplot(grid[j,1])
        for c,k in zip(colors,keys):
            z=np.max(abs(cab['delta_'+k][:,:2]),axis=1)
            ax.semilogy(t,np.where(z>0,z,np.nan),c=c,label=k,lw=1.9)
        ax.set_title(title,size=11)
        ax.set(xlim=(0,t[-1]),ylabel='Максимум |ΔV|, мВ')
        ax.legend(frameon=False,fontsize=8.4,ncols=2)
        ax.grid(axis='y',alpha=.14)
        if j:ax.set_xlabel('Время, мс')
    for j in range(2):
        ax=fig.add_subplot(grid[j,2])
        for i,name in enumerate(('minus','plus')):
            a=info['angles_deg'][i]
            if j:
                y=cab[name+'_posture']
                ax.plot(y[:,0]*info['dt_ms'],y[:,2]*1e6,label=f'{a:+}°',color=colors[i],lw=1.9)
            else:
                y=cab[name+'_photons'].sum(axis=1)
                ax.plot(t,y.cumsum()/1000,label=f'{a:+}°   {y.sum():,}'.replace(',',' '),color=colors[i],lw=2.,ls=('-', '--')[i])
        ax.set_title(['Поглощённые фотоны','Пассивное движение рычага'][j],size=11)
        ax.set(xlim=(0,t[-1]),ylabel=['Сумма, тыс.','Угол, мкрад'][j])
        ax.legend(frameon=False,fontsize=9)
        ax.grid(axis='y',alpha=.14)
        if j:ax.set_xlabel('Время, мс')
    total=sum(sum(x['motor_spikes_by_cell']) for x in info['arms'].values())
    fig.text(.04,.045,f'Спайков шести мотонейронов за обе пробы всего {total}.  ΔV сравнивает одну клетку при разных наклонах.  Камеры закреплены в исходных точках модели.',size=10,color='#506773')
    fig.savefig('response.png',dpi=155,facecolor='white')


if __name__=='__main__':main(sys.argv[1])
