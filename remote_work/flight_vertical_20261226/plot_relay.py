"""Display archived trajectories and directly compare the two emission journals."""
from io import BytesIO
from collections import Counter
import json
import sys
from zipfile import ZipFile
import numpy as np
import matplotlib.pyplot as plt


def main(path):
    with ZipFile(path) as z:
        report=json.loads(z.read('intrinsic-full/response.json'))
        with np.load(BytesIO(z.read('intrinsic-full/response.npz')),allow_pickle=False) as all_arrays:
            v=dict(all_arrays)
        patch=json.loads(z.read('temporal-transfer/donor.json'))['patch_scores']
    dt=report['dt_ms']
    arms=report['conditions']
    start=arms['pulse']['start']
    cut=report['clamp_start']
    a,b=(v[x+'_spikes'] for x in ('pulse','control'))
    counts=[Counter(map(tuple,x.tolist())) for x in (a,b)]
    common=counts[0]&counts[1]
    print('PAIR_JOURNAL',len(a),len(b),np.array_equal(a,b),sum(common.values()),
          len(set(a[:,1])),len(set(b[:,1])),flush=True)
    for name,c in zip(('pulse','control'),counts):
        print('PAIR_UNMATCHED',name,sorted((c-common).items())[:1])
    dark=v['before_spikes']
    print('BEFORE_BODIES',dict(Counter(dark[:,1].tolist())))
    print('AFTER_BODIES',dict(Counter(a[:,1].tolist())))
    colors=['#005B82','#BE5023','#1F8674','#7D5D97']
    plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                         'axes.edgecolor':'#9AA8AD','axes.titlepad':12,'axes.titleweight':'bold',
                         'axes.titlelocation':'left','axes.labelcolor':'#364B56','text.color':'#112F3C'})
    fig,((ax,bx),(cx,dx))=plt.subplots(2,2,figsize=(13,8.6))
    fig.subplots_adjust(top=.855,bottom=.115,left=.085,right=.97,hspace=.57,wspace=.28)
    fig.text(.038,.943,'Что меняет вспышка на фоне собственной активности',fontsize=20,weight='bold')
    fig.text(.039,.901,'MaleCNS  /  167 216 клеток  ·  5 молекулярных фоторецепторов  ·  шаг 0,1 мс  ·  без индукции',size=11,color='#576F7B')
    ax.set_title('A    Напряжения в активном контуре')
    for j,arm in enumerate(('before','held')):
        values=v[arm+'_loop1_norm']
        t=(np.arange(len(values))+arms[arm]['start'])*dt
        ax.semilogy(t, np.where(values>0,values,np.nan),color=colors[j],lw=1.65,
            label=['Темнота','После фиксации выхода рецепторов'][j])
    ax.axvline(cut*dt,c='#708693',lw=1,ls='--')
    ax.set(xlabel='Время от начала, мс',ylabel='Норма отклонения, мВ',xlim=(0,start*dt))
    ax.legend(loc='lower right',frameon=False,fontsize=9)
    bx.set_title('B    Отклик клетки L2 из общего снимка')
    after=v['pulse_l2_from_dark_mV']
    t=np.arange(len(after))*dt
    bx.axvspan(0,10,color='#F5E5BF',alpha=.8)
    for arm,j,label in [('pulse',1,'Вспышка 10 мс'),('control',0,'Темнота')]:
        bx.plot(t,v[arm+'_l2_from_dark_mV'][:,0],lw=2,color=colors[j],label=label)
    bx.set(xlim=(0,len(t)*dt),xlabel='После разделения, мс',ylabel='Отклонение L2, мВ')
    bx.legend(loc='lower left',frameon=False,fontsize=9)
    cx.set_title('C    Все спайки за то же время')
    rows=np.unique(np.concatenate((a[:,1],b[:,1])))
    for x,offset,j,label in [(a,.14,1,'Вспышка'),(b,-.14,0,'Темнота')]:
        cx.scatter((x[:,0]-start)*dt,np.searchsorted(rows,x[:,1])+offset,marker='|',s=14,lw=1.1,c=colors[j],label=label)
    cx.set(xlim=(0,len(t)*dt),xlabel='После разделения, мс',ylabel='Индекс активной клетки')
    cx.legend(loc='lower left',frameon=False,fontsize=9)
    cx.text(.03,.91,f'Совпало по такту и клетке {sum(common.values())} из {len(a)}',transform=cx.transAxes,color='#264555')
    dx.set_title('D    Независимая проверка модели Борста')
    for j,(condition,label) in enumerate([('with_Ih','C Ih'),('Ih_turned_off','Острое отключение'),('no_Ih','Без Ih')]):
        y=[patch[condition][cell]['upper_GOhm'] for cell in ('Mi1','Tm3')]
        dx.scatter(np.arange(2)+(j-1)*.14,y,s=35,color=colors[j],label=label,marker='osD'[j])
    for i,cell in enumerate(('Mi1','Tm3')):
        lo,hi=patch['with_Ih'][cell]['mean_reading_envelope_GOhm']
        dx.fill_between([i-.26,i+.26],lo,hi,color='#BFB5DC',label='Считывание среднего' if i==0 else None)
    dx.set(yscale='log',ylabel='Наклон ΔV / ΔI, ГОм',xticks=[0,1],xticklabels=['Mi1','Tm3'],xlim=(-.41,1.41))
    dx.legend(loc='center',ncols=2,fontsize=8.5,frameon=False)
    for p in (ax,bx,cx,dx):
        p.grid(axis='y',alpha=.15)
        p.set_axisbelow(True)
    fig.text(.038,.027,'A–C    Один модельный опыт.    D    Верхняя граница модели по времени и току. Полоса отражает точность считывания средних из Malis, рис. 3.',color='#576F7B',size=9)
    fig.savefig('visual.png',dpi=165,facecolor='white')


if __name__=='__main__':main(sys.argv[1])
