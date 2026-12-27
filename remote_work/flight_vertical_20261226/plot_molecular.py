"""Plot only the project predictions and scores inside the released package."""
from io import BytesIO
import json
import sys
from zipfile import ZipFile
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

with ZipFile(sys.argv[1]) as z:
    def arrays(path):
        with np.load(BytesIO(z.read(path)),allow_pickle=False) as handle:
            return {k:handle[k] for k in handle}
    ray=arrays('molecular-ray/single.npz')
    meta=json.loads(z.read('molecular-ray/single.json'))
    channel=json.loads(z.read('li-transfer/channels.json'))
    weak=arrays('absorbed-light/response.npz')
    strong=arrays('bright-response/bright.npz')
    tonic=arrays('tonic-coupled/tonic_flash.npz')
    tv=json.loads(z.read('tonic-coupled/tonic_flash.json'))

ink='#152a3a'
rust='#c65828'
sea='#007672'
blue='#4059ab'
faint='#5d7084'
plt.rcParams.update({'font.size':11,'axes.edgecolor':'#c3cfd5',
   'text.color':ink,'axes.labelcolor':ink,'ytick.color':ink,'xtick.color':ink,
   'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold',
   'axes.titlelocation':'left','axes.titlepad':11,'legend.frameon':False})
fig,axs=plt.subplots(2,2,figsize=(14,9.3),dpi=150)
fig.subplots_adjust(left=.077,right=.979,top=.843,bottom=.105,hspace=.49,wspace=.265)
fig.text(.077,.94,'Фоторецептор и первый зрительный контур',size=23,weight='bold')
fig.text(.077,.9,'Вычислительная проверка  •  Уровень в темноте меняет размах вспышки. Временная форма ответа остаётся неточной.',size=12,color=faint)
for ax in axs.flat:
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#dfe6ea',linewidth=.75)
    ax.axhline(0,color='#c3cfd5',linewidth=.75)
    ax.margins(x=0)
a,b,c,d=axs.flat
t=(ray['tick']+1)*meta['dt_ms']
a.set_title('A    Свет и напряжение одной клетки')
a.axvspan(0,meta['flash_ticks']*meta['dt_ms'],color='#ffedb9')
a.text(5,34,'Свет',ha='center',color='#79551e')
a.plot(t,ray['delta_mv'][:,0],color=sea,lw=2.8)
a.set(xlim=(0,t[-1]),xlabel='От начала вспышки, мс',ylabel='От темнового уровня, мВ')
a.text(.04,.44,f"{meta['absorptions']} поглощений\n30 000 микроворсинок",transform=a.transAxes,color=ink)
a.scatter(t[ray['delta_mv'][:,0].argmax()],ray['delta_mv'][:,0].max(),s=35,color=sea)
a.set_ylim(-2,42)
b.set_title('B    Доставка по связям MaleCNS')
for kind,col in zip(['L1','L2','Mi1','Tm3'],[blue,'#863984',sea,rust]):
    vals=ray['delta_mv'][:,ray['group']==kind]
    if vals.shape[1]>1:b.fill_between(t,vals.min(axis=1),vals.max(axis=1),color=col,alpha=.16)
    b.plot(t,vals.mean(axis=1),label=kind if vals.shape[1]==1 else 'Tm3, среднее и размах',color=col,lw=2.1)
b.axvspan(0,10,color='#ffedb9',alpha=.6)
b.set(xlim=(0,t[-1]),xlabel='От начала вспышки, мс',ylabel='От темнового уровня, мВ')
b.legend(loc='lower left',fontsize=9)
c.set_title('C    Сильная вспышка, одинаковый свет')
c.axhspan(40,60,color='#e6edee')
c.text(143,43,'40–60 мВ¹',ha='right',color=faint,fontsize=10)
time=strong['time_ms']
for y,col,label in [(strong['filtered_delta_mv'],blue,'Изолированная'),(tonic['filtered_delta_mv'],sea,'С тоническим входом')]:
    c.plot(time,y,color=col,label=label,lw=2.2)
    j=int(y.argmax())
    c.annotate(f'{y[j]:.2f}'.replace('.',','),(time[j],y[j]),xytext=(0,7),
               textcoords='offset points',ha='center',color=col,weight='bold')
c.set(xlabel='От начала вспышки, мс',ylabel='После фильтра, мВ',xlim=(0,150),ylim=(-3,94))
c.legend(loc='upper right',fontsize=9)
d.set_title('D    Ошибка формы на записях Li et al.')
idx=np.arange(4)
g=[channel['scores']['common_'+s] for s in ['wt','sk','slo','double']]
for u,values,col,label in [(-.18,[np.mean([m['centered_mae'] for m in r['model']]) for r in g],rust,'Параметры из табл. 1'),(.18,[np.mean(r['centered_null']) for r in g],faint,'Без модуляции')]:
    rect=d.bar(idx+u,values,.335,color=col,label=label)
    d.bar_label(rect,fmt=lambda y:f'{y:.2f}'.replace('.',','),padding=3,fontsize=9)
d.set_xticks(idx,labels=[name+'\n'+str(rec['selected_columns'])+' зап.' for name,rec in zip(['WT','dSK−','dSlo−','Двойной'],g)])
d.set(xlim=(-.48,3.52),ylim=(0,11.3),ylabel='Средняя абсолютная ошибка, мВ')
d.legend(loc='upper center',ncols=2,fontsize=9)
fig.text(.077,.017,'¹ Типичный размах у отобранных клеток Randall et al. Числа записей обозначают столбцы средних ответов. Независимость по животным неизвестна.',fontsize=9,color=faint)
fig.savefig('visual.png',facecolor='white')
