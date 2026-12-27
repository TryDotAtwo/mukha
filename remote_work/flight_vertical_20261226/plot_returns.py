"""Display the saved assays without resimulating or embedding third-party traces."""
from io import BytesIO
from zipfile import ZipFile
import json
import sys
import matplotlib.pyplot as plt
import numpy as np


def main(path):
    with ZipFile(path) as src:
        pulse=json.loads(src.read('l2-return/loop.json'))
        with np.load(BytesIO(src.read('l2-return/loop.npz')),allow_pickle=False) as a:
            t=(a['tick']+1)*pulse['dt_ms']
            on,off=a['active'],a['held']
        scores=json.loads(src.read('l2-current/lic_loop.json'))
        block=json.loads(src.read('l2-loss/block.json'))['cases']
    blue='#275795'
    orange='#B34421'
    green='#007F70'
    neutral='#596675'
    ink='#18283B'
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.labelcolor':ink,'text.color':ink,
                         'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':'#B0BBC5'})
    fig,axes=plt.subplots(2,2,figsize=(13,8.1))
    fig.subplots_adjust(top=.82,bottom=.15,left=.087,right=.97,wspace=.23,hspace=.52)
    fig.text(.04,.942,'Что меняет обратная связь L2',size=22,weight='bold')
    fig.text(.04,.895,'Слева   •   Полный граф, 85 поглощений в одном рецепторе.        Справа   •   Выделенная петля, заданный световой ток.',size=11.2)
    for ax in axes.flat:
        ax.grid(axis='y',lw=.7,color='#E1E7EA')
        ax.set_axisbelow(True)
    a,b,c,d=axes.flat
    a.set_title('R1–6  №15983   →   L2  №20638',weight='bold',loc='left')
    a.plot(t,on[:,1],color=blue,lw=2.2)
    a.axvspan(0,10,color='#FBE4A3',alpha=.48)
    a.text(5,a.get_ylim()[0]*.86,'Свет',ha='center')
    a.set(ylabel='Отклонение L2, мВ',xlabel='Время, мс',xlim=(0,t[-1]))
    c.set_title('Возврат в тот же рецептор',weight='bold',loc='left')
    c.plot(t,on[:,0]-off[:,0],lw=2.2,color=green)
    c.axvline((pulse['integrated']+1)*pulse['dt_ms'],color=neutral,lw=1,ls='--')
    c.set(ylabel='Активная петля − фон, мВ',xlabel='Время, мс',xlim=(0,t[-1]))
    b.set_title('Ошибка формы ответа на шести записях',weight='bold',loc='left')
    score=scores['errors_mv']
    data=[scores['centered_constant_mv']]+[[m['centered_mae'] for m in score[k]] for k in ('tonic','single','local')]
    for z in np.array(data).T:
        b.plot(range(4),z,color='#C9D2DF',lw=1)
    for i,(group,color) in enumerate(zip(data,(neutral,blue,green,orange),strict=True)):
        b.scatter(np.full(len(group),i),group,s=20,color=color,zorder=4)
        b.text(i,max(group)+.55,f'{np.mean(group):.2f}',ha='center',weight='bold',color=color)
    b.set_xticks(range(4),['Константа','Фон','1 рецептор','5 рецепторов'])
    b.set(ylabel='MAE после центрирования, мВ',xlim=(-.35,3.35),ylim=(0,np.max(data)*1.20))
    d.set_title('Вклад L2 в амплитуду зависит от контроля',weight='bold',loc='left')
    d.axhline(0,c=ink,lw=.85)
    for i,(key,label,color) in enumerate((('remove','Ток удалён',orange),('hold','Фон сохранён',green))):
        dx=np.arange(2)+(i-.5)*.32
        bars=d.bar(dx,[block[k][key]['tail']['boost_percent'] for k in ('single','local')],.30,
                   color=color,label=label)
        d.bar_label(bars,fmt='%+.1f%%',padding=3)
    d.set_xticks([0,1],['1 рецептор','5 рецепторов'])
    d.margins(y=.24)
    d.set(ylabel='100 × (SD с L2 / SD контроля − 1), %')
    d.legend(loc='lower right',fontsize=9,frameon=False,bbox_to_anchor=(1.02,-.32),ncol=2)
    fig.text(.04,.032,'Модельный тест.  Справа один отрезок 980 мс.  Для амплитуды взяты последние 800 мс.  Сигналы других входов удержаны в покое.',
             size=10,color=neutral)
    fig.savefig('visual.png',dpi=155,facecolor='white')


if __name__=='__main__':main(sys.argv[1])
