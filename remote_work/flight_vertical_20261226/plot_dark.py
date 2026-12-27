"""One figure from the actual experiment archive. No normalization across assays."""
import io
import json
import sys
from zipfile import ZipFile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ink, teal, ochre, red = "#132D43", "#00776D", "#B8520F", "#983B61"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "text.color":ink,
                     "axes.labelcolor":ink, "axes.edgecolor":"#9AADB4", "xtick.color":ink,
                     "ytick.color":ink,"axes.spines.top":False, "axes.spines.right":False})
with ZipFile(sys.argv[1]) as z:
    summary=json.loads(z.read("graded-dark/dark.json"))
    patch=json.loads(z.read("patch-readout/patch.json"))["series"]["ms"]["groups"]
    def arrays(path):
        with np.load(io.BytesIO(z.read(path)),allow_pickle=False) as data:
            return dict(data)
    trace=arrays("graded-dark/dark.npz")
    soma=arrays("same-site/susceptibility.npz")
    samples={k:arrays("clamp-"+k+"/"+k+".npz")["peak_tick_pa"] for k in ("pigment","gq")}

fig=plt.figure(figsize=(14,9),facecolor="white")
fig.text(.065,.935,"Муха   /   Проверка зрительного тракта",fontsize=23,weight="bold")
fig.text(.065,.886,"MaleCNS   •   167 216 объектов   /   25 587 572 пары                 Активность модели и экспериментальные данные показаны раздельно.",fontsize=12)
ax=fig.add_axes([.072,.557,.865,.235])
for j,c in enumerate((teal,ochre)):
    y=trace[f"observed_norm_mv_{j}"]
    pred=trace[f"model_norm_mv_{j}"]
    t=np.arange(len(y))*summary["dt_ms"]
    ax.plot(t,y/y[0],lw=2.7,color=c,label=f"{len(trace[f'body_{j}']):,} клеток".replace(","," "))
    ax.plot(t,pred/pred[0],color="white",lw=.9,ls=(0,(4,4)))
    ax.scatter(t[-1],y[-1]/y[0],s=28,c=c,zorder=3)
    ax.annotate(f"×{y[-1]/y[0]:.2f}",(t[-1],y[-1]/y[0]),xytext=(7,5 if j==0 else -12),
                textcoords="offset points",color=c,weight="bold")
ax.axhline(1,lw=.8,color=ink,ls=":")
ax.set_title("01    Рост отклонения в темноте без спайков",loc="left",pad=12,weight="bold",fontsize=14)
ax.set(xlabel="Время после восстановления малого возмущения, мс",ylabel="Норма ΔV / начальная",xlim=(0,t.max()*1.09))
ax.legend(ncol=2,frameon=False,loc="upper left")
ax.text(.01,.65,"Белый пунктир поверх линии — прогноз по линеаризации.\nМасштаб начального сдвига 1,04·10⁻⁷ мВ.",fontsize=10,transform=ax.transAxes)
left=fig.add_axes([.072,.155,.365,.235])
left.set_title("02    Времена отклика, мс",loc="left",pad=12,weight="bold",fontsize=14)
for ix,k in enumerate(("Mi1","Tm3")):
    row=patch[k]
    v=soma["clamped_tau_ms"][soma["kind"]==k]
    left.barh(ix+.16,row["mean"],height=.28,color=ink,xerr=row["plotted_sem"],
              error_kw={"color":red,"capsize":4},label="Запись in vivo ± SEM" if ix==0 else None)
    left.barh(ix-.16,v.mean(),height=.28,color=teal,label="Модель при фиксированных входах" if ix==0 else None)
    left.text(v.mean()+4,ix-.16,f"{v.mean():.2f}",va="center",color=teal)
    left.text(row["mean"]/2,ix+.16,f"≈ {row['mean']:.0f}",ha="center",va="center",color="white")
left.set_yticks([0,1],["Mi1","Tm3"])
left.legend(loc="upper left",frameon=False,fontsize=9)
left.set_ylim(-.45,1.98)
right=fig.add_axes([.555,.155,.382,.235])
right.set_title("03    Ток одной микроворсинки",loc="left",pad=12,weight="bold",fontsize=14)
for k,c,lab in (("pigment",teal,"Пигмент"),("gq",ochre,"G-белок")):
    x=np.sort(samples[k])
    levels=np.unique(x)
    right.step(levels,1-np.searchsorted(x,levels,side="left")/len(x),
               where="pre",color=c,lw=2.2,label=lab)
right.axvline(2,color=ink,ls=":",lw=1)
right.set(xlabel="Порог пикового тока, пА",ylabel="Доля с пиком ≥ порога")
right.yaxis.set_major_formatter(PercentFormatter(1))
right.legend(frameon=False,loc="upper right",fontsize=10)
fig.text(.072,.086,"Целая клетка и модель с зажимом входов — разные условия.",fontsize=9)
fig.text(.072,.060,"Malis, рис. 3c. Погрешность оцифровки приведена в таблице.",fontsize=9)
fig.text(.555,.049,"Модель при −70 мВ, по 30 000 испытаний. Пунктир — 2 пА.",fontsize=9)
fig.savefig("visual.png",dpi=150)
