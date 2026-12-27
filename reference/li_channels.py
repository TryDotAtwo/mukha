"""Direct integration of published Table 1 at fixed digital LIC.

Li et al., J Neurosci (2019), Table 1. Gate functions, partial inactivation
and temperature convention as described in docs/LI_CHANNEL_TRANSFER.md.
Voltage in mV, time in ms, conductance densities in mS/cm².
"""
import json
import math
from pathlib import Path
import numpy as np
from numba import njit
from scipy.optimize import brentq

from .absorbed_photons import AREA_FACTOR,SUBSTEPS
from .dark_conductance import LI_V,E_SYN
from .grouped_vistrans import DT
from .wt_transfer import N,SUB,PIN,BLOBS,WT_INITIAL,matrix,stats

# Max Shab, max Shaker, and name of the corresponding published data file.
TABLE={'wt':(2.4,5.,'WTVol'),'sk':(1.44,3.,'SKVol'),
       'slo':(1.92,3.25,'sloVol'),'double':(2.4,4.25,'SKsloVol')}
EK=-85.
CM=1.
Q=1.35


@njit
def boltz(v,mid,s):
    return 1/(1+math.exp((mid-v)/s))


@njit
def quotient(x,k):
    return k if x==0. else x/math.expm1(x/k)


@njit
def gates(v):
    return (boltz(v,-25.7,-6.4),math.sqrt(boltz(v,-1.,9.1)),
            boltz(v,-23.7,12.8)**(1/3),
            .8*boltz(v,-55.3,-3.9)+.2*boltz(v,-74.8,-10.7),boltz(v,-14.,10.6))


@njit
def relax(v,x,half):
    rate=(1/1200.,
          .116258*math.exp((-v-25.6551)/32.1933)+.00659219*quotient(-v-23.8032,1.34548),
          .008174*math.exp((-v+1.61882)/24.6538)+.058139*quotient(-v-59.639,4.50122),
          .230299*math.exp((-v-192.973)/31.31961)+.0437316*quotient(-v+13.4859,11.11),
          1/(13+6232/(30*math.sqrt(math.pi/2))*math.exp(-2*((v+19.4)/30)**2)))
    target=gates(v)
    for j in range(len(x)):
        x[j]+=(target[j]-x[j])*(-math.expm1(-half*Q*rate[j]))


@njit
def potassium(x,shab,shaker):
    b,d,a,h,n=x
    return .85+shab*d*d*b+(shaker*h+.087)*a**3+.11*n


@njit
def forward(lic,shab,shaker,gs):
    v=WT_INITIAL
    x=np.array(gates(v))
    out=np.empty_like(lic)
    out[0]=v
    dt=DT*1000/SUBSTEPS
    for i in range(len(lic)-1):
        for _ in range(SUB*SUBSTEPS):
            relax(v,x,.5*dt)
            gk=potassium(x,shab,shaker)
            g=gk+gs
            equilibrium=(lic[i]/AREA_FACTOR+gk*EK+gs*E_SYN)/g
            v+=(equilibrium-v)*(-math.expm1(-dt*g/CM))
            relax(v,x,.5*dt)
        out[i+1]=v
    return out


def run():
    path=Path('vertical')
    path.mkdir(exist_ok=True)
    current=matrix('NS_xf_BG105_MacroC').mean(axis=1)[-N:]
    if current.std()==0:raise ValueError('constant LIC')
    shab,shaker,_=TABLE['wt']
    tonic=potassium(gates(LI_V),shab,shaker)*(LI_V-EK)/(E_SYN-LI_V)
    curves={}
    resting={}
    for mode,g in (('isolated',0.),('common',tonic)):
        for group,(ks,ka,name) in TABLE.items():
            key=mode+'_'+group
            def balance(v):
                return potassium(gates(v),ks,ka)*(v-EK)+g*(v-E_SYN)
            resting[key]=float(brentq(balance,EK,E_SYN))
            curves[key]=forward(current,ks,ka,g)
            if not np.isfinite(curves[key]).all():raise ValueError('bad channel response')
    np.savez_compressed(path/'li_prediction.npz',time_ms=np.arange(N),**curves)
    print('CHANNEL_DARK',tonic*AREA_FACTOR,resting,flush=True)
    rows={}
    for group,(_,_,file) in TABLE.items():
        wt=matrix(file)[:N].T
        for mode in ('isolated','common'):
            key=mode+'_'+group
            own=[stats(curves[key],y) for y in wt]
            base=[stats(curves[mode+'_wt'],y) for y in wt]
            flat=[float(abs(y-y.mean()).mean()) for y in wt]
            err=[r['mae'] for r in own]
            cen=[r['centered_mae'] for r in own]
            both=[r['mae']<b['mae'] and r['centered_mae']<b['centered_mae'] for r,b in zip(own,base,strict=True)]
            mod=[x<y for x,y in zip(cen,flat,strict=True)]
            hits=sum(x and y for x,y in zip(both,mod,strict=True))
            rows[key]=dict(selected_columns=len(own),model=own,wt=base,centered_null=flat,
                both_over_wt=sum(both),better_than_zero_modulation=sum(mod),all_metrics=hits,
                observed_mean_mv=list(wt.mean(axis=1)),observed_std_mv=list(wt.std(axis=1)))
            print('CHANNEL_CHECK',key,len(own),sum(both),sum(mod),hits,
                  *[round(float(z),5) for z in (np.mean(err),np.mean(cen),np.mean(flat),
                      curves[key].mean(),curves[key].std(),wt.mean(),np.mean(wt.std(axis=1)))],flush=True)
    verdict=all(rows['common_'+g]['all_metrics']==rows['common_'+g]['selected_columns']
                for g in TABLE if g!='wt')
    result=dict(source=PIN,blobs=BLOBS,common_nS=tonic*AREA_FACTOR,
                dark_mv=resting,scores=rows,mutation_transfer=verdict,
                animal_ids_known=False,inverse_current_supplied=False,biological_acceptance=False)
    (path/'channels.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('CHANNEL_VERDICT',verdict,flush=True)


if __name__=='__main__':run()
