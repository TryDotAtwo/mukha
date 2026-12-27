"""Numerical outer envelope for arbitrary modulation of the L2 return."""
import json
import math
from pathlib import Path

import numpy as np

from .absorbed_photons import AREA_FACTOR, SUBSTEPS, gate_targets
from .grouped_vistrans import DT
from .wt_transfer import N, HZ, SUB, PIN, LI_V, WT_INITIAL, E_SYN, backgrounds, matrix


H=DT*1000/SUBSTEPS
G=2*backgrounds()['tonic'][2][0]
KINETICS=((.13,3.39,-73.,400.),(0.,113.,-71.,841.),(.5,5.75,-25.,1024.),
          (890.,0.,0.,1.),(3.,166.,-20.,484.))
UP=(True,False,True,False,True)


def outer(x,upper):
    return math.nextafter(x,math.inf if upper else -math.inf)


def decay(d,base,peak,w):
    tau=base+peak*math.exp(-d*d/w)
    # Limit of exp(-H/tau) at tau -> 0+ in an overexpanded box.
    return math.exp(-H/tau) if tau else 0.


def targets(v):
    # Stable Boltzmann functions including the extreme ends of a loose box.
    def s(t):
        if t>=0:
            x=math.exp(-t)
            return x/(1+x)
        return 1/(1+math.exp(t))
    return (math.cbrt(s((-23.7-v)/12.8)),
            .9*s((-55-v)/-3.9)+.1*s((-74.8-v)/-10.7),
            math.sqrt(s((-1-v)/9.1)),s((-25.7-v)/-6.4),s((-12-v)/11))


def gate(state,target,rmin,rmax,upper):
    # The update increases in r exactly when the old value exceeds the target.
    r=rmax if (state>=target)==upper else rmin
    return min(1.,max(0.,outer(target+(state-target)*r,upper)))


def k(x):
    a,i,b,j,n=x
    return .082+1.6*a**3*i+3.5*b*b*j+3*n


def voltage(v,light,gl,gh,upper):
    gk=gh if ((v+85)<0)==upper else gl
    feedback=G*(E_SYN-v)/AREA_FACTOR if (v<E_SYN)==upper else 0.
    return outer(v+H*(light+feedback-gk*(v+85)-.006*(v+30))/4,upper)


def enclose(current,v):
    if not 0 < 1-H/4*(G/AREA_FACTOR+k([1.]*5)+.006) <= 1:
        raise ArithmeticError('voltage map may reverse order')
    lo=hi=v
    xl=xh=gate_targets(v)
    history=[(lo,hi)]
    for amp in current[:-1]:
        p=float(amp)/AREA_FACTOR
        for _ in range(SUB*SUBSTEPS):
            tl,th=targets(lo),targets(hi)
            low,high=[],[]
            for i,(base,peak,c,w) in enumerate(KINETICS):
                rmin=decay(max(abs(lo-c),abs(hi-c)),base,peak,w)
                rmax=decay(max(lo-c,0.,c-hi),base,peak,w)
                a,b=(tl[i],th[i]) if UP[i] else (th[i],tl[i])
                low.append(gate(xl[i],a,rmin,rmax,False))
                high.append(gate(xh[i],b,rmin,rmax,True))
            xl,xh=low,high
            gl,gh=outer(k(xl),False),outer(k(xh),True)
            lo,hi=voltage(lo,p,gl,gh,False),voltage(hi,p,gl,gh,True)
            if not lo<=hi:raise ArithmeticError('invalid enclosure')
        history.append((lo,hi))
    return np.asarray(history).T


def scores(lo,hi,y):
    a,b=lo-y,hi-y
    def pn(c):
        return np.maximum(a-c,0.).sum(),np.maximum(c-b,0.).sum()
    knots=np.sort(np.r_[a,b])
    i,j=0,len(knots)-1
    while j-i>1:
        m=(i+j)//2
        p,q=pn(knots[m])
        if p>q:i=m
        else:j=m
    l,r=knots[i],knots[j]
    half=(l+r)/2
    use=np.r_[a[a>half],b[b<half]]
    c=use.mean() if len(use) else half
    p,q=pn(c)
    # Either side of the crossing gives a valid lower bound via min(P,Q).
    bound=2*min(p,q)/len(y)
    e=np.clip(c,a,b)
    np.testing.assert_allclose(abs(e-e.mean()).mean(),bound,rtol=0.,
                               atol=np.spacing(float(max(abs(a).max(),abs(b).max())))*len(y))
    flat=abs(y-y.mean()).mean()
    return dict(raw_mae_lower_mv=float(sum(pn(0.))/len(y)),centered_mae_lower_mv=float(bound),
                relaxed_mean_error_mv=float(c),centered_constant_mv=float(flat),
                excludes_improvement_over_constant=bool(bound>flat))


def run():
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    x=matrix('NS_xf_BG105_MacroC').mean(axis=1)[-N:]
    if HZ*DT*SUB!=1:raise ArithmeticError('clock')
    bounds={}
    with np.load('parent/dark-constraint/prediction.npz',allow_pickle=False) as ref:
        for name,v in (('tonic',LI_V),('tonic_same_start',WT_INITIAL)):
            lo,hi=bounds[name]=enclose(x,v)
            old=ref[name]
            if not np.all((lo<=old)&(old<=hi)):raise AssertionError('tonic left box')
            print('BOX_WIDTH',name,(hi-lo).mean(),(hi-lo).max(),lo.min(),hi.max(),flush=True)
    np.savez_compressed(out/'envelope.npz',time_ms=np.arange(N),**bounds)
    y=matrix('WTVol')[:N,:].T
    estimates={name:[scores(lo,hi,t) for t in y] for name,(lo,hi) in bounds.items()}
    for name,rows in estimates.items():
        print('BOX_LOWER',name,[(round(r['raw_mae_lower_mv'],4),round(r['centered_mae_lower_mv'],4),
              round(r['centered_constant_mv'],4),r['excludes_improvement_over_constant']) for r in rows],flush=True)
    result=dict(author_revision=PIN,conductance_nS=[0.,G],reversal_mV=E_SYN,substep_ms=H,
                current_is_simulated=True,samples=N,source='WTVol',archived_tonic_contained=True,
                certified_floating_point=False,columns=estimates,biological_acceptance=False)
    (out/'box.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
