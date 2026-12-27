"""Direction of the first harmonic at a prescribed receptor voltage boundary."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu,spsolve

from .bilateral_vertical import POLARITY,AXON
from .retinal_vertical import GRAPH_ID,published
from .point_frontier import chemistry
from .live_signed_point import Topology
from .relay_operating import traces
from .thermal_escape_replay import A,REST,DT_MS,DELAY
from .graded_equilibrium import tangent
from .column_rays import read_map

# Wienecke et al. Fig. 2C. The second spatial period is a separate comparison
# with the Ammer paradigm. The uniform boundary gives a phase reference for Tm.
HERTZ=1.
PERIODS=(25.,30.)
TM=('Tm1','Tm2','Tm4','Tm9')
TYPES=('T4c','T4d','T5c','T5d')
WATCH=(*TM,*POLARITY)


def responses(w,d,f,z,src,drive,watch):
    # Solve only the ancestors of the observed cells. Stop at the clamp.
    active=np.zeros(len(d),bool)
    active[watch]=True
    active[src]=False
    new=np.flatnonzero(active)
    while len(new):
        parent=np.unique(w[new].indices)
        parent=parent[~active[parent] & ~np.isin(parent,src)]
        active[parent]=True
        new=parent
    ix=np.flatnonzero(active)
    j=np.searchsorted(ix,watch)
    if not np.array_equal(ix[j],watch):raise ValueError('clamp intersects the observer')
    diag=z-d[ix]
    mat=w[ix][:,ix]
    inp=w[ix][:,src]
    m=diags(diag,format='csc')-mat.tocsc()*f
    rhs=f*(inp@drive)
    lu=splu(m)
    u=lu.solve(rhs)
    # Componentwise a posteriori scale for the assembled FP64 system.
    # If Qq>0 and q>0, |M^-1 r| <= q max_i |r_i|/(Qq)_i
    # by weighted strict diagonal dominance. Include the sparse dot-product
    # uncertainty (up to 8 real operations per complex multiply-add plus
    # the final complex subtraction) in this numerical sensitivity check.
    qmat=diags(abs(diag),format='csc')-abs(f)*abs(mat.tocsc())
    q=spsolve(qmat,np.ones(len(ix)))
    margin=qmat@q
    if np.any(q<=0) or np.any(margin<=0) or not np.isfinite(q).all():
        raise ArithmeticError('no positive comparison scale for this frequency')
    resid=abs(m@u-rhs)
    k=(8*np.diff(m.tocsr().indptr)+2)*np.finfo(float).eps/2
    uncertainty=(abs(m)@abs(u)+abs(rhs))*(k/(1-k))[:,None]
    radius=q[j,None]*np.max((resid+uncertainty)/margin[:,None],axis=0)/A
    out=(z/A)*u[j]
    if not np.isfinite(out).all() or not np.isfinite(radius).all():
        raise ArithmeticError('non-finite solve')
    return out,radius,dict(unknowns=len(ix),nonzeros=m.nnz,
        max_residual=float(resid.max()),min_weighted_margin=float((margin/q).min()),
        max_numerical_scale=float(radius.max()))


def summary(v,err,kind,side):
    rows={}
    for typ in TYPES:
        for s in sorted(set(side[kind==typ])):
            sel=(kind==typ)&(side==s)
            a,b=(0,1) if POLARITY[typ]>0 else (1,0)
            p,n=abs(v[sel,a]),abs(v[sel,b])
            diff=p-n
            r=err[sel,a]+err[sel,b]
            both=p+n
            ok=both>r
            ratio=diff[ok]/both[ok]
            rows[typ+'_'+s]=dict(cells=len(diff),positive=int((diff>r).sum()),
                 negative=int((diff< -r).sum()),uncertain=int((abs(diff)<=r).sum()),
                 double_zero=int((both==0).sum()),resolved_amplitude=int(ok.sum()),
                 mean_pd=float(p.mean()),mean_nd=float(n.mean()),mean_gap=float(diff.mean()),
                 mean_error_scale=float(r.mean()),
                 median_f1_index=float(np.median(ratio)) if ok.any() else None)
    return rows


def run():
    start=perf_counter()
    root,out=Path('resources'),Path('vertical')
    root.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    a,view,paths,_=published(root)
    _,labels,lock=chemistry(a,root)
    key,_,tr=next(traces())
    if key!='on':raise ValueError('reference')
    offset={f:x[0]-REST for f,x in tr.items()}
    top=Topology(a,paths,view,labels,on_path='relay',relay_offsets_mv=offset,vertical='bilateral')
    kinds=np.array([a.kind[int(i)] or '' for i in a.ids])
    idx=np.flatnonzero(np.isin(kinds,WATCH))
    kind=kinds[idx]
    side=np.array([a.side[int(i)] or '?' for i in a.ids[idx]])
    rays=read_map()
    keys=[(int(i),a.receptors[int(i)]) for i in view.body_ids]
    cells=sorted((i,k) for i,k in keys if k in rays)
    src=np.array([a.lookup[b] for b,_ in cells])
    elev=np.array([np.degrees(np.arctan2(z,np.hypot(x,y))) for x,y,z in (rays[k] for b,k in cells)])
    drive=[np.ones(len(src))]
    for period in PERIODS:
        up=np.exp((-2j*np.pi/period)*elev)
        drive.extend([up,up.conjugate()])
    drive=np.stack(drive,axis=1)
    d,w,p,r=tangent(top)
    z=np.exp(2j*np.pi*HERTZ*DT_MS/1000)
    f=z**(-DELAY)*(1-p)*(1-r)/((1-p/z)*(1-r/z))
    result=dict(graph=GRAPH_ID,nodes=len(d),pairs=len(a.weights),graded=top.owned,chemistry=lock,
        boundary='registered R1-6 prepared displacement, common infinitesimal amplitude',
        registered=len(src),unregistered=len(keys)-len(src),frequency_hz=HERTZ,
        periods_deg=PERIODS,delay_ticks=DELAY,dt_ms=DT_MS,preferred=POLARITY,
        biological_acceptance=False,variants={})
    print('BOUNDARY',len(src),len(keys)-len(src),len(idx),f,flush=True)
    arrays=dict(body_ids=a.ids[idx],types=kind,side=side,receptor_ids=a.ids[src],elev_deg=elev)
    for tag in ('intact','held_AXON'):
        if tag=='held_AXON':
            # Every pair belongs to one role. Zero the phasic derivatives
            # only. Keep d, the other derivatives and all tonic terms.
            w=w.copy()
            for name in AXON:
                x,y,_,_=top.operators[top.roles.index(name)]
                w[y,x]=0.
            w.eliminate_zeros()
        v,e,metric=responses(w,d,f,z,src,drive,idx)
        arrays[tag+'_voltage']=v
        arrays[tag+'_numerical_scale']=e
        info=result['variants'][tag]=dict(solve=metric,uniform={},gratings={})
        print('SOLVE',tag,metric,flush=True)
        for typ in TM:
            amp=v[kind==typ,0]
            keep=abs(amp)>e[kind==typ,0]
            info['uniform'][typ]=dict(n=len(amp),resolved=int(keep.sum()),
                  mean_gain=float(abs(amp).mean()),
                  phase_of_mean_deg=float(np.angle(amp.mean(),deg=True)) if keep.any() else None)
        print('UNIFORM',tag,info['uniform'],flush=True)
        for j,period in enumerate(PERIODS):
            where=slice(1+2*j,3+2*j)
            rows=summary(v[:,where],e[:,where],kind,side)
            info['gratings'][str(period)]=rows
            for name,q in rows.items():
                print('PD-ND',tag,period,name,q['cells'],q['positive'],q['negative'],q['uncertain'],
                      q['mean_gap'],q['mean_error_scale'],q['median_f1_index'],flush=True)
    result['wall_s']=perf_counter()-start
    np.savez_compressed(out/'frequency.npz',**arrays)
    (out/'frequency.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
