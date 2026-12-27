"""Quadratic direction selectivity at the registered R1-6 voltage boundary."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.special import hyp1f1

from .bilateral_vertical import POLARITY,AXON
from .retinal_vertical import GRAPH_ID,published
from .point_frontier import chemistry
from .live_signed_point import Topology
from .relay_operating import traces
from .thermal_escape_replay import A,REST,DT_MS,DELAY
from .graded_equilibrium import tangent
from .column_rays import read_map
from .lamina_ort import offset_groups
from .vertical_frequency import WATCH

TERMS=('release_curvature','voltage_shunt','joint_conductance')
# Cardinal fundamentals only. The 25-degree case connects to the F1 result.
STIMULI=[(2.25*8,1000/(8*step)) for step in (40.,160.)]+[(25.,1.)]


def routes(top):
    n=len(top.ids)
    level=np.full(n,.5)
    rise=top.operators[0][-1]['rise_mv']
    slope=np.full(n,1/(4*rise))
    curve=np.zeros(n)
    rows=[]
    for x,y,count,cfg in top.operators:
        if cfg['rise_mv']!=rise:raise ValueError('different source functions')
        if 'source_offsets_mv' in cfg:
            ix=np.unique(x)
            for j,dv in offset_groups(ix,cfg['source_offsets_mv']):
                q=.5+.5*np.tanh(.5*dv/rise)
                level[ix[j]]=q.mean()
                slope[ix[j]]=(q*(1-q)).mean()/rise
                curve[ix[j]]=(q*(1-q)*(1-2*q)).mean()/rise**2
        rate=count*cfg['max_rate_per_contact_ms']
        rows.append((y,x,rate,rate*(cfg['chloride_mv']-REST)))
    y,x,b,k=(np.concatenate(v) for v in zip(*rows))
    B,K=[coo_matrix((v,(y,x)),shape=(n,n)).tocsr() for v in (b,k)]
    return B,K,level,slope,curve


def ancestors(b,src,watch):
    active=np.zeros(b.shape[0],bool)
    fixed=np.zeros_like(active)
    fixed[src]=True
    if fixed[watch].any():raise ValueError('clamp intersects observers')
    frontier=watch
    while len(frontier):
        active[frontier]=True
        parents=np.unique(b[frontier].indices)
        frontier=parents[~active[parents]&~fixed[parents]]
    return np.flatnonzero(active)


def stats(out,v,kind,side):
    rows={}
    for typ,sign in POLARITY.items():
        for s in sorted(set(side[kind==typ])):
            select=(kind==typ)&(side==s)
            delta=sign*(out[select,0]-out[select,1])
            f1=sign*(abs(v[select,0])-abs(v[select,1]))
            gap=delta.sum(axis=-1)
            rows[typ+'_'+s]=dict(n=len(gap),mean_gap=float(gap.mean()),
                median_gap=float(np.median(gap)),positive_raw=int((gap>0).sum()),
                mean_terms=dict(zip(TERMS,delta.mean(axis=0).tolist())),
                mean_f1_gap=float(f1.mean()))
    return rows


def solve(top,w,d,p,r,src,elev,watch,kind,side,arrays):
    B,K,level,slope,curve=routes(top)
    ix=ancestors(B,src,watch)
    col=np.r_[ix,src]
    obs=np.searchsorted(ix,watch)
    n=len(ix)
    # Compute the operating point once, including the path held in the control.
    G=(B@level)[ix]
    J=(K@level)[ix]
    h=np.exp(-DT_MS*G)
    # L^(k)(G) = integral_0^dt (-s)^k exp(-G*s) ds, including G=0.
    L,L1,L2=[(-1)**k*DT_MS**(k+1)*hyp1f1(k+1,k+2,-DT_MS*G)/(k+1)
             for k in range(3)]
    variants={}
    for tag in ('intact','held_AXON'):
        if tag=='held_AXON':
            for name in AXON:
                x,y,_,_=top.operators[top.roles.index(name)]
                for t in (w,B,K):t[y,x]=0.
            for t in (w,B,K):t.eliminate_zeros()
        b,k,W=(m[ix][:,col] for m in (B,K,w))
        D=W[:,:n].tocsc()
        source=W[:,n:]
        jac=A*(diags(L)@k+diags(L1*J)@b)@diags(slope[col])
        err=float(abs(W-jac).max())
        dc=diags(1-d[ix],format='csc')-D
        dc_lu=splu(dc)
        # Positive diagonal dominance witness of the steady-state feedback.
        contrast=diags(1-d[ix],format='csc')-abs(D)
        q=splu(contrast).solve(np.ones(n))
        margin=contrast@q
        if not np.all((q>0)&(margin>0)):raise ArithmeticError('no DC stability witness')
        info=variants[tag]=dict(unknowns=n,max_abs_jacobian_gap=err,
            min_dominance_margin=float((margin/q).min()),stimuli=[])
        print('RECT JAC',tag,n,err,info['min_dominance_margin'],flush=True)
        for num,(period,hz) in enumerate(STIMULI):
            z=np.exp(2j*np.pi*hz*DT_MS/1000)
            f=z**(-DELAY)*(1-p)*(1-r)/((1-p/z)*(1-r/z))
            up=np.exp((-2j*np.pi/period)*elev)
            boundary=np.stack((up,up.conjugate()),axis=1)
            matrix=diags(z-d[ix],format='csc')-f*D
            rhs=f*(source@boundary)
            u=splu(matrix).solve(rhs)
            U=np.vstack((u,boundary))
            channel=f*slope[col,None]*U
            g,j=b@channel,k@channel
            dc_release=curve[col,None]*abs(U)**2/4
            gc,jc=b@dc_release,k@dc_release
            shifts=np.stack((L[:,None]*jc+(L1*J)[:,None]*gc,
                -DT_MS*h[:,None]*(g*u.conj()).real/2,
                L1[:,None]*(g*j.conj()).real/2+(L2*J)[:,None]*abs(g)**2/4),axis=2)
            # The recurrence maps end voltage to the next prepared voltage by A.
            # Its DC source carries A, and conversion back to end voltage divides by A.
            y=shifts.reshape(n,-1)
            end=dc_lu.solve(y)
            out=end[obs].reshape(len(watch),2,len(TERMS))
            v=(z/A)*u[obs]
            if not np.isfinite(end).all() or not np.isfinite(U).all():
                raise ArithmeticError('nonfinite voltage')
            arrays[f'{tag}_{num}_dc_terms']=out
            arrays[f'{tag}_{num}_f1']=v
            residual=abs(dc@end-y)
            scale=q[obs].max()*np.max(residual/margin[:,None])
            rows=stats(out,v,kind,side)
            info['stimuli'].append(dict(period_deg=period,frequency_hz=hz,
                max_abs_f1_residual=float(abs(matrix@u-rhs).max()),
                max_abs_dc_residual=float(residual.max()),
                residual_only_scale=float(scale),rows=rows))
            print('RECT SOLVE',tag,num,scale,flush=True)
            for name,a in rows.items():
                print('RECT',tag,num,name,a['n'],a['positive_raw'],a['mean_f1_gap'],
                      a['mean_gap'],a['median_gap'],*a['mean_terms'].values(),flush=True)
    return variants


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
    d,w,p,r=tangent(top)
    arrays=dict(body_ids=a.ids[idx],types=kind,side=side,receptor_ids=a.ids[src],elev_deg=elev)
    result=dict(graph=GRAPH_ID,nodes=len(d),pairs=len(a.weights),graded=top.owned,chemistry=lock,
        boundary='infinitesimal R1-6 prepared voltage amplitude in mV, registered rays',
        output='end step mV per mV squared for DC, end step mV per mV for F1',
        registered=len(src),unregistered=len(keys)-len(src),order=['up','down'],
        terms=TERMS,delay_ticks=DELAY,dt_ms=DT_MS,preferred=POLARITY,
        biological_acceptance=False,variants=solve(top,w,d,p,r,src,elev,idx,kind,side,arrays))
    result['wall_s']=perf_counter()-start
    np.savez_compressed(out/'rectification.npz',**arrays)
    (out/'rectification.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
