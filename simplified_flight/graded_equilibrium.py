"""Linear response of the actual graded owners at their dark equilibrium.

Only strictly positive or negative evidence decides a sufficient test.
A failure of the absolute-gain certificate is not evidence of instability.
"""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix,diags,eye
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigs,spsolve,LinearOperator

from .flight_vision import FlightVision
from .live_signed_point import Topology
from .point_frontier import chemistry
from .retinal_vertical import published,GRAPH_ID
from .thermal_escape_replay import A,REST,THRESHOLD,DT_MS,DELAY


def tangent(graph,*,level=None,sensitivity=None):
    """Optional source operating point and relative slope at the original rest.

    The default midpoint Jacobian is preserved. Relative sensitivity multiplies
    the original 1/(4*rise) derivative. Level changes both shunting and driving.
    """
    n=len(graph.ids)
    params={(op[-1]['release_tau_ms'],op[-1]['receptor_tau_ms'],op[-1]['rise_mv'])
            for op in graph.operators}
    if len(params)!=1 or REST>=THRESHOLD:raise ValueError('different linearization')
    release,receptor,rise=params.pop()
    for values in (level,sensitivity):
        if values is not None and (np.shape(values)!=(n,) or not np.isfinite(values).all()
                                   or np.any(values<0.) or np.any(values>1.)):
            raise ValueError('invalid source activation reference')
    if any('source_offsets_mv' in op[-1] for op in graph.operators):
        if level is not None or sensitivity is not None:
            raise ValueError('ambiguous operating point')
        from .lamina_ort import offset_moments
        level=np.full(n,.5)
        sensitivity=np.ones(n)
        assigned=np.zeros(n,bool)
        for x,_,_,config in graph.operators:
            ix=np.unique(x)
            if 'source_offsets_mv' in config:
                if assigned[ix].any():raise ValueError('source has multiple release laws')
                level[ix],sensitivity[ix]=offset_moments(ix,config['source_offsets_mv'],rise)
                assigned[ix]=True
        if any(assigned[x].any() and 'source_offsets_mv' not in config for x,_,_,config in graph.operators):
            raise ValueError('source shared with a midpoint release law')
    resting=np.zeros(n)
    initial=np.zeros(n)
    terms=[]
    for src,dst,counts,config in graph.operators:
        rate=config['max_rate_per_contact_ms']*counts
        emf=config['chloride_mv']-REST
        base=np.bincount(dst,rate*(.5 if level is None else level[src]),minlength=n)
        resting+=base
        initial+=base*emf
        terms.append((src,dst,rate,emf))
    # d[(1-exp(-dt*G))*J/G] at the resting potential.
    h=np.exp(-DT_MS*resting)
    d=A*h
    entries=[]
    for src,dst,rate,emf in terms:
        g=resting[dst]
        f=np.divide(-np.expm1(-DT_MS*g),g,out=np.full_like(g,DT_MS),where=g>0.)
        mean=np.divide(initial[dst],g,out=np.zeros_like(g),where=g>0.)
        effect=f*(emf-mean)+DT_MS*h[dst]*mean
        value=effect*rate*A/(4*rise)
        if sensitivity is not None:value*=sensitivity[src]
        entries.append((dst,src,value))
    y,x,data=(np.concatenate(column) for column in zip(*entries))
    w=coo_matrix((data,(y,x)),shape=(n,n)).tocsr()
    w.eliminate_zeros()
    return d,w,np.exp(-DT_MS/release),np.exp(-DT_MS/receptor)


def mode(d,w,p,r):
    # y_t = p*y_{t-1} + (1-p)*u_t, z_t = r*z_{t-1} + (1-r)*y_{t-D}
    # u_{t+1} = d*u_t + W*z_t. Release slope and passive step are inside W.
    n=len(d)
    width=(2+DELAY)*n
    def op(src):
        v=src.reshape((-1,n))
        nxt=np.empty_like(v)
        nxt[1]=(1-r)*v[-1]+r*v[1]
        nxt[0]=d*v[0]+w@nxt[1]
        nxt[2]=(1-p)*v[0]+p*v[2]
        nxt[3:]=v[2:-1]
        return nxt.ravel()
    mat=LinearOperator((width,width),matvec=op,dtype=np.float64)
    roots,x=eigs(mat,k=1,which='LM')
    q=roots[0]
    residual=np.linalg.norm(op(x[:,0])-q*x[:,0],np.inf)/np.linalg.norm(x[:,0],np.inf)
    return dict(real=float(q.real),imag=float(q.imag),modulus=float(abs(q)),
        period_ms=float(2*np.pi*DT_MS/abs(np.angle(q))) if q.imag else None,
        residual=float(residual),classification='numerical witness only')


def component(d,w,p,r):
    K=diags(1/(1-d))@w
    positive=abs(K)
    with np.errstate(invalid='ignore'):
        witness=spsolve(eye(len(d),format='csr')-positive,np.ones(len(d)))
    upper=None
    if np.isfinite(witness).all() and np.all(witness>0):
        upper=float(np.max((positive@witness)/witness))
    item=dict(internal_edges=w.nnz,negative=int((w.data<0).sum()),
              absolute_row_max=float((positive@np.ones(len(d))).max()),
              weighted_bound=upper)
    if upper is not None and upper<1:
        item.update(result='strict_small_gain',min_margin=float((witness-positive@witness).min()))
    else:
        # A nonnegative loop with a strictly expanding positive vector
        # has a real growing mode. Avoid running a delayed eigensolve if
        # one can show it directly from the zero-frequency matrix.
        lower=None
        if item['negative']==0:
            if len(d)<=2:
                _,vec=np.linalg.eig(positive.toarray())
                wits=abs(vec)
            else:
                _,vec=eigs(positive,k=1,which='LR')
                wits=abs(vec)
            for candidate in wits.T:
                if np.all(candidate>0):
                    val=float(np.min((positive@candidate)/candidate))
                    lower=val if lower is None else max(lower,val)
        if lower is not None and lower>1:
            item.update(result='strict_positive_expansion',lower=lower)
        else:
            item.update(result='signed_or_inconclusive',candidate=mode(d,w,p,r))
    return item


def run():
    root,out=Path('resources'),Path('vertical')
    root.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    a,_,paths,_=published(root)
    _,labels,lock=chemistry(a,root)
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    graph=Topology(a,paths,vision,labels,on_path='relay')
    d,w,p,r=tangent(graph)
    n,part=connected_components(w,directed=True,connection='strong')
    size=np.bincount(part)
    loops=np.union1d(np.flatnonzero(size>1),part[w.diagonal()!=0])
    print('REST_COMPONENTS',n,len(loops),int(size[loops].sum()),int(size.max()),flush=True)
    results=[]
    for chain in loops[np.argsort(-size[loops])]:
        rows=np.flatnonzero(part==chain)
        sub=w[rows][:,rows]
        item=component(d[rows],sub,p,r)
        item.update(cells=len(rows),types=dict(Counter(a.kind[int(a.ids[i])] for i in rows)))
        results.append(item)
        if len(results)==1 or item['result']!='strict_small_gain':
            print('REST_LOOP',item,flush=True)
    verdict=dict(Counter(k['result'] for k in results))
    print('REST_RESULT',verdict,flush=True)
    result=dict(graph=GRAPH_ID,chemistry=lock,graded=graph.owned,dt_ms=DT_MS,delay=DELAY,
                rest=REST,point_threshold=THRESHOLD,summary=verdict,components=results,
                biological_acceptance=False)
    (out/'linear.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
