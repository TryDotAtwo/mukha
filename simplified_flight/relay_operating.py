"""Bound both graded components using the measured voltage coordinates conditionally."""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import eigs
from reference.t4_current_limit import get,rows
from .retinal_vertical import GRAPH_ID,published
from .flight_vision import FlightVision
from .thermal_escape_replay import REST,DT_MS,DELAY
from .live_signed_point import Topology
from .point_frontier import chemistry
from .graded_equilibrium import tangent


FAMILIES=('Mi1','Tm3')


def traces():
    book=get(5)
    for key,title in [('on','Fig. 3a, left (on)'),('off','Fig. 3a, right (off)')]:
        header,data=rows(book[title],1)
        result={}
        for f in FAMILIES:
            ix=[i for i,x in enumerate(header[0]) if x and x.startswith(f+'-')]
            if not ix or not np.isfinite(data[:,ix]).all():raise ValueError(f)
            result[f]=data[:,ix]
        yield key,data[:,0],result


def moments(x,rise,average):
    if average=='voltage':x=x.mean(axis=1,keepdims=True)
    elif average!='release':raise ValueError('wrong aggregation')
    p=.5+.5*np.tanh(.5*(x-REST)/rise)
    return np.column_stack((p.mean(axis=1),(4*p*(1-p)).mean(axis=1)))


def certificate(d,w,block,lamina):
    k=diags(1/(1-d[block]))@abs(w[block][:,block])
    first=lamina[block]
    if k[first][:,first].nnz or first.all() or not first.any():raise ValueError('nonzero L1 diagonal block')
    other=~first
    op=(k[other][:,other]+k[other][:,first]@k[first][:,other]).tocsr()
    _,v=eigs(op,k=1,which='LR',v0=np.ones(op.shape[0]))
    q=np.abs(v[:,0])
    if not np.isfinite(q).all() or not (q>0).all():raise ArithmeticError('no positive vector')
    ratio=(op@q)/q
    return dict(lo=float(ratio.min()),hi=float(ratio.max()),certified=bool(ratio.max()<1.))


def run():
    root,out=Path('resources'),Path('vertical')
    root.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    prior=Path('parent/graded-dark')
    lin=json.loads((prior/'dark.json').read_text())
    a,_,paths,_=published(root)
    _,labels,_=chemistry(a,root)
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    top=Topology(a,paths,vision,labels,on_path='relay')
    if (lin['graph'],lin['graded_pairs'],lin['dt_ms'],lin['delay'])!=(GRAPH_ID,top.owned,DT_MS,DELAY):
        raise ValueError('different calculation')
    kinds=np.array([a.kind[int(x)] for x in a.ids])
    blocks=[]
    with np.load(prior/'dark.npz',allow_pickle=False) as z:
        for j in range(len(lin['components'])):
            b=np.array([a.lookup[int(x)] for x in z[f'body_{j}']])
            if set(kinds[b])!={'L1',*FAMILIES}:raise ValueError('different relay')
            blocks.append(b)
    lamina=kinds=='L1'
    rise,={op[-1]['rise_mv'] for op in top.operators}
    def compare(level=None,sensitivity=None):
        d,w,_,_=tangent(top,level=level,sensitivity=sensitivity)
        return [certificate(d,w,b,lamina) for b in blocks]
    baseline=compare()
    threshold=1/max(q['hi'] for q in baseline)
    delta=2.*rise*np.arccosh(1/np.sqrt(min(threshold,1.)))
    print('OPERATING_BOUND',baseline,threshold,delta)
    data={}
    detail={}
    for name,time,signals in traces():
        data[name+'_time_s']=time
        for avg in ['voltage','release']:
            label=name+'_'+avg
            m={f:moments(x,rise,avg) for f,x in signals.items()}
            for f,item in m.items():data[label+'_'+f]=item
            bound=np.maximum.reduce([item[:,1] for item in m.values()])<threshold
            rec=detail[label]=dict(samples=len(time),sufficient_at_fixed_level=int(bound.sum()))
            print('SNAPSHOT_COUNT',label,len(time),int(bound.sum()))
            for k,edge in [(0,'first'),(-1,'last')]:
                s=np.ones(len(kinds))
                b=np.full(len(kinds),.5)
                seq={}
                for f,x in signals.items():
                    use=kinds==f
                    b[use]=m[f][k,0]
                    s[use]=m[f][k,1]
                    seq[f]=dict(columns=x.shape[1],mean_mV=float(x[k].mean()),
                                release=float(m[f][k,0]),relative_slope=float(m[f][k,1]))
                fixed=compare(None,s)
                coupled=compare(b,s)
                rec[edge]=dict(inputs=seq,fixed_tonic=fixed,operating_tonic=coupled)
                print('SNAPSHOT',label,edge,[m[f][k].tolist() for f in FAMILIES],
                      *[[x['hi'] for x in result] for result in (fixed,coupled)],flush=True)
    summary=dict(graph=GRAPH_ID,graded=top.owned,rest=REST,rise=rise,baseline=baseline,
        common_gain_sufficient_below=threshold,uniform_offset_sufficient_above_mV=float(delta),
        landmarks=detail,activation_columns=['release','slope_over_original'],biological_acceptance=False)
    np.savez_compressed(out/'operating.npz',**data)
    (out/'operating.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
