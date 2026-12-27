"""Decomposition of the recorded, per-cell preferred-minus-null gap."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import json
import numpy as np


def explain(v,b,ev,eb):
    # b is the axon-held solution. r includes every return order.
    r=v-b
    total=abs(v).sum(axis=1)
    def gap(power):
        return np.divide(power[:,0]-power[:,1],total,out=np.zeros_like(total),where=total>0)
    terms=np.stack([gap(abs(b)**2),gap(abs(r)**2),gap(2*(b.conj()*r).real)],axis=1)
    g=abs(v[:,0])-abs(v[:,1])
    keep=abs(b).sum(axis=1)>eb.sum(axis=1)
    diff=(abs(r)>ev+eb).any(axis=1)
    n=len(g)
    return dict(n=n,base_resolved=int(keep.sum()),return_resolved=int(diff.sum()),
           intact_both_zero=int((total==0).sum()),mean_gap=float(g.mean()),
           unresolved_base_gap=float(g[~keep].sum()/n),resolved_base_gap=float(g[keep].sum()/n),
           omit_one_range=[float((g.sum()-x)/(n-1)) for x in (g.max(),g.min())],
           avg_terms=terms.mean(axis=0).astype(float).tolist(),
           max_abs_closure=float(abs(terms.sum(axis=1)-g).max())),terms.astype(float)


def run():
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    with ZipFile('input.zip') as raw:
        meta=json.loads(raw.read('vertical-frequency/frequency.json'))
        with np.load(BytesIO(raw.read('vertical-frequency/frequency.npz')),allow_pickle=False) as a:
            z=dict(a)
    arrays={}
    analysis={}
    for j,period in enumerate(meta['periods_deg']):
        item=analysis[str(period)]={}
        for kind,sign in meta['preferred'].items():
            if kind[:2] not in ('T4','T5'):continue
            c=np.array([1,2])+2*j
            if sign<0:c=c[::-1]
            for side in sorted(set(z['side'][z['types']==kind])):
                key=kind+'_'+side
                i=np.flatnonzero((z['types']==kind)&(z['side']==side))
                v,b,ev,eb=(z[tag+'_'+field][i][:,c] for field in ('voltage','numerical_scale')
                           for tag in ('intact','held_AXON'))
                q,terms=explain(v.astype(np.clongdouble),b.astype(np.clongdouble),ev,eb)
                arrays[key+'_body']=z['body_ids'][i]
                arrays[key+'_'+str(period)]=terms
                item[key]=q
                print('GAP',period,key,json.dumps(q))
    info=dict(graph=meta['graph'],frequency_hz=meta['frequency_hz'],terms=[
        'held squared','return squared','twice real cross product'],
        units='mV per mV after division by intact cellwise amplitude sum',summaries=analysis)
    np.savez_compressed(out/'power.npz',**arrays)
    (out/'power.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
