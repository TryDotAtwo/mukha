"""Passive gap-mixing envelope on recorded, spike-free VS and DNp22 histories.

This is a comparison of discrete models. No fitting of conductances.
"""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .retinal_vertical import published,GRAPH_ID,ARMS
from .thermal_escape_replay import A,THRESHOLD,DT_MS


def leak_floor(a,b,meta):
    # Each release and its temporal filters remain in [0,1]. Two routes
    # are delivered against the same post voltage before either update.
    if b in meta['dn']:
        return A
    types=Counter()
    for x,e,n in a.inputs(b):
        types[a.kind[x]]+=n
    low=1.
    for k in ('T5d','LPi34'):
        # 1-exp(-z) <= min(1,z). Round the bound outwards.
        upper=np.nextafter(DT_MS*meta['rates'][k+'_VS'],np.inf)
        upper=np.nextafter(upper*types[k],np.inf)
        low=np.nextafter(low-min(upper,1.),-np.inf)
    return np.nextafter(A*low,-np.inf)


def hull(v,floor,components):
    # q[k] is the recorded pre-threshold row. Intersecting electrical
    # groups can be embedded in one complete mixing component.
    z=v[:,components]
    f=floor[components]
    lo=hi=z[0]
    bound=np.empty((len(z),len(components)),float)
    bound[0]=hi.max(axis=1)
    for k in range(len(z)-1):
        low=np.nextafter(lo.min(axis=1)[:,None]-z[k],-np.inf)
        high=np.nextafter(hi.max(axis=1)[:,None]-z[k],np.inf)
        # The unperturbed row is included (identity is admissible).
        # low <= 0 <= high. Include negative slopes if allowed by
        # independent conductance ceilings.
        down=np.nextafter(np.minimum(A*low,f*high),-np.inf)
        up=np.nextafter(np.maximum(A*high,f*low),np.inf)
        lo=np.nextafter(z[k+1]+down,-np.inf)
        hi=np.nextafter(z[k+1]+up,np.inf)
        bound[k+1]=hi.max(axis=1)
    if not np.isfinite(bound).all() or np.any(bound<z.max(axis=2)):
        raise ArithmeticError('invalid voltage enclosure')
    return bound


def assess(a,folder,arm):
    meta=json.loads((folder/(arm+'.json')).read_text())
    if meta['arm']!=arm or meta['graph']!=GRAPH_ID:
        raise ValueError('wrong parent')
    ids=meta['vs']+meta['dn']
    side=[a.side[b] for b in ids]
    floor=np.array([leak_floor(a,b,meta) for b in ids])
    components={'all':np.arange(len(ids))[None,:],
                'one_pair':np.array([(i,j) for i,b in enumerate(ids) for j,c in enumerate(ids)
                                     if b in meta['vs'] and c in meta['dn']])}
    if all(s in ('L','R') for s in side):
        for s in sorted(set(side)):
            components[s]=np.flatnonzero(np.array(side)==s)[None,:]
    print('MIXING',arm,'slope floor',floor.min(),'sides',side,flush=True)
    rows={}
    with np.load(folder/(arm+'.npz')) as z:
        if not np.array_equal(z['body'][:len(ids)],ids):
            raise ValueError('channel order')
        for name,entry in meta['sensitivity'].items():
            for scene in ARMS:
                key=name+'_'+scene
                v=z[key][:,:len(ids)]
                if (entry['trials'][scene]['first_difference'] or len(v)!=meta['end'] or
                        not np.isfinite(v).all() or v.max()>THRESHOLD):
                    raise ValueError('need complete subthreshold parent')
                result={}
                for label,idx in components.items():
                    bounds=hull(v,floor,idx)
                    crossing=bounds>THRESHOLD
                    summary=[]
                    for i,part in enumerate(idx):
                        hit=np.flatnonzero(crossing[:,i])
                        summary.append(dict(bodies=[ids[j] for j in part],peak_upper_mv=float(bounds[:,i].max()),
                                  first_unexcluded=int(hit[0]) if len(hit) else None))
                    result[label]=summary
                brief={k:[sum(s['first_unexcluded'] is not None for s in g),len(g),
                         max(s['peak_upper_mv'] for s in g)] for k,g in result.items()}
                rows[key]=result
                print('GAP_BOUND',arm,key,brief,flush=True)
    return dict(ids=ids,sides=side,leak_floors=floor.tolist(),rows=rows)


def run(root,folder,out):
    a,_,_,_=published(root)
    data=dict(graph=GRAPH_ID,threshold=THRESHOLD,leak_ceiling=A,clock='mix at prepare before threshold',
              results={arm:assess(a,folder,arm) for arm in ('sham','warm')})
    out.mkdir(exist_ok=True)
    (out/'passive_gap.json').write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('recorded'),Path('vertical'))
