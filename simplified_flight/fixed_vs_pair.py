"""Fixed passive two-cell mixing, with a continuous conductance interval."""
import json
from pathlib import Path

import numpy as np
from numba import njit

from .thermal_escape_replay import A, THRESHOLD
from .retinal_vertical import GRAPH_ID


@njit
def enclose(q,p,j,floor,lo,hi):
    # Independent upper displacements at VS p and DN j. A passive
    # equal-capacitance pair averages with weight a in [lo,hi].
    # Both postsynaptic slopes are nonnegative, so this update is monotone.
    u=0.
    v=0.
    peak=max(q[0,p],q[0,j])
    for t in range(len(q)-1):
        du=np.nextafter(np.nextafter(q[t,j]-q[t,p],np.inf)+v,np.inf)
        dv=np.nextafter(np.nextafter(q[t,p]-q[t,j],np.inf)+u,np.inf)
        # For a fixed interval, maximize each linear exchange at an endpoint.
        gu=np.nextafter(du-u,np.inf)
        gv=np.nextafter(dv-v,np.inf)
        eu=np.nextafter(u+np.nextafter(max(lo*gu,hi*gu),np.inf),np.inf)
        ev=np.nextafter(v+np.nextafter(max(lo*gv,hi*gv),np.inf),np.inf)
        u=np.nextafter(max(A*eu,floor*eu),np.inf)
        v=np.nextafter(A*ev,np.inf)
        peak=max(peak,np.nextafter(q[t+1,p]+u,np.inf),np.nextafter(q[t+1,j]+v,np.inf))
    return peak


def cover(q,p,j,floor):
    # Only subdivide an unresolved interval. If even at a single a the
    # envelope cannot decide, no partition of a will prove this pair.
    stack=[(0.,.5)]
    passed=[]
    while stack:
        lo,hi=stack.pop()
        y=enclose(q,p,j,floor,lo,hi)
        if not np.isfinite(y):
            raise ArithmeticError('nonfinite comparison')
        if y<=THRESHOLD:
            passed.append((lo,hi,y))
            continue
        mid=(lo+hi)/2
        single=enclose(q,p,j,floor,mid,mid)
        if single>THRESHOLD or mid in (lo,hi):
            return dict(excluded=False,interval=[lo,hi],at=mid,upper_mv=single)
        stack.extend(((lo,mid),(mid,hi)))
    return dict(excluded=True,certificate=sorted(passed),upper_mv=max(p[2] for p in passed))


def run(folder,out):
    envelope=json.loads((folder/'passive_gap.json').read_text())
    if envelope['graph']!=GRAPH_ID or envelope['leak_ceiling']!=A or envelope['threshold']!=THRESHOLD:
        raise ValueError('different parent')
    report={}
    for arm,record in envelope['results'].items():
        with np.load(folder/(arm+'.npz')) as z:
            ids=record['ids']
            if min(record['leak_floors'])<0 or not np.array_equal(z['body'][:len(ids)],ids):
                raise ValueError('unconfirmed contraction')
            for key,group in record['rows'].items():
                pending=[g['bodies'] for g in group['one_pair'] if g['first_unexcluded'] is not None]
                if not pending:
                    continue
                q=z[key]
                rows=[]
                for a,b in pending:
                    i,j=ids.index(a),ids.index(b)
                    if record['leak_floors'][j]!=A:
                        raise ValueError('DN needs uncoupled leak')
                    result=cover(q,i,j,record['leak_floors'][i])
                    rows.append(dict(vs=a,dn=b,**result))
                report[arm+'_'+key]=rows
                print('FIXED_PAIR',arm,key,'open before',len(rows),'still open',
                      sum(not x['excluded'] for x in rows),
                      'peak bound',max(r['upper_mv'] for r in rows),
                      'intervals',sum(len(x.get('certificate',[])) for x in rows),flush=True)
    out.mkdir(exist_ok=True)
    (out/'fixed_pair.json').write_text(json.dumps(dict(graph=GRAPH_ID,refined=report),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(Path('recorded'),Path('vertical'))
