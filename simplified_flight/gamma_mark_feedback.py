"""Conditional exchange of the two MBON outputs on the actual passing mark probe.

The neural circuit does not see the alternative branch. Reconstruct only
the point inputs of the two teaching cells offline with their observed
time order, delay, refractory loss and reset. Compare to both recordings.
"""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from .gamma_session_check import load,integrate
from .gamma_mark_check import difference
from .teacher_inputs import anatomy,history,DELAY


def readout(path,first,last):
    meta=load(path)
    rows=[]
    for r in meta['segments']:
        if r['end']<=first or r['start']>=last:
            continue
        if r['start']!=first or r['end']>last:
            raise ValueError('misaligned session')
        with np.load(path/r['path'],allow_pickle=False) as f:
            rows.append((f['volts'],f['events']))
        first=r['end']
    if first!=last:
        raise ValueError('missing observations')
    return rows


def stamps(record):
    ts=defaultdict(list)
    for tick,b in record['events']:
        ts[int(b)].append(int(tick))
    return ts


def mix(n,inputs,mbons,own,donor):
    net=np.zeros(n)
    for i,(count,w,_) in inputs.items():
        for t in (donor if i in mbons else own)[i]:
            if t+DELAY<n:
                net[t+DELAY]+=count*w
    (train,trace),=integrate([net])
    return train,net,np.array([u for u,gap in trace])


def main():
    k,e=map(Path,('origin/express','erase'))
    keep,erase=load(k),load(e)
    ctx=keep['context']
    cut,end=keep['start'],keep['end']
    if (ctx!=erase['context'] or keep['monitor_ids']!=erase['monitor_ids']
            or keep['motor_ids']!=erase['motor_ids'] or erase['mark_control']['operation']!='erase'):
        raise ValueError('unmatched sessions')
    prefix=readout(Path('origin/induce'),0,cut)
    records=[history(prefix,readout(folder,cut,end),cut,end,m,False)
             for folder,m in ((k,keep),(e,erase))]
    times=list(map(stamps,records))
    targets=ctx['local']['targets']
    teachers=ctx['local']['teachers']
    cols=keep['monitor_ids']
    def v(branch,b):
        return records[branch]['volts'][:,cols.index(b)]
    changed={b:difference(v(0,b)[cut:],v(1,b)[cut:],cut) for b in cols if not np.array_equal(v(0,b),v(1,b))}
    result={}
    for post,inputs in anatomy('resources/graph.zip',teachers):
        pathways={i:dict(contacts=c,unit=w,kind=label) for i,(c,w,label) in inputs.items() if i in targets}
        variants={}
        # Check both intact histories before drawing inferences from a swap.
        for other,mbon in ((0,0),(1,1),(0,1),(1,0)):
            s,g,z=mix(end,inputs,targets,times[other],times[mbon])
            if other==mbon and (s!=times[other][post] or not np.array_equal(z,v(other,post))):
                raise ArithmeticError(('mismatch at PPL',post,other))
            variants[other,mbon]=(s,g,z)
        def delta(q,r):
            sa,ga,za=variants[q]
            sb,gb,zb=variants[r]
            return dict(input=difference(ga,gb,0),voltage_mv=difference(za,zb,0),
                        first_spike=min(set(sa)^set(sb),default=None))
        key=('keep','erase')
        result[post]=dict(direct=pathways,verified_voltages=2*end,
            spike_ticks={key[a]+'_'+key[b]:[t for t in s if t>=cut] for (a,b),(s,_,_) in variants.items()},
            actual=delta((0,0),(1,1)),
            direct_only={key[a]:delta((a,0),(a,1)) for a in range(2)},
            other_only={key[b]:delta((0,b),(1,b)) for b in range(2)})
    motor=set(keep['motor_ids'])
    summary=dict(graph=ctx['graph'],cut=cut,end=end,delay_ticks=DELAY,teachers=result,
        monitored=len(cols),voltage_changed=changed,foreleg_monitored=len(motor),
        changed_motor_voltages=sorted(set(changed)&motor),
        active_foreleg=sorted(b for b in motor if any(any(t>=cut for t in d[b]) for d in times)),
        conditional=True,physiology_validated=False)
    print(json.dumps(summary,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
