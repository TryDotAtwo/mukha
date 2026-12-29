"""Early motor exclusion for normalized changes to the gamma1 partition."""
import json
from pathlib import Path
import sys

import numpy as np

from .local_expression import compare,PAIRS_SHA
from .pitch_crossed import GRAPH_ID,SUSTAINED,MOTOR_BODIES
from .thermal_escape_replay import DELAY,DT_MS,A,B,C
from .visual_contact_access import checked,contrast
from .visual_kc_sources import bind_recordings


def distances(a,targets,sources):
    # Reverse breadth first traversal. Even an edge with zero current
    # may transmit in this optimistic structural relaxation.
    fringe = set(targets)
    visited = set(fringe)
    result = {}
    hops = 0
    while fringe:
        for j in fringe.intersection(sources):
            result[int(a.ids[j])] = hops
        if len(result)==len(sources):
            break
        incoming = set()
        for j in fringe:
            incoming.update(a.src[a.ptr[j]:a.ptr[j+1]].tolist())
        fringe = incoming-visited
        visited.update(fringe)
        hops += 1
    if not result:
        raise ValueError('disconnected motor readout')
    return result


def partition(folder,a,top,kind,excluded):
    with np.load(checked(folder/'selected_pairs.npz',PAIRS_SHA),allow_pickle=False) as p:
        e,x,y,s,n = (p[k].astype(np.int64) for k in
            ('edge_ids','pre','post','selected_contacts','total_contacts'))
    if (not len(e) or np.any(np.diff(e)<=0) or np.any(s<1) or np.any(s>n)
            or not np.array_equal(x,a.src[e]) or not np.array_equal(n,a.weights[e])
            or not np.array_equal(y,np.searchsorted(a.ptr[1:],e,side='right'))
            or not np.array_equal(top.delivery_graph.csr.data[e],n)
            or set(kind[y])!={'MBON11'} or any(not u.startswith('KC') for u in kind[x])
            or set(y)&excluded or top.continuous[x].any()):
        raise ValueError('unverified point partition')
    return x,y,dict(zip(e,s,strict=True))


def arrivals(a,y,unit,h,n,selected,kind):
    row = []
    for e in range(a.ptr[y],a.ptr[y+1]):
        x = a.src[e]
        w = float(unit[x])
        b = int(a.ids[x])
        if b not in h or w==0.:
            continue
        t = np.array(h[b],np.intp)
        t = t[t+DELAY<n]
        if len(t):
            row.append((kind[x],t,t+DELAY,float(w*a.weights[e]),float(w*selected.get(e,0))))
    return row


def earliest(row,group,start,n,record):
    # Above the original run's unit release is outside this contract.
    net = np.zeros((3,n))
    for k,emission,t,full,part in row:
        net[0,t] += full
        change = part*(emission>=start) if k in group else 0.
        net[1,t] += full-np.maximum(change,0.)
        net[2,t] += full-np.minimum(change,0.)
    base,lo,hi = compare(net)
    if base[0]!=record:
        raise ArithmeticError('changed reference spike train')
    diff = set(record)^set(lo[0]) | (set(record)^set(hi[0]))
    return min(diff,default=None)


def run(root,folder):
    (left,right,histories,a,top,unit,labels,kind,superclass,
     excluded,point,external,nonpoint) = bind_recordings(root,folder)
    if min(A,B,C)<=0 or DELAY<1:
        raise ValueError('nonmonotone or instantaneous model')
    n = left['end_tick']
    pre,post,selected = partition(folder,a,top,kind,excluded)
    destinations = {a.lookup[b] for b in MOTOR_BODIES}
    if destinations&excluded:
        raise ValueError('expected only point readers')
    outputs = sorted(set(map(int,post)))
    hops = distances(a,destinations,outputs)
    deadline = contrast(MOTOR_BODIES,histories)['first_difference']
    if not deadline:
        raise ValueError('no distinguishing motor event')
    report = dict(graph=GRAPH_ID,model=left['model'],source=SUSTAINED,dt_ms=DT_MS,
                  mask=PAIRS_SHA,motor=list(MOTOR_BODIES),first_motor=deadline,
                  lower_hops=hops,edge_delay=DELAY,groups={})
    groups = {k:{k} for k in sorted(set(kind[pre]))}
    groups.update(visual={'KCg-d','KCab-p'},all=set(kind[pre]))
    rows = {(j,y):arrivals(a,y,unit,h,n,selected,kind)
            for j,h in enumerate(histories) for y in outputs}
    for name,group in groups.items():
        take = np.isin(kind[pre],list(group))
        ids = np.unique(a.ids[pre[take]])
        info = contrast(ids,histories)
        d = info['first_difference']
        case = dict(cells=info,pairs=int(take.sum()),subtypes=sorted(group))
        for key,start in [('prior',0),('after_difference',int(d[0]) if d else n)]:
            poses = {}
            for j,(meta,h) in enumerate(zip((left,right),histories,strict=True)):
                change = {int(a.ids[y]):earliest(rows[j,y],group,start,n,h.get(int(a.ids[y]),[]))
                          for y in outputs}
                first = min((x for x in change.values() if x is not None),default=None)
                motor = first+min(hops.values())*DELAY if first is not None else None
                poses[meta['name']] = dict(row_changes=change,earliest=first,
                      motor_lower_tick=motor,excluded_at_first_motor=motor is None or motor>deadline[0])
            case[key] = dict(start=start,poses=poses)
        report['groups'][name] = case
    return report


if __name__=='__main__':
    root,folder,path = map(Path,sys.argv[1:])
    d = run(root,folder)
    path.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print('motor',d['first_motor'],'hops',d['lower_hops'])
    for name,c in d['groups'].items():
        print(name,c['pairs'],c['cells']['first_difference'],
              [[(x['earliest'],x['motor_lower_tick']) for x in c[key]['poses'].values()]
               for key in ('prior','after_difference')])
