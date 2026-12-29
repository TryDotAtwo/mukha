"""Branch on possible MBON spike times, preserving each recurrent point history.

Stop a branch on the first unsupported channel that could still
influence the deadline. This computes an outer set, never a flight.
"""
from itertools import product
from pathlib import Path
import json
import sys
import numpy as np
from numba import njit

from .visual_motor_reach import (MOTOR_BODIES,GRAPH_ID,PAIRS_SHA,SUSTAINED,DT_MS,DELAY,
          A,B,C,REFRACTORY,REST,RESET,THRESHOLD,contrast,bind_recordings,partition,latest,pack)


@njit
def drive(y,stop,ptr,src,weights,unit,begin,finish,ticks):
    net = np.zeros(stop)
    for e in range(ptr[y],ptr[y+1]):
        x = src[e]
        w = unit[x]*weights[e]
        if not w:
            continue
        for j in range(begin[x],finish[x]):
            at = ticks[j]+DELAY
            if at>=stop:
                break
            net[at] += w
    return net


@njit
def point(net):
    v,g,r = REST,0.,0
    fired = np.zeros(len(net),np.bool_)
    for t in range(len(net)):
        if t<r:
            continue
        v = REST+A*(v-REST)+C*g
        if v>THRESHOLD:
            fired[t] = True
            v,g,r = RESET,0.,t+REFRACTORY
        else:
            g = B*g+net[t]
    return fired


@njit
def changed_events(dirty,start,end,until,ptr,src,w,unit,ob,oe,ot,ab,ae,at,validated):
    changes = []
    for y in dirty:
        stop = min(end,until[y]+1)
        if stop<=start:
            continue
        ref = np.zeros(stop,np.bool_)
        for j in range(ob[y],oe[y]):
            if ot[j]>=stop:
                break
            ref[ot[j]] = True
        if not validated[y]:
            n = until[y]+1
            raw = point(drive(y,n,ptr,src,w,unit,ob,oe,ot))
            j = ob[y]
            for t in range(n):
                event = j<oe[y] and ot[j]==t
                if event:
                    j += 1
                if raw[t]!=event:
                    raise ArithmeticError('deterministic reference mismatch',y,t)
            validated[y] = True
        new = point(drive(y,stop,ptr,src,w,unit,ab,ae,at))
        for t in range(start,stop):
            if new[t]!=ref[t]:
                changes.append((y,t))
    return changes


def edited_schedule(changes,static):
    b,e,times = static
    if not changes:
        return static
    begin,finish = b.copy(),e.copy()
    extra = []
    for x,ts in changes.items():
        start = len(times)+len(extra)
        extra.extend(sorted(set(times[b[x]:e[x]])^set(ts)))
        begin[x],finish[x] = start,len(times)+len(extra)
    return begin,finish,np.r_[times,np.asarray(extra,np.int64)]


def inbox_bounds(y,stop,a,unit,selected,actual):
    begin,finish,ticks = actual
    lo,hi = np.zeros((2,stop))
    for e in range(a.ptr[y],a.ptr[y+1]):
        x = a.src[e]
        if begin[x]==finish[x] or not unit[x]:
            continue
        at = ticks[begin[x]:finish[x]]+DELAY
        at = at[at<stop]
        w = float(unit[x])
        full = w*int(a.weights[e])
        cut = full+(w*int(selected.get(e,0)))*(-1.)
        lo[at] += min(full,cut)
        hi[at] += max(full,cut)
    return lo,hi


def branch(y,start,end,until,a,unit,selected,actual):
    """Enclose event times up to the next reset, including possible silence."""
    stop = min(end,until[y]+1)
    if stop<=start:
        return [()]
    begin,finish,ticks = actual
    seq = ticks[begin[y]:finish[y]]
    prev = seq[seq<start]
    ready = int(prev[-1])+REFRACTORY if len(prev) else 0
    lo,hi = inbox_bounds(y,stop,a,unit,selected,actual)
    vl,vh,gl,gh = REST,REST,0.,0.
    possible = []
    for t in range(ready,stop):
        vl,vh = REST+A*(vl-REST)+C*gl,REST+A*(vh-REST)+C*gh
        if vh>THRESHOLD and t>=start:
            possible.append((t,))
        if vl>THRESHOLD:
            return possible
        vh = min(vh,THRESHOLD)
        gl,gh = B*gl+lo[t],B*gh+hi[t]
    possible.append(())
    return possible


def altered(changes,events):
    result = changes.copy()
    for x,t in events:
        result[x] = result.get(x,())+(int(t),)
    return result


def affected(out,unit,changes,until,boundary,targets,start,end):
    dirty = set()
    unknown = None
    for x,tt in changes.items():
        if not unit[x]:
            continue
        s = slice(*out.indptr[x:x+2])
        y = out.indices[s]
        u = np.asarray(tt)+DELAY
        u = u[(u>=start)&(u<end)]
        if len(u):
            t = int(u.min())
            take = y[(out.data[s]!=0)&(until[y]>=t)]
            opaque = take[boundary[take]]
            if len(opaque):
                key = (t,int(opaque[0]),int(x))
                unknown = key if unknown is None else min(unknown,key)
        # A point neuron can retain a voltage change through later blocks.
        arrival = tt[0]+DELAY
        if arrival<end:
            take = y[(out.data[s]!=0)&(until[y]>=max(start,arrival+1))]
            dirty.update(take[~boundary[take]].tolist())
    return np.array(sorted(dirty-targets),np.int64),unknown


def run(root,folder,pose='minus',scope=('KCg-d','KCab-p')):
    (left,right,histories,a,top,unit,labels,kind,superclass,
     excluded,point_ids,external,nonpoint) = bind_recordings(root,folder)
    pre,post,parts = partition(folder,a,top,kind,excluded)
    decision = contrast(MOTOR_BODIES,histories)['first_difference']
    deadline = decision[0]
    h = histories[('minus','plus').index(pose)]
    stop = deadline+1
    rows,ticks = pack(a,h,stop)
    static = rows[:-1],rows[1:],ticks
    readers = np.array([a.lookup[b] for b in MOTOR_BODIES],np.int64)
    until = latest(a.ptr,a.src,readers,deadline)
    take = np.isin(kind[pre],scope) if scope else np.ones(len(pre),bool)
    selected = {e:parts[e] for e in np.array(sorted(parts))[take]}
    targets = sorted(set(map(int,post[take])))
    target_set = set(targets)
    origin = min(t for j in pre[take] for t in h.get(int(a.ids[j]),()))+DELAY+1
    boundary = np.zeros(len(a.ids),bool)
    boundary[list(excluded)] = True
    for x,_,_,_ in top.operators:
        boundary[x] = True
    boundary[top.l2_return[1]] = True
    if (boundary[np.r_[targets,readers]].any() or not (REST==RESET and min(A,B,C)>0)
        or not 0<DELAY<=REFRACTORY or not origin<stop):
        raise ValueError('requires a point target and at most one spike per block')
    csr = top.delivery_graph.csr
    out = csr.tocsc()
    if out.nnz!=len(a.src) or not np.array_equal(csr.indices,a.src) or not np.array_equal(csr.indptr,a.ptr):
        raise ValueError('lost routing order')
    for y in targets:
        if not np.array_equal(csr.data[a.ptr[y]:a.ptr[y+1]],a.weights[a.ptr[y]:a.ptr[y+1]]):
            raise ValueError('a target has a non-point input')
    reference = {y:set(ticks[rows[y]:rows[y+1]].tolist()) for y in targets}
    validated = np.zeros(len(a.ids),bool)
    cases = [{}]
    unresolved = []
    layers = []
    def output(changes):
        return {int(a.ids[i]):dict(cell_type=kind[i],flips=list(v)) for i,v in changes.items()}
    for start in range(origin,stop,DELAY):
        end = min(stop,start+DELAY)
        result = []
        for changes in cases:
            dirty,unknown = affected(out,unit,changes,until,boundary,target_set,start,end)
            if unknown is not None:
                t,dest,source = unknown
                unresolved.append(dict(issue='outside point computation',at=t,
                     source=int(a.ids[source]),target=int(a.ids[dest]),cell_type=kind[dest],
                     flips=output(changes)))
                continue
            actual = edited_schedule(changes,static)
            revised = changed_events(dirty,start,end,until,a.ptr,a.src,csr.data,unit,
                                     *static,*actual,validated)
            continued = altered(changes,revised)
            if set(readers).intersection(continued):
                unresolved.append(dict(issue='possible reader change',flips=output(continued)))
                continue
            choices = []
            for y in targets:
                options = branch(y,start,end,until,a,unit,selected,actual)
                base = {t for t in reference[y] if start<=t<end and t<=until[y]}
                choices.append([[(y,t) for t in sorted(base^set(s))] for s in options])
            for variant in product(*choices):
                result.append(altered(continued,[event for part in variant for event in part]))
        if {} not in result:
            raise ArithmeticError(('lost unaltered control',start))
        info = dict(start=start,stop=end,entered=len(cases),remaining=len(result),
                    unresolved=len(unresolved),checked=int(validated.sum()),
                    maximal_different_cells=max(map(len,result)))
        print(info,flush=True)
        layers.append(info)
        cases = result
    return dict(graph=GRAPH_ID,archive=SUSTAINED,pose=pose,model=left['model'],dt_ms=DT_MS,
                mask=PAIRS_SHA,groups=scope,deadline=decision,steps=layers,
                validated_point_rows=int(validated.sum()),possible_histories=[output(x) for x in cases],
                unresolved=unresolved,excluded=not unresolved)


if __name__=='__main__':
    root,folder,path = map(Path,sys.argv[1:])
    d = run(root,folder)
    path.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print('result',d['pose'],d['excluded'],d['validated_point_rows'],
          len(d['possible_histories']),len(d['unresolved']))
