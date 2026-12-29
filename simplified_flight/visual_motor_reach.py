"""Bound spike differences from selected releases until a motor deadline.

Work only on the causal descendants that still have time to affect a
reader. This is a verification relaxation over the archived computation.
It never supplies a trajectory or a command to the pilot.
"""
from pathlib import Path
import sys
import json
import numpy as np
from numba import njit

from .thermal_escape_replay import REST,RESET,A,B,C,DT_MS,DELAY,REFRACTORY,THRESHOLD
from .visual_kc_sources import bind_recordings
from .visual_contact_access import contrast
from .visual_motor_prefix import MOTOR_BODIES,GRAPH_ID,PAIRS_SHA,SUSTAINED,partition


@njit
def latest(ptr,src,motors,deadline):
    """Count every published edge, even zero current and graded routes."""
    n = len(ptr)-1
    queue = np.empty(n,np.int64)
    result = np.full(n,-1,np.int64)
    end = len(motors)
    queue[:end] = motors
    for y in motors:
        result[y] = deadline
    i = 0
    while i<end:
        y = queue[i]
        i += 1
        until = result[y]-DELAY
        if until<0:
            continue
        for e in range(ptr[y],ptr[y+1]):
            x = src[e]
            if result[x]<0:
                result[x] = until
                queue[end] = x
                end += 1
    return result


def pack(a,h,stop):
    rows = np.zeros(len(a.ids)+1,np.int64)
    values = []
    for i,b in enumerate(a.ids):
        for t in h.get(int(b),()):
            if t<stop:
                values.append(t)
        rows[i+1] = len(values)
    return rows,np.asarray(values,dtype=np.int64)


@njit
def point_inputs(y,end,ptr,src,weights,unit,selected,op,ot,may,early,origin):
    """Accumulate one row in ascending original CSR order.

    Each uncertain pre-event can be absent or present. Its contribution
    is bounded once, even when it was present in the reference.
    """
    reference = np.zeros(end)
    low = np.zeros(end)
    high = np.zeros(end)
    for e in range(ptr[y],ptr[y+1]):
        x = src[e]
        w = unit[x]
        if w==0. or weights[e]==0:
            continue
        full = w*weights[e]
        cut = full + (w*selected[e])*(-1.)
        lo,hi = min(cut,full),max(cut,full)
        for i in range(op[x],op[x+1]):
            u = ot[i]
            t = u+DELAY
            if t>=end:
                break
            reference[t] += full
            if u>=early[x] and may[x,u-origin]:
                continue
            low[t] += lo
            high[t] += hi
        for u in range(early[x],end-DELAY):
            if may[x,u-origin]:
                low[u+DELAY] += min(0.,lo)
                high[u+DELAY] += max(0.,hi)
    return reference,low,high


@njit
def bounds(y,end,op,ot,reference,low,high):
    """Enclose free states separately from the queue of possible resets.

    A firing branch clears charge and trace and drops this arrival. The
    free branch can receive the arrival but cannot exceed threshold.
    """
    uncertain = np.zeros(end,np.bool_)
    releases = np.zeros(end+REFRACTORY,np.bool_)
    releases[0] = True
    last_ready = 0
    free = False
    vl,vh,gl,gh = REST,REST,0.,0.
    v,g,ready = REST,0.,0
    k = op[y]
    for t in range(end):
        base_spike = k<op[y+1] and ot[k]==t
        if base_spike:
            k += 1
        emitted = False
        if t>=ready:
            v = REST+A*(v-REST)+C*g
            if v>THRESHOLD:
                v,g,ready = RESET,0.,t+REFRACTORY
                emitted = True
            else:
                g = B*g+reference[t]
        if emitted!=base_spike:
            raise ArithmeticError('reference changed on reached point row')

        refractory = last_ready>t
        if releases[t]:
            if free:
                vl,vh = min(vl,REST),max(vh,REST)
                gl,gh = min(gl,0.),max(gh,0.)
            else:
                vl,vh,gl,gh = REST,REST,0.,0.
                free = True
        can_fire = False
        if free:
            vl = REST+A*(vl-REST)+C*gl
            vh = REST+A*(vh-REST)+C*gh
            can_fire = vh>THRESHOLD
            if can_fire:
                last_ready = t+REFRACTORY
                releases[last_ready] = True
            free = vl<=THRESHOLD
            if free:
                vh = min(vh,THRESHOLD)
                gl,gh = B*gl+low[t],B*gh+high[t]
        can_skip = refractory or free
        if (base_spike and not can_fire) or (not base_spike and not can_skip):
            raise ArithmeticError('missing reference branch')
        uncertain[t] = can_fire and can_skip
    return uncertain


@njit
def advance(active,until,ptr,src,weights,unit,selected,op,ot,may,early,origin,
            boundary,out_ptr,out_dst,arrived,seen):
    changed = np.zeros(len(early),np.bool_)
    changed_rows,added = 0,0
    for y in active:
        end = until[y]+1
        if end<=origin:
            continue
        seen[y] = True
        if boundary[y]:
            t0 = max(arrived[y],origin)
            if t0>=early[y] or t0>=end:
                continue
            added += min(early[y],end)-t0
            early[y] = t0
            may[y,t0-origin:end-origin] = True
        else:
            net,lo,hi = point_inputs(y,end,ptr,src,weights,unit,selected,op,ot,may,early,origin)
            possible = bounds(y,end,op,ot,net,lo,hi)
            fresh = False
            for t in range(end):
                if possible[t]:
                    if t<origin:
                        raise ArithmeticError('earlier than first possible change')
                    if not may[y,t-origin]:
                        added += 1
                        may[y,t-origin] = True
                        early[y] = min(early[y],t)
                        fresh = True
            if not fresh:
                continue
        changed_rows += 1
        reach = early[y]+DELAY
        for i in range(out_ptr[y],out_ptr[y+1]):
            dest = out_dst[i]
            if reach<=until[dest]:
                changed[dest] = True
                arrived[dest] = min(arrived[dest],reach)
    return np.flatnonzero(changed),changed_rows,added


def traverse(a,top,kind,unit,excluded,h,decision,pre,post,selection,tag):
    deadline = decision[0]
    stop = deadline+1
    reader = np.array([a.lookup[b] for b in MOTOR_BODIES],np.int64)
    ids = np.flatnonzero(np.isin(kind[pre],tag)) if tag else np.arange(len(pre))
    edges = np.array(sorted(selection),np.int64)[ids]
    assert np.array_equal(pre[ids],a.src[edges])
    active = np.unique(post[ids])
    origin = min(t for j in pre[ids] for t in h.get(int(a.ids[j]),()))+DELAY+1
    if origin>deadline or not (REST==RESET and min(A,B,C)>0 and REFRACTORY>0):
        raise ValueError('requires a nontrivial prefix and monotone point dynamics')
    until = latest(a.ptr,a.src,reader,deadline)
    boundary = np.zeros(len(a.ids),bool)
    boundary[list(excluded)] = True
    for x,_,_,_ in top.operators:
        boundary[x] = True
    boundary[top.l2_return[1]] = True
    if boundary[np.r_[active,reader]].any():
        raise ValueError('requires interior point readout')
    rows,ticks = pack(a,h,stop)
    selected = np.zeros(len(a.src),np.int32)
    selected[edges] = [selection[e] for e in edges]
    g = top.delivery_graph.csr
    outgoing = g.tocsc()
    if outgoing.nnz!=len(a.src) or not np.array_equal(g.indices,a.src) or not np.array_equal(g.indptr,a.ptr):
        raise ValueError('structural edge lost')
    may = np.zeros((len(a.ids),stop-origin),bool)
    early = np.full(len(a.ids),stop,np.int64)
    arrived = np.full_like(early,stop)
    seen = np.zeros(len(early),bool)
    steps = []
    while len(active):
        size = len(active)
        active,changed,fresh = advance(active,until,a.ptr,a.src,g.data,unit,selected,
                rows,ticks,may,early,origin,boundary,outgoing.indptr,outgoing.indices,arrived,seen)
        info = dict(work=size,widened=changed,added=fresh,possible_cells=int((early<stop).sum()),
                    possible_boundary=int((boundary & (early<stop)).sum()),
                    motor_slots=int(may[reader].sum()))
        print(info,flush=True)
        steps.append(info)
        if info['motor_slots']:
            break

    def uncertainty(indices):
        return {int(a.ids[x]):(np.flatnonzero(may[x])+origin).tolist() for x in indices}

    count = {}
    for y in np.flatnonzero(early<stop):
        key = kind[y] or 'unlabelled'
        count[key] = count.get(key,0)+1
    return dict(origin=origin,stop=stop,steps=steps,changed_by_type=count,
          checked_point_rows=int((seen & ~boundary).sum()),
          boundary_touched=int((seen & boundary).sum()),
          point_reference_events=sum(int(np.count_nonzero(ticks[rows[j]:rows[j+1]]<=until[j]))
                                  for j in np.flatnonzero(seen & ~boundary)),
          targets=uncertainty(np.unique(post[ids])),motor=uncertainty(reader),
          excluded=bool(not len(active) and not may[reader].any()))


def run(root,folder):
    (left,right,histories,a,top,unit,labels,kind,superclass,
     excluded,point,external,nonpoint) = bind_recordings(root,folder)
    pre,post,selected = partition(folder,a,top,kind,excluded)
    deadline = contrast(MOTOR_BODIES,histories)['first_difference']
    tag = ['KCg-d','KCab-p']
    outcome = traverse(a,top,kind,unit,excluded,histories[0],deadline,pre,post,selected,tag)
    return dict(graph=GRAPH_ID,archive=SUSTAINED,pose=left['name'],model=left['model'],
                dt_ms=DT_MS,mask=PAIRS_SHA,groups=tag,first_difference=deadline,**outcome)


if __name__=='__main__':
    root,folder,path = map(Path,sys.argv[1:])
    d = run(root,folder)
    path.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print('result',d['pose'],d['excluded'],d['checked_point_rows'],d['point_reference_events'],
          d['targets'],d['motor'])
