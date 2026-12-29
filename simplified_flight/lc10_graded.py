"""Reconstruct the graded ancestors of LC10a up to a possible first event.

The outer point history and receptor voltage histories already exist.
No integration of the remaining network or new behavioural trial.
"""
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np

from .joint_graded import JointGraded,opening
from .lamina_ort import LaminaOrt
from .pitch_crossed import GRAPH_ID,SUSTAINED
from .relay_operating import traces
from .thermal_escape_replay import A,B,C,DELAY,DT_MS,REST,RESET,THRESHOLD,REFRACTORY
from .visual_kc_sources import bind_recordings


def select(a,top,kind,monitor,external):
    targets = np.flatnonzero(kind=='LC10a')
    if any(np.isin(x,targets).any() for x,_,_,_ in top.operators):
        raise ValueError('target has a graded output')
    # Include a recorded witness with the same source mechanism. Use
    # the highest number of direct contacts, then the lowest body id.
    i = top.roles.index('Mi1_Tm3_outputs')
    _,dst,m,_ = top.operators[i]
    contacts = np.bincount(dst,weights=m,minlength=len(a.ids))
    eligible = [a.lookup[int(b)] for b in monitor if contacts[a.lookup[int(b)]]]
    if not eligible:
        all_dst = np.concatenate([dst for _,dst,_,_ in top.operators])
        contacts = np.bincount(all_dst,minlength=len(a.ids))
        eligible = [a.lookup[int(b)] for b in monitor if contacts[a.lookup[int(b)]]]
    extra = []
    if eligible:
        extra = [min(eligible,key=lambda y:(-contacts[y],int(a.ids[y])))]
    live = np.zeros(len(a.ids),bool)
    live[targets] = True
    live[extra] = True
    while True:
        before = live.copy()
        for x,y,_,_ in top.operators:
            live[x[live[y]]] = True
        if np.array_equal(before,live):
            break
    actual = np.array(sorted(set(np.flatnonzero(live))-external),np.intp)
    if not len(targets) or np.any(kind[actual]=='TRN_VP2') or top.continuous[targets].any():
        raise ValueError('requires undriven spike targets')
    return targets,actual,live,extra


def channels(operators):
    owners = []
    for src,dst,n,config in operators:
        op = LaminaOrt(src,dst,n,dt_ms=DT_MS,delay_ticks=DELAY,baseline_pre_mv=REST,
                      release_midpoint_mv=REST,**config)
        owners.append((op,op.baseline_delta_mv(np.full(len(op.target_indices),REST))))
    return owners,JointGraded(owners,operators)


def inputs(a,top,unit,cells,pos,events,n):
    # Time-major arrays only for retained targets. Iterate sources in
    # exactly the incoming CSR order used in the original simulation.
    scheduled = np.zeros((n,len(cells)))
    positive = np.zeros((n,len(pos)))
    mapping = {int(i):j for j,i in enumerate(pos)}
    arrivals = {b:np.asarray(t,dtype=np.int64)+DELAY for b,t in events.items()}
    residual = top.delivery_graph.csr.data
    for i,y in enumerate(cells):
        for e in range(a.ptr[y],a.ptr[y+1]):
            x = a.src[e]
            b = int(a.ids[x])
            if b not in arrivals or not unit[x] or not residual[e]:
                continue
            w = float(unit[x])*int(residual[e])
            t = arrivals[b]
            t = t[t<n]
            scheduled[t,i] += w
            if w>0 and i in mapping:
                positive[t,mapping[i]] += w
    return scheduled,positive


def circuit(a,top,kind,mask,offsets):
    active = []
    summary = {}
    for role,(x,y,n,config) in zip(top.roles,top.operators,strict=True):
        take = mask[y]
        if not take.any():
            continue
        x,y,n = x[take],y[take],n[take]
        if role=='Mi1_Tm3_outputs':
            config = dict(config,source_offsets_mv={int(k):tuple(offsets[kind[k]])
                                                    for k in np.unique(x)})
        active.append((x,y,n,config))
        summary[role] = dict(pairs=len(n),contacts=int(n.sum()),sources=len(np.unique(x)))
    return active,summary


def replay(a,top,unit,kind,events,external,record,offsets,archive):
    monitor,eye = record['monitor'],record['receptor_ids']
    voltage,col = record['receptor'],record['volts']
    n = len(voltage)
    retina = np.array([a.lookup[int(b)] for b in eye],np.intp)
    if set(retina)!=external:
        raise ValueError('retinal boundary')
    targets,cells,mask,extra = select(a,top,kind,monitor,external)
    operators,report = circuit(a,top,kind,mask,offsets)
    owners,joint = channels(operators)
    pos = np.searchsorted(cells,targets)
    if not np.array_equal(cells[pos],targets):
        raise ValueError('missing target')
    scheduled,positive = inputs(a,top,unit,cells,pos,events,n)
    continuous = top.continuous[cells]
    comparisons = [(i,int(j)) for i,b in enumerate(monitor)
                   if mask[j:=a.lookup[int(b)]] and j not in external]
    if not comparisons:
        raise ValueError('no independent voltage monitor for the reconstruction')
    js,ys = map(np.array,zip(*comparisons))
    pos_joint = np.flatnonzero(np.isin(joint.targets,targets))
    ix = np.searchsorted(targets,joint.targets[pos_joint])
    v = np.full(len(a.ids),REST)
    ready = np.zeros(len(a.ids),dtype=np.int64)
    g = np.zeros(len(cells))
    peak = np.zeros((3,len(targets)))
    # Two comparisons. Keep the true graded history, and either keep
    # all excitatory point arrivals or withhold all point arrivals.
    trial_v = np.full((2,len(targets)),REST)
    trial_g = np.zeros_like(trial_v)
    expected = [[] for _ in range(n)]
    for j in cells:
        for t in events.get(int(a.ids[j]),()):
            expected[t].append(int(j))
    if any(events.get(int(a.ids[j])) for j in targets):
        raise ValueError('requires silent targets in original')
    if np.isin(joint.targets,retina).any():
        raise ValueError('retinal feedback must be in boundary history')
    first = [None,None]
    t_peak = np.full(peak.shape,-1,np.int64)
    g_range = np.zeros((2,len(targets)))
    g_range[0,ix] = np.inf
    for t in range(n):
        free = ready[cells]<=t
        pre = REST+A*(v[cells]-REST)+C*g
        v[cells[free]] = pre[free]
        fired = cells[free & (pre>THRESHOLD) & ~continuous]
        if fired.tolist()!=expected[t]:
            raise ArithmeticError(('events',archive,t,fired.tolist(),expected[t]))
        g[free] = B*g[free]+scheduled[t,free]

        alt = REST+A*(trial_v-REST)+C*trial_g
        trial_g[0] = B*trial_g[0]+positive[t]
        relative = np.vstack((pre[pos],alt))-REST
        t_peak[relative>peak] = t
        np.maximum(peak,relative,out=peak)
        for p in range(len(first)):
            if first[p] is None and np.any(alt[p]>THRESHOLD):
                first[p] = dict(tick=t,bodies=a.ids[targets[alt[p]>THRESHOLD]].tolist())
        v[retina] = voltage[t]
        joint.deliver(t,owners,v,ready)
        opening_rate = joint.g[pos_joint]
        change = joint.displacement()[pos_joint]-joint.base[pos_joint]
        g_range[0,ix] = np.minimum(g_range[0,ix],change)
        g_range[1,ix] = np.maximum(g_range[1,ix],change)
        trial_v = alt.copy()
        trial_v[:,ix] += change-opening(opening_rate)*(alt[:,ix]-REST)
        if len(fired):
            v[fired] = RESET
            g[np.searchsorted(cells,fired)] = 0.
            ready[fired] = t+REFRACTORY
        if not np.array_equal(v[ys],col[t,js]):
            k = np.flatnonzero(v[ys]!=col[t,js])[0]
            raise ArithmeticError(('voltage',archive,t,int(a.ids[ys[k]]),v[ys[k]],col[t,js[k]]))
    modes = ['signed','no_negative_point','only_graded']
    result = dict(ticks=n,closure=len(cells),families=dict(Counter(kind[cells].tolist())),
                  recorded_checks=len(js)*n,checked_body=a.ids[ys].tolist(),
                  checked_events=sum(map(len,expected)),inputs=report,
                  graded_target_count=len(ix),body=a.ids[targets].tolist(),
                  tonic_adjusted_mv_at_rest=g_range.tolist(),scenarios={})
    for i,name in enumerate(modes):
        k = int(peak[i].argmax())
        result['scenarios'][name] = dict(first=None if not i else first[i-1],
             unreset_peak_mv=peak[i].tolist(),peak_tick=t_peak[i].tolist(),
             maximum_mv=float(peak[i,k]),argmax=int(a.ids[targets[k]]),
             threshold_crossings_by_cell=int((peak[i]>THRESHOLD-REST).sum()))
    return result


def run(root,folder):
    (left,right,histories,a,top,unit,labels,kind,superclass,
     excluded,point,external,nonpoint) = bind_recordings(root,folder)
    key,_,tr = next(traces())
    if key!='on':
        raise ValueError('different measured voltage offsets')
    offsets = {f:x[0]-REST for f,x in tr.items()}
    result = dict(graph=GRAPH_ID,archive=SUSTAINED,model=left['model'],gap_mv=THRESHOLD-REST,
                  dt_ms=DT_MS,delay=DELAY,recorded_outer_inputs=True,poses={})
    with ZipFile(folder/'visual-sustained.zip') as z:
        for part in json.loads(z.read('sustained_manifest.json'))['members']:
            meta = json.loads(z.read(part+'/live.json'))
            name = meta['name']
            h = histories[('minus','plus').index(name)]
            with np.load(BytesIO(z.read(part+'/live.npz')),allow_pickle=False) as record:
                r = replay(a,top,unit,kind,h,external,record,offsets,name)
                result['poses'][name] = r
                print(name,r['closure'],r['checked_events'],r['recorded_checks'],
                      [(k,x['maximum_mv'],x['first']) for k,x in r['scenarios'].items()],flush=True)
    return result


if __name__=='__main__':
    root,folder,path = map(Path,sys.argv[1:])
    path.write_text(json.dumps(run(root,folder),indent=2,allow_nan=False)+'\n')
