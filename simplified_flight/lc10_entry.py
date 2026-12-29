"""Where do the two AOTU input streams start in the recorded pitch trials?"""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

import numpy as np

from .pitch_crossed import GRAPH_ID, SUSTAINED
from .thermal_escape_replay import A,B,C,DELAY,REST,THRESHOLD,DT_MS
from .visual_kc_sources import bind_recordings,replay
from .visual_contact_access import contrast


def mixed_rows(a,top,unit,kind,superclass,targets,nonpoint):
    # Preserve every pair. For unrecorded graded voltages keep an upper
    # bound on the update separately, never turn a graded pair into spikes.
    positions = {int(y):j for j,y in enumerate(targets)}
    if set(positions)&nonpoint or any(kind[y]=='TRN_VP2' for y in positions):
        raise ValueError('external or continuous target')
    upper = np.zeros(len(targets))
    owned = {}
    roles = {}
    for role,(src,dst,n,config) in zip(top.roles,top.operators,strict=True):
        selected = np.flatnonzero(np.isin(dst,targets))
        if not len(selected):
            continue
        rev = float(config['chloride_mv'])-REST
        rate = float(config['max_rate_per_contact_ms'])
        for edge in selected:
            x,y,m = int(src[edge]),int(dst[edge]),int(n[edge])
            if (x,y) in owned or m<=0:
                raise ValueError('nonunique ownership')
            owned[x,y]=m
            # In joint delivery, (1-exp(-dt G))/G <= dt.
            # At nonnegative relative voltage only positive reversals
            # can raise it, or tonic subtraction for negative reversals.
            # Bound the respective rate by the population maximum.
            upper[positions[y]] += DT_MS*abs(rev)*rate*m
        roles[role]=dict(pairs=len(selected),contacts=int(n[selected].sum()),
                         cells=len(np.unique(dst[selected])),reversal_mv=rev+REST,
                         max_rate_ms=rate)
    rows=[]
    for y in targets:
        row=[]
        for e in range(a.ptr[y],a.ptr[y+1]):
            x,m = int(a.src[e]),int(a.weights[e])
            residual=int(top.delivery_graph.csr.data[e])
            if m!=residual+owned.pop((x,y),0):
                raise ValueError('contact coverage')
            if residual:
                row.append((int(a.ids[x]),superclass[x],residual,residual*float(unit[x])))
        rows.append(row)
    if owned:
        raise ValueError('absent source')
    return rows,upper,roles


def mixed_ceiling(positive,graded):
    # Positive arrivals only. The original tests threshold before
    # graded delivery. U remains nonnegative. Passive graded delivery
    # is increasing in its presynaptic-step target voltage.
    u = np.zeros(len(graded))
    g = np.zeros_like(u)
    peak = np.zeros_like(u)
    for row in positive:
        pre = A*u+C*g
        peak = np.maximum(peak,pre)
        u = pre+graded
        g = B*g+row
    return peak


def inspect(a,types,labels,superclass,rows,targets,h,n,graded):
    sources = defaultdict(Counter)
    trials = ['point_signed','positive']
    if types!='LC10a':
        trials += ['no_LC10','only_LC10','no_LC10a','no_visual_projection']
    elif any(h.get(t) for t in targets):
        raise ValueError('first-entry test requires a silent group')
    arrival = np.zeros((n,len(rows),len(trials)))
    for j,row in enumerate(rows):
        for b,role,m,w in row:
            k = a.kind[b] or 'untyped'
            ix = a.lookup[b]
            nt = labels[ix] or 'untyped'
            tag = (k,nt,superclass[ix] or 'unknown')
            stats = sources[tag]
            stats.update(pairs=1,contacts=m)
            if b not in h:
                continue
            t = np.array(h[b],dtype=np.int64)+DELAY
            t = t[t<n]
            if not len(t):
                continue
            stats.update(active_pairs=1,active_contacts=m,arrivals=len(t),
                         signed_jump_mv=w*len(t))
            if not w:
                continue
            arrival[t,j,0] += w
            if w>0:
                arrival[t,j,1] += w
            if types!='LC10a':
                arrival[t,j,3 if k.startswith('LC10') else 2] += w
                if k!='LC10a':
                    arrival[t,j,4] += w
                if role!='visual_projection':
                    arrival[t,j,5] += w
    fired,peak = replay(arrival.reshape(n,-1))
    fired,peak = fired.reshape(arrival.shape),peak.reshape(arrival.shape[1:])
    per_cell = {}
    envelope = mixed_ceiling(arrival[:,:,1],graded)
    for j,b in enumerate(targets):
        if not graded[j] and np.flatnonzero(fired[:,j,0]).tolist()!=h.get(b,[]):
            raise ArithmeticError(('original mismatch',b))
        per_cell[b] = dict(graded_bound_per_tick=float(graded[j]),original_spikes=h.get(b,[]),
                           excitatory_ceiling_mv=float(envelope[j]),
                           instance=a.instance[b],positive_arrival_ticks=int((arrival[:,j,1]>0).sum()),
                           point_input_only={key:dict(spikes=np.flatnonzero(fired[:,j,i]).tolist(),
                                            peak_mv=float(peak[j,i]))
                                    for i,key in enumerate(trials)})
    blocks = {}
    for i,key in enumerate(trials):
        mask = graded==0
        pure = fired[:,mask,i]
        blocks[key] = dict(active=int(pure.any(axis=0).sum()),pure_point_cells=int(mask.sum()),
                spikes=int(pure.sum()),delta_events=int((pure!=fired[:,mask,0]).sum()),
                peak_from_rest_mv=float(peak[mask,i].max()-REST) if mask.any() else None)
    return dict(mixed_cells=int((graded>0).sum()),
                excluded_first_spike=int((envelope<=THRESHOLD-REST).sum()),
                ceiling_max_mv=float(envelope.max()),
                interpretation='per-cell controls omit graded inputs, aggregate controls pure point only',
                sources=[dict(type=k,nt=nt,role=r,**s) for (k,nt,r),s in sorted(sources.items())],
                cells=per_cell,controls=blocks,
                excited_cells=int((arrival[:,:,1]>0).any(axis=0).sum()))


def run(root,folder):
    (left,right,histories,a,top,unit,labels,kind,superclass,
     excluded,point,external,nonpoint) = bind_recordings(root,folder)
    result = dict(inputs=SUSTAINED,graph=GRAPH_ID,model=left['model'],dt_ms=DT_MS,delay=DELAY,
                  threshold_gap_mv=THRESHOLD-REST,thermal_c=left['thermal_c'],
                  ticks=left['end_tick'],scope='fixed direct input, APL point, no induction')
    inventory = defaultdict(set)
    for i,s in enumerate(kind):
        if s is not None:
            inventory[s].add(int(a.ids[i]))
    classes = set()
    for name in ('LC10a','AOTU019','AOTU025'):
        targets = np.flatnonzero(kind==name)
        rows,graded,roles = mixed_rows(a,top,unit,kind,superclass,targets,nonpoint)
        result[name+'_graded']=roles
        ids = [int(a.ids[i]) for i in targets]
        classes.update(a.kind[b] for row in rows for b,_,_,_ in row if a.kind[b])
        result[name] = {m['name']:inspect(a,name,labels,superclass,rows,ids,h,m['end_tick'],graded)
                        for m,h in zip((left,right),histories,strict=True)}
    # Keep the complete named presynaptic inventory. Contrast summarizes
    # differing times and train identities, not a visual intervention.
    result['input_classes'] = {s:dict(size=len(inventory[s]),
              history=contrast(inventory[s],histories)) for s in sorted(classes)}
    return result


if __name__=='__main__':
    root,folder,path = map(Path,sys.argv[1:])
    data = run(root,folder)
    path.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    for name in ('LC10a','AOTU019','AOTU025'):
        print(name,data[name+'_graded'])
        for pose,row in data[name].items():
            print(name,pose,row['excited_cells'],row['excluded_first_spike'],round(row['ceiling_max_mv'],4),
                  [(k,v['active'],v['spikes'],v['delta_events'],round(v['peak_from_rest_mv'] or 0,3))
                   for k,v in row['controls'].items()])
            inputs = sorted([(round(u['signed_jump_mv'],3),u['type']) for u in row['sources']
                             if u.get('signed_jump_mv')])
            print('negative',inputs[:3],'positive',inputs[-5:])
    for k,h in data['input_classes'].items():
        if k.startswith('LC10') or k in ('Tm5Y','TmY21','Tm5a','TuTuA_2','PFL3','AVLP749m'):
            print(k,h['size'],h['history']['spikes'])
