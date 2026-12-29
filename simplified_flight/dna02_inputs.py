"""Replay all direct point inputs at both DNa02s in the two recorded poses."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from .pitch_crossed import SUSTAINED, GRAPH_ID
from .thermal_escape_replay import A,B,C,DELAY,REST,RESET,THRESHOLD,REFRACTORY,DT_MS
from .visual_kc_sources import bind_recordings,source_rows


def voltage(arrivals, reset=True):
    v,trace,ready = REST,0.,0
    values = np.full(len(arrivals),RESET)
    spikes = []
    for t,w in enumerate(arrivals):
        if t < ready:
            continue
        v = REST+A*(v-REST)+C*trace
        values[t] = v
        if reset and v > THRESHOLD:
            spikes.append(t)
            v,trace,ready = RESET,0.,t+REFRACTORY
        else:
            trace = B*trace+w
    return values,spikes


def replay(a,labels,target,row,schedule,n):
    actions = ('original','no_MBON32','no_GABA','positive_only','glutamate_positive','magnitude')
    arrivals = np.zeros((len(actions),n))
    groups = defaultdict(list)
    by_type = defaultdict(lambda: np.zeros(n))
    total_positive = 0
    for b,_,m,w in row:
        nt = labels[a.lookup[b]] or 'unspecified'
        k = a.kind[b] or 'untyped'
        t = np.asarray(schedule.get(b,[]),dtype=np.int64)+DELAY
        t = t[t<n]
        weights = (w,0 if k=='MBON32' else w,0 if nt.lower()=='gaba' else w,
                   max(w,0),abs(w) if nt.lower()=='glutamate' else w,abs(w))
        groups[nt].append(dict(body=b,kind=k,contacts=m,jump_mv=w,arrivals=int(t.size)))
        if t.size and w:
            by_type[nt,k][t] += w
            for j,weight in enumerate(weights):
                arrivals[j,t] += weight
            total_positive += int(t.size)*(w>0)
    original = None
    report = {}
    for key,inputs in zip(actions,arrivals,strict=True):
        v,spikes = voltage(inputs)
        if original is None:
            if spikes!=schedule.get(target,[]):
                raise ArithmeticError(('baseline spikes',target))
            original = v
        diff = v-original
        changes = np.flatnonzero(diff)
        report[key] = dict(spikes=spikes,max_mv=float(v.max()),peak_tick=int(v.argmax()),
                           min_mv=float(v.min()),minimum_tick=int(v.argmin()),
                           first_voltage_change=int(changes[0]) if len(changes) else None,
                           max_abs_delta_mv=float(np.abs(diff).max()))
    components = []
    for (nt,k),inputs in by_type.items():
        z = voltage(inputs,False)[0]-REST
        components.append(dict(nt=nt,kind=k,at_original_peak_mv=float(z[original.argmax()]),
                               min_mv=float(z.min()),max_mv=float(z.max()),
                               sum_mv_ticks=float(z.sum())))
    stats = {}
    for nt,rows in groups.items():
        stats[nt] = dict(pairs=len(rows),contacts=sum(r['contacts'] for r in rows),
                         active_pairs=sum(r['arrivals']>0 for r in rows),
                         active_contacts=sum(r['contacts'] for r in rows if r['arrivals']),
                         arrivals=sum(r['arrivals'] for r in rows),
                         signed_jump_sum_mv=sum(r['arrivals']*r['jump_mv'] for r in rows))
    return dict(body=target,instance=a.instance[target],positive_arrivals=total_positive,
                recovered_original=True,conditions=report,source_stats=stats,
                unreset_components=components,sources=groups)


def run(root,folder):
    (left,right,histories,a,top,unit,labels,kind,superclass,
     excluded,point,external,nonpoint) = bind_recordings(root,folder)
    targets = np.flatnonzero(kind=='DNa02')
    cells,rows = source_rows(a,top,unit,kind,superclass,targets,excluded)
    if len(cells)!=len(targets) or len(cells)!=2:
        raise ValueError('requires two unmodified point targets')
    poses = []
    for meta,h in zip((left,right),histories,strict=True):
        data = [replay(a,labels,int(a.ids[j]),r,h,meta['end_tick'])
                for j,r in zip(cells,rows,strict=True)]
        poses.append(dict(angle=meta['angle_deg'],ticks=meta['end_tick'],targets=data))
    return dict(poses=poses,graph=GRAPH_ID,inputs=SUSTAINED,model=left['model'],
                scope='direct frozen afferents, physiological signs unresolved',
                dt_ms=DT_MS,rest_mv=REST,threshold_mv=THRESHOLD,delay_ticks=DELAY,
                voltage_convention='pre-reset peaks, reset voltage during refractory',
                component_scope='linear contributions before any reset')


if __name__=='__main__':
    root,folder,path = map(Path,sys.argv[1:])
    data = run(root,folder)
    path.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    for pose in data['poses']:
        for tgt in pose['targets']:
            print(pose['angle'],pose['ticks'],tgt['instance'],
                  {k:(v['arrivals'],round(v['signed_jump_sum_mv'],1))
                   for k,v in tgt['source_stats'].items()})
            for k,v in tgt['conditions'].items():
                print(k,len(v['spikes']),round(v['max_mv'],4),
                      round(v['min_mv'],4),v['first_voltage_change'])
