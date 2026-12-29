"""Bound timing conflicts and check the offset-invariant passive response."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import sys
import numpy as np

from .aotu_electrical import (animals,columns,DT,PERIOD,PRE,EARLY,SHIFT,STRIDE,
                               ARCHIVES,TAU_M_MS)
from .aotu_rate import recover

RHO = math.exp(-EARLY*DT*1000/TAU_M_MS)


def losses(counts,start,end):
    # The event bin numbered j ends at j*STRIDE inclusive. A fresh
    # interval imposes no constraint across the left boundary.
    last = -PERIOD
    kept = 0
    for j in np.flatnonzero(counts[start:end])+start:
        stop = int(j)*STRIDE
        first = max(0,stop-STRIDE+1,last+PERIOD)
        if first<=stop:
            fit = min(int(counts[j]),(stop-first)//PERIOD+1)
            last = first+(fit-1)*PERIOD
            kept += fit
    total = int(counts[start:end].sum())
    return Counter(epochs=1,events=total,omissions=total-kept,incompatible_epochs=int(total>kept))


def shape(v,s):
    block = v[s+1:s+1+3*EARLY]
    return block.reshape(3,EARLY).mean(axis=1)


def measure(data,old):
    observations = defaultdict(list)
    for r in old['steps']:
        observations[(r['condition'],r['trial'])].append(r)
    status = {(r['condition'],r['trial']):r for r in old['detector']}
    totals = defaultdict(Counter)
    intervals = defaultdict(list)
    for cond,tr,row in columns(data):
        key = cond,tr
        if key not in status:
            continue
        counts,info = recover(row['spikert'])
        if info['compatible']!=status[key]['compatible']:
            raise ArithmeticError('changed detection scope')
        if counts is not None:
            whole = losses(counts,0,len(counts))
            if whole['events']!=status[key]['detections'] or (
                    bool(whole['omissions'])==status[key]['point_spacing']['feasible']):
                raise ArithmeticError('earliest spacing mismatch')
            totals['whole'].update(whole)
        for p in observations[key]:
            s,e = p['start'],p['end']
            if counts is not None:
                totals['baseline'].update(losses(counts,s-PRE,s))
                totals['sham'].update(losses(counts,s+SHIFT+1,e+SHIFT))
                totals['positive' if p['dose_pa']>0 else 'negative'].update(losses(counts,s+1,e))
            if p['dose_pa']>=0:
                continue
            v = row['voltage']
            diff = (shape(v,s)-shape(v,s+SHIFT))-(p['baseline_mv']-p['control_baseline_mv'])
            intervals[cond,p['dose_pa'],'all'].append(diff)
            if counts is not None and all(not counts[j:j+1+3*EARLY].any() for j in (s,s+SHIFT)):
                intervals[cond,p['dose_pa'],'quiet'].append(diff)
    rows = []
    for (condition,dose,pop),seq in sorted(intervals.items()):
        a,b,c = map(float,np.mean(seq,axis=0))
        rows.append(dict(condition=condition,dose_pa=dose,selection=pop,n=len(seq),
                         means=[a,b,c],first=b-a,second=c-b,residual=c-b-RHO*(b-a)))
    return dict(intervals=rows,spacing=totals)


def summarize(group):
    joined = defaultdict(list)
    global_spacing = defaultdict(Counter)
    for item in group.values():
        for k,counters in item['spacing'].items():
            global_spacing[k].update(counters)
            global_spacing[k]['animals_with_omission']+=int(counters['omissions']>0)
        for arm in item['intervals']:
            joined[arm['condition'],arm['dose_pa'],arm['selection']].append(arm)
    result = []
    for (condition,dose,selection),rows in sorted(joined.items()):
        r = np.array([v['residual'] for v in rows])
        result.append(dict(condition=condition,dose_pa=dose,selection=selection,animals=len(r),
                 pulses=sum(v['n'] for v in rows),means=np.mean([v['means'] for v in rows],0).tolist(),
                 mean=float(r.mean()),sem=float(r.std(ddof=1)/math.sqrt(len(r))) if len(r)>1 else None,
                 positive=int((r>0).sum()),negative=int((r<0).sum()),
                 limits=[float(r.min()),float(r.max())]))
    return dict(blocks=result,spacing=global_spacing)


def run(folder,dest,kind):
    old = json.loads((dest/(kind+'_electrical.json')).read_text())
    if old['type']!=kind or old['md5']!=ARCHIVES[kind]:
        raise ValueError('source identity')
    by_subject = {k:measure(data,old['animals'][k]) for k,data in animals(folder,kind)}
    report = dict(kind=kind,block_ms=EARLY*DT*1000,ratio=RHO,period_raw=PERIOD,
                  source=old['source'],animals=by_subject,summary=summarize(by_subject))
    (dest/(kind+'_kinetics.json')).write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    print(kind,json.dumps(report['summary']['spacing']))
    for r in report['summary']['blocks']:
        print(r['condition'],r['dose_pa'],r['selection'],r['animals'],r['pulses'],
              np.round(r['means'],4),round(r['mean'],4),
              None if r['sem'] is None else round(r['sem'],4),r['positive'],r['negative'])


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
