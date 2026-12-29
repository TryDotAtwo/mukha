"""Separate the isolated point path from individual cuts on recorded inputs."""
import json
from pathlib import Path
import sys

import numpy as np

from .flight_reinforcement import VP2
from .pulse_envelope import MIN_ISI, GAP, periodic, bound, excitation, supremum
from .thermal_escape_replay import DT_MS, DELAY, GRAPH, PER_CONTACT
from .visual_kc_sources import bind_recordings, source_rows, replay
from .pitch_crossed import SUSTAINED


# Path cited in thermosensory_probe.md. Names identify the question only.
PATH = (10736, 11504, 11455, 10360, 800539, 810098)


def recorded(row, sources, target, events, n):
    arrivals = np.zeros((n,3))
    scheduled = 0
    for body, _, _, w in row:
        if not w or body not in events:
            continue
        t = np.array(events[body], dtype=np.int64)+DELAY
        t = t[t<n]
        in_path = body in sources
        if in_path:
            scheduled += len(t)
        # Preserve canonical order on each column, even with coincident inputs.
        arrivals[t,0] += w
        arrivals[t,2 if in_path else 1] += w
    fired, peak = replay(arrivals)
    result = dict(arrivals_before_refractory=scheduled)
    if np.flatnonzero(fired[:,0]).tolist() != events.get(target,[]):
        raise ArithmeticError(('unexpected original spikes', target))
    for j, name in enumerate(('original','cut','only')):
        delta = np.flatnonzero(fired[:,0] != fired[:,j])
        result[name] = dict(spikes=np.flatnonzero(fired[:,j]).tolist(), peak_mv=float(peak[j]),
                            changed_ticks=len(delta), first_difference=int(delta[0]) if len(delta) else None)
    return result


def path_report(a, rows, targets, afferents, labels, times, n):
    sources = afferents
    profiles = ('historical_positive', 'signed', 'magnitude')
    spacing = {k:MIN_ISI for k in profiles}
    result = []
    for target, row in zip(targets, rows, strict=True):
        edge = [dict(pre=b, type=a.kind[b], nt=labels[a.lookup[b]], contacts=m, jump_mv=w)
                for b, _, m, w in row if b in sources]
        if not edge:
            raise ValueError(('no such edge', target))
        item = dict(target=target, type=a.kind[target], links=edge, profiles={})
        for name in profiles:
            jumps = [r['contacts']*PER_CONTACT if name=='historical_positive' else
                     (abs(r['jump_mv']) if name=='magnitude' else r['jump_mv']) for r in edge]
            standalone = bound((w, MIN_ISI) for w in jumps)
            s = spacing[name]
            through = standalone if s == MIN_ISI else bound((w, s) for w in jumps)
            item['profiles'][name] = dict(independent=standalone, input_gap_ticks=s, through=through)
            spacing[name] = through['output_min_isi_ticks']
        item['frozen_input'] = {name:recorded(row,sources,target,e,n)
                                for name,e in zip(('minus','plus'),times,strict=True)}
        result.append(item)
        sources = {target}
    return result


def visual(a, top, unit, kind, superclass, excluded, point):
    # Exact same point-source relaxation as the previous coarse visually
    # activated KC bound, now respecting the shape of each unit pulse.
    result = {}
    for k in ('KCg-d','KCab-p'):
        targets = np.flatnonzero(kind==k)
        cells, rows = source_rows(a,top,unit,kind,superclass,targets,excluded)
        result[k] = {}
        for label, roles in [('aMe12',{'aMe12'}),('visual',{'visual_projection','aMe12'})]:
            maxima = {}
            for j, row in zip(cells, rows, strict=True):
                if any(b not in point for b,role,_,w in row if role in roles and w>0):
                    raise ValueError('non-point afferent in the relaxation')
                v = supremum(excitation((w,MIN_ISI) for _,role,_,w in row if role in roles))
                maxima[int(a.ids[j])] = (float(v), v<=GAP)
            result[k][label] = dict(covered=len(cells), excluded=sum(z[1] for z in maxima.values()),
                                    upper_mv_and_exclusion_by_body=maxima)
    return result


def run(root, folder):
    (left,right,histories,a,top,unit,labels,kind,superclass,
     excluded,point,external,nonpoint) = bind_recordings(root,folder)
    aff = {b for _,b,_ in VP2}
    if not aff.issubset(point) or aff != {int(a.ids[j]) for j in np.flatnonzero(kind=='TRN_VP2')}:
        raise ValueError('afferent roster or point status')
    if not set(PATH).issubset(point):
        raise ValueError('path leaves the point network')
    cells, rows = source_rows(a,top,unit,kind,superclass,[a.lookup[b] for b in PATH],excluded)
    if tuple(int(a.ids[i]) for i in cells) != PATH:
        raise ValueError('external, continuous, or graded input at a named relay')
    peak, phase = periodic(MIN_ISI)
    results = path_report(a,rows,PATH,aff,labels,histories,left['end_tick'])
    kc = visual(a,top,unit,kind,superclass,excluded,point)
    return dict(graph=GRAPH, model=left['model'], sustained=SUSTAINED, dt_ms=DT_MS,
                last_tick_exclusive=left['end_tick'], delays_ticks=DELAY,
                minimum_interval_ticks=MIN_ISI, threshold_mv=float(GAP),
                periodic_unit_supremum_mv=float(peak), maximizing_phase=phase,
                angles=[left['angle_deg'],right['angle_deg']], vp2=sorted(aff),
                thermal_path=results, visual_bounds=kc, old_jump_mv=PER_CONTACT,
                semantics='real recurrence on stored coefficients, FP64 for event comparisons',
                closed_loop_intervention=False, measured_peripheral_timing=False)


if __name__=='__main__':
    root, folder, path = map(Path,sys.argv[1:])
    data = run(root,folder)
    path.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    print(data['periodic_unit_supremum_mv'],data['maximizing_phase'])
    for row in data['thermal_path']:
        print(row['target'], row['type'], [(x['contacts'],x['jump_mv']) for x in row['links']])
        print([(k,round(v['independent']['supremum_mv'],5),
                round(v['through']['supremum_mv'],5),v['through']['output_min_isi_ticks'])
               for k,v in row['profiles'].items()])
        for k,v in row['frozen_input'].items():
            print(k,v['arrivals_before_refractory'],[(len(v[q]['spikes']),v[q]['first_difference'],
                  round(v[q]['peak_mv'],6)) for q in ('original','cut','only')])
    for k,v in data['visual_bounds'].items():
        print(k,[(r,y['excluded'],y['covered']) for r,y in v.items()])
