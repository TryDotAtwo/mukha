"""Complete the first-passage test for the bilateral primary T1 candidates."""
from pathlib import Path
import json
import math
import sys
import numpy as np

from .foreleg_readout import inventory
from .synaptic_first_passage import (summarize, vnc, split, TYPES, J_NS, TAU_MS,
    DT_MS, E_LEAK, E_CL, E_ACH, THR, C_PF, LEAK_NS, SUSTAINED, GRAPH_ID, DELAY)
from .visual_kc_sources import bind_recordings,source_rows


def equilibrium(ge,gi):
    return (LEAK_NS*E_LEAK+ge*E_ACH+gi*E_CL)/(LEAK_NS+ge+gi)


def mean_enclosure(counts):
    """Tighten just the ambiguous cases using total conductance as time."""
    factor = np.exp(-DT_MS/TAU_MS)
    area = -TAU_MS*np.expm1(-DT_MS/TAU_MS)/DT_MS
    g = np.zeros(len(TYPES))
    lo = hi = E_LEAK
    bounds = np.empty((len(counts),2))
    for i,row in enumerate(counts):
        end = g*factor
        avg = area*g
        lm = (LEAK_NS+avg.sum())*DT_MS/C_PF
        change = -math.expm1(-lm)
        r = equilibrium(avg[0],avg[1]+avg[2])
        rl = equilibrium(end[0],g[1]+g[2])
        rh = equilibrium(g[0],end[1]+end[2])
        # Integral of (r(t)-r) times the exponential kernel in
        # conductance time. Apply the bounded covariance inequality.
        err = lm*(rh-rl)*change/4
        lo += (r-lo)*change-err
        hi += (r-hi)*change+err
        bounds[i] = lo,hi
        g = end+row*J_NS
    return summarize(bounds,THR)


def run(root,folder,first):
    report = json.loads(first.read_text())
    (left,right,histories,a,top,unit,labels,kind,superclass,
     excluded,point,external,nonpoint) = bind_recordings(root,folder)
    if (tuple(report['events'])!=SUSTAINED or report['graph']!=GRAPH_ID or
        report['dt_ms']!=DT_MS or report['delay_ticks']!=DELAY or tuple(report['transmitters'])!=TYPES):
        raise ValueError('source binding')
    old = {(r['body'],r['angle']):r for r in report['targets']}
    iv = inventory()
    ids = sorted(b for b,r in iv.items() if r['somaNeuromere']=='T1'
                 and r['source_type_label'] in ('Ti extensor MN','Ti flexor MN'))
    if any(a.lookup[b]!=int(iv[b]['graph_index']) or a.kind[b]!=iv[b]['source_type_label']
           for b in ids):
        raise ValueError('mismatched motor identity')
    eyes = {(b,m['angle_deg']) for b in ids for m in (left,right)}
    if any(k not in eyes and r['type']!='DNa02' for k,r in old.items()):
        raise ValueError('unexpected prior motor row')
    cells,rows = source_rows(a,top,unit,kind,superclass,[a.lookup[b] for b in ids],excluded)
    if [int(a.ids[i]) for i in cells]!=ids:
        raise ValueError('nonpoint input')
    for meta,h in zip((left,right),histories,strict=True):
        for b,row in zip(ids,rows,strict=True):
            key = b,meta['angle_deg']
            saved = old.get(key)
            if saved is not None:
                saved['side'] = iv[b]['somaSide']
                if not any(saved[k]['result']=='open' for k in ('contacts','pairs','ach_only')):
                    continue
            _,single,full,omitted = split(a,labels,row,h,meta['end_tick'])
            positive = full.copy()
            positive[:,1:] = 0
            if saved is None:
                saved = dict(body=b,angle=key[1],side=iv[b]['somaSide'],type=a.kind[b],
                             baseline_spikes=len(h.get(b,[])),omitted_events=omitted,
                             pair_count=single.sum(axis=0).tolist(),contact_count=full.sum(axis=0).tolist())
                report['targets'].append(saved)
            for name,counts in (('contacts',full),('pairs',single),('ach_only',positive)):
                if name not in saved:
                    saved[name] = vnc(counts)
                if saved[name]['result']=='open':
                    before = saved[name]
                    saved[name] = mean_enclosure(counts)
                    saved[name]['coarse'] = before
    return report


if __name__=='__main__':
    root,folder,first,path = map(Path,sys.argv[1:])
    report = run(root,folder,first)
    path.write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    for r in report['targets']:
        if 'contacts' in r:
            print(r['body'],r['type'],r['side'],r['angle'],r['baseline_spikes'],
                  [(r[k]['result'],round(r[k]['unreset_peak_mv'][1],5))
                   for k in ('contacts','pairs','ach_only')])
