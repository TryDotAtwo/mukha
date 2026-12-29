"""Enclosures for the first event only. No fit and no online intervention."""
import json
import math
from pathlib import Path
import sys

import numpy as np

from .thermal_escape_replay import (A,B,C,DELAY,DT_MS,REST,THRESHOLD,TAU_S_MS,TAU_M_MS)
from .passive_current_comparison import ideal_chloride
from .resident_pilot import MOTOR_BODIES,THROTTLE_EXTENSOR_BODY
from .pitch_crossed import SUSTAINED,GRAPH_ID
from .visual_kc_sources import bind_recordings,source_rows


# Non-giant fibre model, Ceballos et al., doi:10.1016/j.isci.2026.115624,
# equations 1 and 2 and parameter table. Chloride channels are kept distinct.
TYPES = ('acetylcholine','gaba','glutamate')
J_NS = np.array([.27,.8,.8])
TAU_MS = np.array([1.1,5.4,5.])
E_ACH,E_CL = 0.,-60.
E_LEAK,THR = -55.,-40.
C_PF,LEAK_NS = 72.,1000/300


def summarize(bounds,threshold):
    # Continue the unreset equation solely for the first-passage test.
    # Lower bound crossed -> event no later than that sample.
    low,high = bounds.T
    if not (np.isfinite(bounds).all() and np.all(low<=high)):
        raise ArithmeticError('invalid enclosure')
    possible,required = (np.flatnonzero(x>threshold) for x in (high,low))
    return dict(first_possible=int(possible[0]) if possible.size else None,
                first_guaranteed_by=int(required[0]) if required.size else None,
                unreset_peak_mv=[float(low.max()),float(high.max())],
                result='excluded' if not possible.size else 'required' if required.size else 'open')


def matched(arrivals,emin,emax):
    # P (positive) and N (absolute negative) are currents at rest in
    # voltage units. All channels share the original exponential shape.
    if not emin<=emax<REST<E_ACH:
        raise ValueError('driving force has wrong sign')
    p=n=lo=hi=0.
    bounds = np.empty_like(arrivals)
    area = (1-B)*TAU_S_MS/TAU_M_MS
    for i,(plus,minus) in enumerate(arrivals):
        low_q = area*(p/(E_ACH-REST)+n/(REST-emin))
        high_q = area*(p/(E_ACH-REST)+n/(REST-emax))
        # Integrating factor for the initial value is A exp(-Q).
        # For input arriving within this step, shunt attenuation lies
        # between exp(-Q) and 1. Handle negative terms in reverse order.
        least,most = math.exp(-high_q),math.exp(-low_q)
        input_term = C*(p-n)
        lo = A*lo*(least if lo>=0 else most)+input_term*(least if input_term>=0 else 1.)
        hi = A*hi*(most if hi>=0 else least)+input_term*(1. if input_term>=0 else least)
        bounds[i] = lo+REST,hi+REST
        p,n = B*p+plus,B*n+minus
    return summarize(bounds,THRESHOLD)


def flow(v,ge,gi,dt):
    # nS*mV/pF -> mV/ms
    total = LEAK_NS+ge+gi
    eq = (LEAK_NS*E_LEAK+ge*E_ACH+gi*E_CL)/total
    return v+(eq-v)*(-math.expm1(-dt*total/C_PF))


def vnc(counts):
    # Through the first event, voltage lies between E_CL and E_ACH.
    # The vector field is increasing in ge and decreasing in gi there.
    # Use endpoint conductances to enclose each step. This also covers
    # differences in within-step decay between transmitter classes.
    decay = np.exp(-DT_MS/TAU_MS)
    g = np.zeros(3)
    lo=hi=E_LEAK
    bounds = np.empty((len(counts),2))
    for i,row in enumerate(counts):
        end = decay*g
        lo = flow(lo,end[0],g[1]+g[2],DT_MS)
        hi = flow(hi,g[0],end[1]+end[2],DT_MS)
        bounds[i] = lo,hi
        g = end+row*J_NS
    return summarize(bounds,THR)


def split(a,labels,row,events,n):
    single = np.zeros((n,len(TYPES)))
    all_contacts = np.zeros_like(single)
    voltage = np.zeros((n,2))
    omitted = {}
    for b,_,contacts,w in row:
        if b not in events:
            continue
        arrivals = np.array(events[b])+DELAY
        arrivals = arrivals[arrivals<n]
        nt = labels[a.lookup[b]]
        if len(arrivals) and not w:
            omitted[nt] = omitted.get(nt,0)+len(arrivals)
        if not w:
            continue
        k = TYPES.index(nt)
        if (k==0)!=(w>0):
            raise ValueError('different transmission signs')
        voltage[arrivals,int(w<0)] += abs(w)
        single[arrivals,k] += 1
        all_contacts[arrivals,k] += contacts
    return voltage,single,all_contacts,omitted


def run(root,folder):
    (left,right,histories,a,top,unit,labels,kind,superclass,
     excluded,point,external,nonpoint) = bind_recordings(root,folder)
    targets = [*MOTOR_BODIES,THROTTLE_EXTENSOR_BODY]
    targets.extend(int(a.ids[i]) for i in np.flatnonzero(kind=='DNa02'))
    cells,rows = source_rows(a,top,unit,kind,superclass,[a.lookup[b] for b in targets],excluded)
    if [int(a.ids[i]) for i in cells]!=targets:
        raise ValueError('nonpoint target')
    result = []
    for meta,h in zip((left,right),histories,strict=True):
        ecl = ideal_chloride(meta['thermal_c'])
        for body,row in zip(targets,rows,strict=True):
            current,per_pair,per_contact,omitted = split(a,labels,row,h,meta['end_tick'])
            rec = dict(body=body,angle=meta['angle_deg'],type=a.kind[body],
                       baseline_spikes=len(h.get(body,[])),omitted_events=omitted,
                       pair_count=per_pair.sum(axis=0).tolist(),contact_count=per_contact.sum(axis=0).tolist())
            if a.kind[body]=='DNa02':
                # The broad passive comparison already excludes other poses.
                u=g=peak=0.
                for p,n in current:
                    u = max(0.,A*u+C*g)
                    peak = max(peak,u)
                    g = B*g+(p-n)
                if peak<=THRESHOLD-REST:
                    continue
                rec.update(inhibitory_range_mv=[ecl,E_CL],
                           fixed_drive=matched(current,ecl,E_CL))
                if rec['fixed_drive']['result']=='open':
                    rec.update(pipette=matched(current,ecl,ecl),vnc_reversal=matched(current,E_CL,E_CL))
            else:
                positive = per_contact.copy()
                positive[:,1:] = 0
                rec.update(contacts=vnc(per_contact),pairs=vnc(per_pair),ach_only=vnc(positive))
            result.append(rec)
    return dict(graph=GRAPH_ID,events=SUSTAINED,dt_ms=DT_MS,delay_ticks=DELAY,
                transmitters=TYPES,units='nS, mV, ms, pF',reference='10.1016/j.isci.2026.115624',
                convention='fixed point input, no Poisson background, no spontaneous current',
                timecourse='FP64 enclosure of continuous decay on each interval, threshold at tick',
                targets=result)


if __name__=='__main__':
    root,folder,path = map(Path,sys.argv[1:])
    data = run(root,folder)
    path.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    for r in data['targets']:
        print(r['angle'],r['body'],r['contact_count'],
              [(k,v['result'],*[round(x,4) for x in v['unreset_peak_mv']])
               for k,v in r.items() if isinstance(v,dict) and 'result' in v])
