"""A constructive capacity test. Does not feed voltage, events or labels into flight."""
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from .live_signed_point import LivePoint,A,B,C,DT_MS,REFRACTORY,REST,THRESHOLD,DELAY,GRAPH_ID


def run(original,relays):
    m=original['model']
    if (m['graph']!=GRAPH_ID or relays['graph']!=GRAPH_ID or m['unit_profile']!=relays['unit_profile']
            or m['dt_ms']!=DT_MS or m['spacing']!=REFRACTORY+1 or m['arrival_delay']!=DELAY
            or m['coefficients']!=[A,B,C]):
        raise ValueError('wrong point model')
    # Fixed fastest ramp in the experimental command units. Include
    # exactly model instants whose times are strictly below offset.
    duration=Fraction(10,150)
    ticks=math.ceil(duration*1000/Fraction(str(DT_MS)))
    speed=str(min(original['reference']['nominal_dps']))
    fast=original['classes']['fast']['by_speed'][speed]['mean_mv']
    name='chordotonal'
    pool=relays['cases'][name]
    aff=set(m['pools'][name]['sources'])
    retained={int(y):q for y,q in pool['voltage'].items()
              if q['pool']=='main' and q['comparison']['fast'][speed]['unexcluded']}
    if len(retained)!=1:
        raise ValueError('requires a unique remaining primary candidate')
    y,out=next(iter(retained.items()))
    required=set(out['comparison']['fast'][speed]['required_relays'])
    if not required:
        raise ValueError('no discriminating relay cut')
    via={q['source'] for q in out['paths'] if not q['direct']}
    if y in aff|via or via&aff or not required<=via:
        raise ValueError('layers are not disjoint')
    ids=sorted(aff|via|{y})
    idx={b:i for i,b in enumerate(ids)}
    edge=[(z,q) for z in sorted(via) for q in pool['relays'][str(z)]['inputs']]
    edge.extend((y,q) for q in out['paths'])
    if len({(post,q['source']) for post,q in edge})!=len(edge):
        raise ValueError('duplicate projected pair')
    unit=np.zeros(len(ids))
    for post,q in edge:
        x=q['source']
        w=math.copysign(m['per_contact_mv'],q['weight']) if q['weight'] else 0.
        if w*q['contacts']!=q['weight'] or unit[idx[x]] not in (0.,w):
            raise ValueError('changed contact weight')
        unit[idx[x]]=w
    # An afferent receives one threshold-crossing kick on its first
    # eligible tick. The strict voltage comparison precedes the kick.
    drive=np.zeros((ticks,len(ids)),float)
    drive[::m['spacing'],[idx[x] for x in sorted(aff)]]=(math.nextafter(THRESHOLD,math.inf)-REST)/A
    train=list(range(1,ticks,m['spacing']))
    results={}
    for condition,cut in [('intact',set()),('cut_required',required),('cut_direct',aff)]:
        row,col,values=zip(*((idx[post],idx[q['source']],q['contacts']) for post,q in edge
                           if post!=y or q['source'] not in cut))
        top=SimpleNamespace(ids=np.array(ids),operators=(),on_path='point',apl=None,
            continuous=np.zeros(len(ids),bool),outgoing=False,
            routes=csr_matrix((values,(row,col)),shape=(len(ids),)*2))
        cells=LivePoint(top,unit,[idx[y]])
        fired=cells.advance(0,drive,induction=0,observe_nodes=np.arange(len(ids)))['spikes']
        events={b:np.flatnonzero(fired[:,i]).tolist() for b,i in idx.items()}
        if any(events[b]!=train for b in aff):
            raise ArithmeticError('not the declared common input train')
        if events[y]:
            raise ArithmeticError('target projection includes a reset')
        spikes={z:events[z] for z in sorted(via)}
        if results and spikes!=results['intact']['relay_spikes']:
            raise ArithmeticError('a post-relay cut changed upstream events')
        voltage=np.asarray(cells.volts)[:,0]-REST
        t=int(np.argmax(voltage))
        results[condition]=dict(peak_mv=float(voltage[t]),peak_tick=t,relay_spikes=spikes,
            target_spikes=events[y],voltage_above_rest_mv=voltage.tolist(),
            attained_low_edge=bool(voltage[t]>=fast[0]),
            reached_drawn_mean=bool(voltage[t]>=fast[1]))
    baseline=np.array(results['intact']['voltage_above_rest_mv'])
    for key,mask in [('cut_required',required),('cut_direct',aff)]:
        ctrl=results[key]
        change=np.flatnonzero(baseline!=ctrl['voltage_above_rest_mv'])
        first=min((tick for post,q in edge if post==y and q['source'] in mask and q['weight']
                   for tick in events[q['source']]),default=None)
        expected=None if first is None or first+DELAY+1>=ticks else first+DELAY+1
        actual=int(change[0]) if len(change) else None
        if actual!=expected:
            raise ArithmeticError((key,expected,actual))
        ctrl['first_changed_voltage_tick']=actual
    return dict(graph=GRAPH_ID,target=y,relay_cut=sorted(required),source_cells=sorted(aff),
        simultaneous_emissions=train,speed_dps=speed,command_seconds=str(duration),
        ticks=ticks,dt_ms=DT_MS,fast_drawn_mean_enclosure_mv=fast,projections=results,
        capacity_only=True,biological_spike_timing_observed=False,full_brain_run=False)


if __name__=='__main__':
    m,r,out=map(Path,sys.argv[1:])
    result=run(json.loads(m.read_text()),json.loads(r.read_text()))
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['target'],result['relay_cut'],result['ticks'],len(result['simultaneous_emissions']))
    for key,v in result['projections'].items():
        print(key,v['peak_mv'],v['peak_tick'],v.get('first_changed_voltage_tick'),
              {k:x for k,x in v['relay_spikes'].items() if x})
