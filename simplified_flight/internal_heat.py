"""Report observed/absent thermal pathways without altering membrane state.

Identifiers are resolved from the published reconstruction on load. A contact
count is anatomical only. Nonzero point weights are not receptor measurements.
"""
import json
from pathlib import Path

import numpy as np


def coverage(a, units, thermal, *, topology=None):
    from .signed_heat_pulse import BASE, WARM
    ac=sorted(b for b,k in a.kind.items() if k=='aDT4')
    lpn=sorted(b for b,k in a.kind.items() if k in ('LPN_a','LPN_b'))
    ppl=sorted(b for b,k in a.kind.items() if k=='PPL101')
    if not ac or not lpn or not ppl or units.shape!=(len(a.ids),):
        raise ValueError('missing AC, LPN, PPL101 or chemical assignments')
    def stimulus(temp):
        ids,v=thermal.project(0,temp,1)
        return {int(a.ids[i]):float(k) for i,k in zip(ids,v,strict=True)}
    lo,hi=stimulus(BASE),stimulus(WARM)
    changed=sorted(b for b in lo.keys()|hi.keys() if lo.get(b,0)!=hi.get(b,0))
    def row(y):
        syn=[(x,j,n) for x,j,n in a.inputs(y) if x in ac]
        point=sum(n for x,j,n in syn if units[a.lookup[x]]!=0 and
                  (topology is None or topology.delivery_graph.csr.data[j]!=0))
        return dict(target=y,kind=a.kind[y],ac_contacts=sum(n for _,_,n in syn),
                    nonzero_point_contacts=point)
    return dict(temperature_c=[BASE,WARM],directly_changed_bodies=changed,
                anterior_cells=ac,ac_with_temperature_input=sorted(set(changed)&set(ac)),
                ac_point_mv_per_contact=[float(units[a.lookup[b]]) for b in ac],
                outputs=[row(y) for y in lpn+ppl],scope='point routes and imposed temperature only',
                heater_to_brain_temperature_measured=False,reinforcement_validated=False)


def audit(root,reference):
    from pyarrow.feather import read_table
    from .live_signed_point import GRAPH_ID
    from .vs_visual_population import Anatomy
    from .point_frontier import chemistry
    from .pitch_response import assign
    from .flight_reinforcement import AristaTonicProbe
    from .thermal_escape_replay import GRAPH_MANIFEST

    a=Anatomy(root,root/'status.csv')
    spec,labels,lock=chemistry(a,root)
    if spec['graph_manifest_sha256']!=GRAPH_MANIFEST:
        raise ValueError('incompatible graph')
    units,_=assign(a,root,spec,labels,lock,'no_current')
    probe=AristaTonicProbe(a.ids,allocation='per_arista')
    observed=coverage(a,units,probe)
    ac=set(observed['anterior_cells'])
    table=read_table(root/'nodes.feather',columns=['bodyId','flywireType'])
    by_name={x['bodyId'] for x in table.to_pylist() if x['flywireType']=='AC neuron'}
    if by_name!=ac:
        raise ValueError('aDT4 and AC labels disagree')
    # Count all direct and one-intermediate pairs without a contact cutoff.
    # This is the original chemical anatomy, before assigning any point signs.
    origins={}
    prior={}
    ac_rows=np.array([a.lookup[x] for x in sorted(ac)])
    positions=np.flatnonzero(np.isin(a.src,ac_rows))
    for j,i in zip(positions,np.searchsorted(a.ptr,positions,side='right')-1,strict=True):
        src=int(a.ids[a.src[j]])
        target=int(a.ids[i])
        prior.setdefault(target,[]).append(dict(body=src,contacts=int(a.weights[j]),edge=int(j)))
        if src not in origins:
            origins[src]=dict(side=a.side[src],label=labels[a.lookup[src]],pairs=0,contacts=0)
        origins[src]['pairs']+=1
        origins[src]['contacts']+=int(a.weights[j])
    paths={}
    for output in observed['outputs']:
        y=output['target']
        paths[y]=dict(direct=prior.get(y,[]))
        if output['kind']=='PPL101':
            paths[y]['via']=[dict(body=x,kind=a.kind[x],label=labels[a.lookup[x]],
                                 inputs=prior[x],edge=int(j),contacts=n) for x,j,n in a.inputs(y)
                             if x in prior and x not in ac and x!=y]
    with reference.open() as f:
        measured=json.load(f)
    # Direct structural null. Even an arbitrary collection of AC trains
    # contributes identically zero into all point recipients when the
    # per-contact factor vanishes. This assertion is limited to that path.
    silent=all(w==0 for w in observed['ac_point_mv_per_contact'])
    gap=measured['figure2H']['excess_rise']
    return dict(graph=GRAPH_ID,cells=len(a.ids),pairs=len(a.src),
                condition='no_current',coverage=observed,ac_sources=origins,paths=paths,
                pairs_direct_to_lpn=sum(len(paths[y['target']]['direct']) for y in
                    observed['outputs'] if y['kind'].startswith('LPN_')),
                contacts_direct_to_lpn=sum(y['ac_contacts'] for y in observed['outputs']
                    if y['kind'].startswith('LPN_')),
                lpn_difference_of_rises_hz=gap,
                ac_point_contrast_hz=0 if silent else None,
                ac_current_omitted=silent,
                drawn_gaps_exclude_zero_point_contrast=bool(silent and
                    all(lo>0 or hi<0 for lo,_,hi in gap.values())),
                temperature_conditioning_established=False,biological_validation=False)


if __name__=='__main__':
    import sys
    root,reference,dest=map(Path,sys.argv[1:])
    result=audit(root,reference)
    dest.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['coverage'],result['pairs_direct_to_lpn'],result['contacts_direct_to_lpn'])
    for b,p in result['paths'].items():
        if 'via' in p:
            print(b,len(p['via']),[(r['kind'],r['body']) for r in p['via']][:8])
