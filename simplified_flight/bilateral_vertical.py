"""Type-declared bilateral vertical paths. No new synapses or fitted strengths."""
from collections import Counter
from .active_vs_transfer import extended
from .vertical_coverage import projection
from .t5_vs_opponency import (ACH_REVERSAL_MV,GLUCL_REVERSAL_MV,
                              ACH_MAX_RATE_PER_CONTACT_MS,GLUCL_MAX_RATE_PER_CONTACT_MS)


# Axonal T4/T5 feedback is a point-compartment hypothesis, not terminal geometry.
POLARITY={'T4c':1,'T5c':1,'LPi34':1,'T4d':-1,'T5d':-1,'LPi43':-1,'VS':-1}
AXON=('LPi34_T4d','LPi34_T5d','LPi43_T4c','LPi43_T5c')
RECIPROCAL=('LPi34_LPi43','LPi43_LPi34')
DIRECT=('T4d_VS','T4c_LPi34','T4d_LPi43','T5d_LPi43')


def bilateral(a,paths,labels):
    rows,counts=projection(a,paths,labels,all_vertical=True)
    for k in ('retina_to_l3','lamina_to_tm','tm_to_t5'):
        if counts[k]['old_only']:raise ValueError(('lost graded pair',k))
        if set(counts[k]['transmitter_sources'])!={'histamine' if k=='retina_to_l3' else 'acetylcholine'}:
            raise ValueError(('unexpected presynaptic chemistry',k))
    merged={**paths,**{k:rows[k] for k in ('retina_to_l3','lamina_to_tm','tm_to_t5')}}
    vs,lpi,dn,ext,rates,vpn=extended(a,merged,labels)
    by_type={k:sorted(b for b,t in a.kind.items() if t==k) for k in POLARITY}
    # An LPi without a direct VS output can still participate in reciprocal input.
    other=set(by_type['LPi34'])-set(lpi)
    if other:
        edges=[(x,y,n) for y in sorted(other) for x,_,n in a.inputs(y) if a.kind[x]=='T5c']
        if any(labels[a.lookup[x]]!='acetylcholine' for x,y,n in edges):
            raise ValueError('unexpected T5c chemistry')
        ext=[(key,v+edges if key=='T5c_LPi34' else v,rev) for key,v,rev in ext]
    for name in DIRECT+RECIPROCAL+AXON:
        src,dst=name.split('_')
        edges=[
            (x,y,n) for y in by_type[dst] for x,_,n in a.inputs(y) if a.kind[x]==src]
        inhibitory=src.startswith('LPi')
        nt=Counter(labels[a.lookup[x]] for x in {i for i,j,n in edges})
        print('BILATERAL',name,len(edges),sum(n for x,y,n in edges),dict(nt),flush=True)
        if not edges or set(nt)!={'glutamate' if inhibitory else 'acetylcholine'}:
            raise ValueError(('unsupported synapse family',name))
        ext.append((name,edges,GLUCL_REVERSAL_MV if inhibitory else ACH_REVERSAL_MV))
        rates[name]=GLUCL_MAX_RATE_PER_CONTACT_MS if inhibitory else ACH_MAX_RATE_PER_CONTACT_MS
    return merged,(vs,lpi,dn,ext,rates,vpn)
