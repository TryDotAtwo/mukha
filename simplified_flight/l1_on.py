"""Type-defined, graded L1 hypothesis for the published matrix, without fitting.

Use only directly annotated L1 glutamatergic sources. Receptor identity
and the transfer of the existing LPi kinetics are *hypotheses*. Retain
other pairs under their previous owner. No new edges or stimuli.
"""
from collections import Counter
from .t5_vs_opponency import GLUCL_REVERSAL_MV,GLUCL_MAX_RATE_PER_CONTACT_MS

TARGETS=('Mi1','Tm3')


def direct(a,labels):
    pairs=[]
    for kind in TARGETS:
        cells=sorted(y for y,k in a.kind.items() if k==kind)
        candidates=[(x,y,n) for y in cells for x,_,n in a.inputs(y) if a.kind[x]=='L1']
        nt=Counter(labels[a.lookup[x]] for x,y,n in candidates)
        selected=[(x,y,n) for x,y,n in candidates if labels[a.lookup[x]]=='glutamate']
        print('ON_INPUT',kind,len(cells),dict(nt),len(selected),sum(n for x,y,n in selected),
              len({y for _,y,_ in selected}),flush=True)
        if not selected:
            raise ValueError(('no signed direct pairs for',kind))
        pairs.extend(selected)
    return ('L1_GluCl',pairs,GLUCL_REVERSAL_MV),GLUCL_MAX_RATE_PER_CONTACT_MS


def relay_outputs(a,labels,point,*,offsets_mv=None):
    """All outputs, including recurrence. No selection by postsynaptic behavior."""
    from .t5_vs_opponency import ACH_REVERSAL_MV,ACH_MAX_RATE_PER_CONTACT_MS
    from .retinal_vertical import PARAMETERS
    import numpy as np

    graded=np.array([a.kind[int(b)] in TARGETS for b in a.ids],dtype=bool)
    edges=np.flatnonzero(graded[a.src])
    src=np.asarray(a.src[edges],dtype=np.intp)
    dst=np.searchsorted(a.ptr,edges,side='right')-1
    counts=point[edges].copy()
    nt=Counter(labels[j] for j in np.unique(src))
    print('ON_RELEASE',int(graded.sum()),len(edges),int(counts.sum()),len(np.unique(dst)),
          dict(nt),flush=True)
    if not len(edges) or set(nt)!={'acetylcholine'} or np.any(counts<=0):
        raise ValueError('relay transmitter or ownership conflict')
    config=dict(PARAMETERS,chloride_mv=ACH_REVERSAL_MV,
                max_rate_per_contact_ms=ACH_MAX_RATE_PER_CONTACT_MS)
    if offsets_mv is not None:
        if set(offsets_mv)!=set(TARGETS):raise ValueError('incomplete source populations')
        # Same hypothesis for every member of a type, no anatomical matching
        # or gain choice based on downstream response.
        config['source_offsets_mv']={int(i):tuple(offsets_mv[a.kind[int(a.ids[i])]])
                                     for i in np.unique(src)}
    point[edges]=0
    graded.flags.writeable=False
    return graded,(src,dst,counts,config)
