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
