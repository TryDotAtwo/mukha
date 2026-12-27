"""Count candidate vertical channels before any voltage or downstream readout."""
from collections import Counter
from .vs_visual_population import RELAY_TO_LAMINA
from .active_vs_transfer import paths_to_vs


def projection(a,paths,labels,*,all_vertical=False):
    vs,lpi,_,ext,_=paths_to_vs(a)
    rows={k:list(v) for k,v in paths.items() if k in ('l1','l2')}
    rows.update({k:v for k,v,_ in ext})
    for targets,kind,key in [(vs,'T4d','T4d_VS'),(lpi,'T4c','T4c_LPi34')]:
        rows[key]=[(x,y,n) for y in targets for x,_,n in a.inputs(y) if a.kind[x]==kind]
    allowed=RELAY_TO_LAMINA['T5']
    # Use the union of all direct and opponent endpoint bodies, independent of side.
    t5=sorted({x for k in ('T5d_VS','T5c_LPi34') for x,_,_ in rows[k]})
    if all_vertical:
        t5=sorted(y for y,k in a.kind.items() if k in ('T5c','T5d'))
    direction=[(x,y,n) for y in t5 for x,_,n in a.inputs(y) if a.kind[x] in allowed]
    medulla=[(x,y,n) for y in sorted({x for x,_,_ in direction})
             for x,_,n in a.inputs(y) if a.kind[x]==allowed[a.kind[y]]]
    first=[(x,y,n) for y in sorted({x for x,_,_ in medulla if a.kind[x]=='L3'})
           for x,_,n in a.inputs(y) if x in a.receptors]
    rows.update(retina_to_l3=first,lamina_to_tm=medulla,tm_to_t5=direction)
    report={}
    for k,edges in rows.items():
        current=paths.get(k,[] if k.startswith('T4') else edges)
        def by_side(e):
            return {s:len({y for _,y,_ in e if a.side[y]==s}) for s in ('L','R',None)}
        nt=Counter(str(labels[a.lookup[i]]) for i in {x for x,_,_ in edges})
        report[k]=dict(prior=len(current),pairs=len(edges),contacts=sum(n for x,y,n in edges),
                       old_only=len(set(current)-set(edges)),prior_targets=by_side(current),targets=by_side(edges),
                       transmitter_sources=dict(nt))
        print('COVERAGE',k,report[k],flush=True)
    return rows,report
