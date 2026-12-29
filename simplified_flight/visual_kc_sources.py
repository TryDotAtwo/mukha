"""Conditional point histories at adult visual KC candidates.

All other graph inputs remain fixed. No new simulation, pair rewiring or calibration.
"""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import json
import sys
import numpy as np
from numba import njit
from pyarrow.feather import read_table
from .visual_contact_access import read_inputs,contrast
from .thermal_escape_replay import A,B,C,DELAY,DT_MS,THRESHOLD,REFRACTORY,REST,RESET
from .retinal_vertical import staged,GRAPH_ID
from .ambient_live import Topology,FlightVision,chemistry,assign,AristaTonicProbe,BASE


@njit
def replay(arrival):
    n,r=arrival.shape
    fired=np.zeros((n,r),np.bool_)
    peak=np.full(r,REST)
    for i in range(r):
        v,trace,ready=REST,0.,0
        for t in range(n):
            if t<ready:
                continue
            v=REST+A*(v-REST)+C*trace
            peak[i]=max(v,peak[i])
            if v>THRESHOLD:
                fired[t,i]=True
                v=RESET
                trace=0.
                ready=t+REFRACTORY
            else:
                trace=B*trace+arrival[t,i]
    return fired,peak


def envelope(w):
    # A point source cannot fire before ready, nor at ready itself:
    # that tick integrates from RESET and g=0 before new inputs arrive.
    # Drop all negative inputs and use the peak of the geometrically
    # decaying trace at every tick. Exact over the encoded coefficients.
    if not (0<A<1 and 0<B<1 and C>0 and RESET==REST<THRESHOLD and REFRACTORY>0):
        raise ValueError('unsupported point dynamics')
    a,b,c=map(Fraction,(A,B,C))
    s=REFRACTORY+1
    gain=c/((1-a)*(1-b**s))
    limit=Fraction(THRESHOLD)-Fraction(REST)
    peaks=[gain*sum(map(Fraction,j)) for j in w]
    return dict(spacing_ticks=s,unit_bound_mv_per_mv=float(gain),
                max_depolarization_mv=float(max(peaks)),threshold_gap_mv=float(limit),
                excluded=sum(x<=limit for x in peaks),targets=len(peaks),
                have_excitatory_source=sum(x>0 for x in peaks))


def source_rows(a,top,unit,kind,superclass,targets,excluded):
    cells=[int(y) for y in targets if y not in excluded]
    if not cells:
        raise ValueError('no pure point targets')
    rows=[]
    for y in cells:
        r=[]
        for e in range(a.ptr[y],a.ptr[y+1]):
            src=int(a.src[e])
            b=int(a.ids[src])
            m=int(a.weights[e])
            if m!=top.delivery_graph.csr.data[e]:
                raise ValueError(('unexpected graded pair',e))
            k=kind[src] or ''
            role=('aMe12' if k=='aMe12' else 'KC' if k.startswith('KC') else
                  'APL' if k=='APL' else superclass[src] or 'unspecified')
            r.append((b,role,m,m*float(unit[src])))
        rows.append(r)
    return cells,rows


def probe(a,rows,cells,histories,n,point_sources):
    visual={'visual_projection','aMe12'}
    partitions={'projection':visual,'aMe12':{'aMe12'},'KC':{'KC'}}
    ids=[int(a.ids[y]) for y in cells]
    out=dict(targets=len(cells),incoming={},isolated_bounds={},fixed_context={})
    roles=set(q for row in rows for _,q,_,_ in row)
    for role in sorted(roles):
        block=[(b,m,w) for row in rows for b,q,m,w in row if q==role]
        active={b for b,_,w in block if w!=0}
        out['incoming'][role]=dict(pairs=len(block),contacts=sum(m for _,m,_ in block),
               excitation=sum(m for _,m,w in block if w>0),
               inhibition=sum(m for _,m,w in block if w<0),
               zero_unit=sum(m for _,m,w in block if w==0),
               transmitting_sources=contrast(active,histories))
    for key,Q in partitions.items():
        positive=[[w for b,q,_,w in r if q in Q and w>0] for r in rows]
        exceptional={b for r in rows for b,q,_,w in r if q in Q and w>0 and b not in point_sources}
        out['isolated_bounds'][key]=envelope(positive) if not exceptional else dict(
                unsupported_sources=sorted(exceptional))
    times=[{b:np.array(t,np.int64)+DELAY for b,t in h.items()} for h in histories]
    def evaluate(s,exclude=(),only=None,swap=()):
        inputs=np.zeros((n,len(rows)))
        for j,r in enumerate(rows):
            for b,role,m,w in r:
                if not w or role in exclude or (only is not None and role not in only):
                    continue
                sched=times[1-s if role in swap else s]
                if b in sched:
                    t=sched[b]
                    inputs[t[t<n],j]+=w
        return replay(inputs)
    for s,name in enumerate(('minus','plus')):
        base,peak=evaluate(s)
        for j,b in enumerate(ids):
            if list(np.flatnonzero(base[:,j]))!=histories[s].get(b,[]):
                raise ArithmeticError(('baseline',name,b,np.flatnonzero(base[:,j]),histories[s].get(b)))
        row=out['fixed_context'][name]=dict(baseline_recovered=True,active_ids=[
                    b for j,b in enumerate(ids) if base[:,j].any()],controls={})
        for action,args in [('original',None),('no_projection',dict(exclude=visual)),
                ('swap_projection',dict(swap=visual)),('only_projection',dict(only=visual)),
                ('no_KC',dict(exclude={'KC'})),('only_KC',dict(only={'KC'})),
                ('swap_KC',dict(swap={'KC'}))]:
            z,p=(base,peak) if args is None else evaluate(s,**args)
            changes=z!=base
            different=changes.any(axis=0)
            first=None
            if different.any():
                t,j=map(int,np.argwhere(changes)[0])
                first=dict(tick=t,body=ids[j],baseline=bool(base[t,j]))
            row['controls'][action]=dict(spikes=int(z.sum()),active=int(z.any(axis=0).sum()),
                    altered_trains=int(different.sum()),changed_events=int(changes.sum()),
                    first_change=first,max_depolarization_mv=float(p.max()-REST))
    return out

def bind_recordings(root,folder):
    left,right,histories,lit=read_inputs(folder)
    a,_,paths,_=staged(root)
    spec,labels,lock=chemistry(a,root)
    unit,_=assign(a,root,spec,labels,lock,'no_current')
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    # The voltage offsets affect graded dynamics only. Here we bind their
    # ownership and reject targets in any graded operator, without updating it.
    top=Topology(a,paths,vision,labels,on_path='relay',l2_return_to=sorted(lit),vertical='bilateral')
    if top.owned!=left['graded_pairs']:
        raise ValueError('different graded topology')
    tab=read_table(root/'nodes.feather',columns=['bodyId','type','superclass'])
    if not np.array_equal(tab['bodyId'].to_numpy(),a.ids):
        raise ValueError('row identity')
    kind=np.asarray(tab['type'].to_pylist(),object)
    superclass=tab['superclass'].to_pylist()
    heat,_=AristaTonicProbe(a.ids,allocation='per_arista').project(0,BASE,1)
    external={a.lookup[b] for b in lit}
    nonpoint=external|set(np.flatnonzero(top.continuous))
    graded=set(int(x) for op in top.operators for x in op[1])
    excluded=graded|nonpoint|set(heat)
    point={int(a.ids[j]) for j in range(len(a.ids)) if j not in nonpoint}
    if any(any(np.diff(tt).min(initial=REFRACTORY+1)<=REFRACTORY for tt in h.values())
           for h in histories):
        raise ValueError('point train has unexpected spacing')
    return (left,right,histories,a,top,unit,labels,kind,superclass,excluded,point,external,nonpoint)


def run(root,folder):
    (left,right,histories,a,top,unit,labels,kind,superclass,
     excluded,point,external,nonpoint)=bind_recordings(root,folder)
    report=dict(graph=GRAPH_ID,model=left['model'],dt_ms=DT_MS,ticks=left['end_tick'],
             angles=[left['angle_deg'],right['angle_deg']],graded_pairs=int(top.owned),
             fixed_other_histories=True,targets={},photoreceptors={})
    for k in ('KCg-d','KCab-p'):
        targets=np.flatnonzero(kind==k)
        cells,rows=source_rows(a,top,unit,kind,superclass,targets,excluded)
        report['targets'][k]=dict(unmodeled_ids=[int(a.ids[y]) for y in targets if y in excluded],
                **probe(a,rows,cells,histories,left['end_tick'],point))
    for k in sorted(set(s for s in kind if (s or '').startswith(('R7','R8')) or s=='R1-R6')):
        i=set(np.flatnonzero(kind==k))
        to_ame=[(int(a.src[e]),int(a.weights[e]),int(top.delivery_graph.csr.data[e]))
             for d in np.flatnonzero(kind=='aMe12') for e in range(a.ptr[d],a.ptr[d+1])
             if a.src[e] in i]
        report['photoreceptors'][k]=dict(cells=len(i),lit=len(i&external),
              assigned_hex=sum(a.hexes[int(a.ids[x])] is not None for x in i),
              to_ame_contacts=sum(m for x,m,w in to_ame),
              to_ame_pending_point=sum(w for x,m,w in to_ame),
              to_ame_nonzero_point=sum(w for x,m,w in to_ame if unit[x] and x not in nonpoint),
              transmitters=dict(Counter(labels[x] for x in {y for y,_,_ in to_ame})))
    (folder/'sources.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,allow_nan=False))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
