"""Test the effect of removing the historic artificial sensory exception.

No biological parameter is estimated from movement or success. The live
sample ends at the first vehicle boundary exposing the old reset exception.
"""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np

from .thermal_access import NONREFRACTORY_ID as OLD_ID,NONREFRACTORY_ROW as OLD_ROW
from .thermal_escape_replay import A,B,C,REFRACTORY,REST,RESET,THRESHOLD,DELAY
from .flight_reinforcement import VP2
from .leg_sources import all_histories,conditional,CLOCK,LABELS,fetch,published,GRAPH_ID
from .active_visual_transfer import layouts
from .active_vs_transfer import extended
from .terminal_substitution import records


def interval(events):
    return min((b-a for a,b in zip(events,events[1:])),default=None)


def replay(incoming,block):
    v,g,ready=REST,0.,0
    emissions=[]
    for t,w in enumerate(incoming):
        if t<ready:continue
        v=REST+A*(v-REST)+C*g
        if v>THRESHOLD:
            emissions.append(t)
            v,g,ready=RESET,0.,t+block
        else:g=B*g+w
    return emissions


def recorded(out):
    root=Path('resources')
    root.mkdir(exist_ok=True)
    a,vision,paths,_=published(root)
    fetch(CLOCK,LABELS,root)
    spec,labels,conditional_labels,_=conditional(root,a,root)
    *_,extension,rates,vpn=extended(a,paths,labels)
    ids,_,_,operators,_,_=layouts(a,paths,vision.body_ids,extend=extension)
    if (a.lookup[OLD_ID]!=OLD_ROW or OLD_ID in ids or OLD_ID in {b for _,b,_ in VP2}):
        raise ValueError('exception no longer isolated from external or graded input')
    # Each graded source and all remaining point edges, preserving multiplicity.
    counts=np.bincount(a.src,minlength=len(a.ids))
    contacts=np.bincount(a.src,weights=a.weights,minlength=len(a.ids)).astype(np.int64)
    residual=counts.copy()
    remain=contacts.copy()
    for role,src,dst,amount,rev in operators:
        rows=np.array([a.lookup[ids[i]] for i in src])
        np.add.at(residual,rows,-1)
        np.add.at(remain,rows,-amount.astype(np.int64))
    if (residual<0).any() or (remain<0).any():raise ArithmeticError('graded ownership')
    groups={'R1-R6 mapped':set(map(int,vision.body_ids))}
    for kind in ('L1','L2','L3','APL','DPM'):
        groups[kind]={b for b,t in a.kind.items() if t==kind}
    names={a.kind[int(v)] for v in vision.body_ids}-{None,''}
    groups['same R type outside mapped set']={b for b,k in a.kind.items()
                   if k in names and b not in groups['R1-R6 mapped']}
    group_rows={k:np.array([a.lookup[b] for b in sorted(g)],dtype=np.intp) for k,g in groups.items()}
    census={}
    print('RETINA_TYPES',Counter(a.kind[int(v)] for v in vision.body_ids))
    for k,idx in group_rows.items():
        group=dict(n=len(idx),pairs=int(counts[idx].sum()),contacts=int(contacts[idx].sum()),
                   point_pairs=int(residual[idx].sum()),point_contacts=int(remain[idx].sum()))
        census[k]=group
        print('PHYS_GROUP',k,group)
    # Histories are complete from rest. Unknown interventions are not admissible.
    hist={}
    edges=a.inputs(OLD_ID)
    pre_ids={b for b,_,_ in edges}
    index={b:int(i) for b,i in a.lookup.items()}
    groupset=set().union(*groups.values())|pre_ids
    for key,n,events,unit in all_histories(spec,conditional_labels):
        if unit[OLD_ROW]!=0:raise ValueError('nonzero fast DPM transfer')
        by={}
        for t,b in events:
            if b in groupset:by.setdefault(int(b),[]).append(int(t))
        incoming=np.zeros(n)
        for x,e,contacts_x in edges:
            if x not in by:continue
            t=np.array(by[x])+DELAY
            incoming[t[t<n]]+=contacts_x*unit[index[x]]
        old=by.get(OLD_ID,[])
        if old!=replay(incoming,0):raise ArithmeticError(('historical exception not reproduced',key))
        current=replay(incoming,REFRACTORY)
        if any(j-i<=REFRACTORY for i,j in zip(current,current[1:])):
            raise ArithmeticError('point recovery interval broken')
        first=min(set(old)^set(current),default=None)
        grouped={}
        for k,g in groups.items():
            emitting=[b for b in g if b in by]
            grouped[k]=dict(events=sum(len(by[b]) for b in emitting),active=len(emitting),
                earliest=min(((by[b][0],int(b)) for b in emitting),default=None),
                emitted_nonzero_point_pairs=sum(len(by[b])*int(residual[index[b]])
                                     for b in emitting if unit[index[b]]))
        hist[key]=dict(old=old,current=current,first=first,isi_before=interval(old),
                       isi_after=interval(current),population=grouped)
    def summary(col):
        return [sum(len(r[col]) for r in hist.values()),
                min((interval(r[col]) for r in hist.values() if len(r[col])>1),default=None)]
    print('DPM_RESULT',OLD_ID,a.kind[OLD_ID],labels[OLD_ROW],len(hist),summary('old'),summary('current'),
          sum(r['first'] is not None for r in hist.values()))
    for k in groups:
        rows=[r['population'][k] for r in hist.values()]
        print('OBSERVED',k,'cases',sum(v['events']>0 for v in rows),'spikes',sum(v['events'] for v in rows),
              'max_active',max(v['active'] for v in rows),'nonzero_point_pairs',
              sum(v['emitted_nonzero_point_pairs'] for v in rows))
    return dict(graph=GRAPH_ID,anatomy=census,old_column=OLD_ROW,old_id=OLD_ID,label=labels[OLD_ROW],
                dpm_outgoing=int(counts[OLD_ROW]),dpm_zero_fast_only=True,histories=hist)


def live(out):
    from .pitch_session import setup,segment
    from .passive_pitch_contact_check import SPRING_REFERENCES_RAD
    from .leg_sources import RESPONSE,SIGNS,read_archive
    from io import BytesIO
    # Select the least expensive nonempty witness to a forbidden short interval.
    report=records()[0]
    violations=[]
    for key,row in report['rows'].items():
        if row['start']:continue
        old=row['events'].get(str(OLD_ID),[])
        violations.extend((j,key) for i,j in zip(old,old[1:]) if j-i<=REFRACTORY)
    if not violations:raise ValueError('no discriminating archived event')
    witness,key=min(violations)
    condition,trial=key.rsplit('_',1)
    arm,variant=condition.split('-',1)
    blind=trial=='blind'
    angle=min(SPRING_REFERENCES_RAD) if blind else float(trial)
    sim,ctx,observe=setup(Path('resources'),condition,angle,reuse=False,occluded=blind)
    end=(witness//sim.neural_ticks+1)*sim.neural_ticks
    c=sim.pilot.circuit
    if c.units[OLD_ROW] or OLD_ROW in c.topology.rows:raise ValueError('additional DPM pathway')
    info=segment(sim,arm,end,observe,out/'trace.npz')
    with read_archive(SIGNS if variant in ('per_cell','no_current') else RESPONSE) as z:
        path,=[p for p in z.namelist() if p.endswith('/response.json') and
               json.loads(z.read(p))['condition']==condition]
        with np.load(BytesIO(z.read(path[:-4]+'npz'))) as q:
            original=q[trial+'_events']
    original=original[original[:,0]<end]
    actual=c.evidence()[0]
    times=lambda arr:arr[arr[:,1]==OLD_ID,0].tolist()
    new=times(actual)
    old=times(original)
    changed=set(new)^set(old)
    same=np.array_equal(original[original[:,1]!=OLD_ID],actual[actual[:,1]!=OLD_ID])
    result=dict(context=ctx,observed=info,parent=key,end=end,old=old,current=new,
                first=min(changed,default=None),violating_parent_tick=witness,
                outside_identical=same,isi_before=interval(old),isi_after=interval(new))
    print('LIVE_DPM',key,end,witness,len(old),len(new),interval(old),interval(new),same)
    if (not same or not changed or witness not in old or
            any(j-i<=REFRACTORY for i,j in zip(new,new[1:]))):
        (out/'mismatch.json').write_text(json.dumps(result,allow_nan=False))
        raise ArithmeticError('DPM evidence mismatch')
    return result


if __name__=='__main__':
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    name=sys.argv[1]
    data={'recorded':recorded,'live':live}[name](out)
    (out/(name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
