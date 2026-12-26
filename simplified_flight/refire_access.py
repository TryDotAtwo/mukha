"""Full graph test of source timing and completeness of the leg output roster."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pyarrow.feather import read_table

from .point_spacing import PointClosure
from .retinal_vertical import GRAPH_ID, published
from .resident_pilot import EXTENSOR_BODIES, FLEXOR_BODIES
from .thermal_access import NONREFRACTORY_ID, NONREFRACTORY_ROW, PPL, cases
from .thermal_relay_bound import TARGETS


def motor_roster(a,side):
    # Use the source type and metadata, not a predicted MANC identity.
    categories={'Ti extensor MN':'extensors','Ti flexor MN':'main','Acc. ti flexor MN':'accessory'}
    rows={key:[] for key in categories.values()}
    with Path('reports/malecns_motor_candidates.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            kind=row['source_type_label']
            if (row['somaNeuromere']=='T1' and row['somaSide']==side and
                    row['exitNerve']=='ProLN' and kind in categories):
                i=int(row['bodyId'])
                if a.lookup[i]!=int(row['graph_index']) or a.kind[i]!=kind:
                    raise ValueError(('inconsistent motor annotation',i))
                rows[categories[kind]].append(i)
    for key,kind in zip(('extensors','main'),(EXTENSOR_BODIES,FLEXOR_BODIES),strict=True):
        if not set(kind)<=set(rows[key]):
            raise ValueError('present readout differs from published candidates')
    return {k:sorted(v) for k,v in rows.items()}


def describe(a,s,period,upper,history,forced,roster):
    active=set(map(int,a.ids[period>0]))
    def cell(b):
        i=a.lookup[b]
        return dict(body=b,kind=a.kind[b],possible=bool(period[i]),exogenous=b in forced,
                    interval_lower_ticks=int(period[i]) or None,
                    graph_plus_r8_mv=int(upper[i])/s.scale)
    remaining=np.flatnonzero(period==0)
    highest=int(a.ids[remaining[np.argmax(upper[remaining])]]) if len(remaining) else None
    other=remaining[[a.kind[int(a.ids[i])]!='R8y' for i in remaining]]
    relay=int(a.ids[other[np.argmax(upper[other])]]) if len(other) else None
    return dict(exogenous=sorted(forced),eligible_count=len(active),
                admitted_types=sorted(set(str(a.kind[b]) for b in active-forced)),
                history=history,limiting=cell(highest) if highest else None,
                limiting_except_r8=cell(relay) if relay else None,
                teachers=[cell(x) for x in PPL],relays=[cell(x) for x in TARGETS],
                motor={k:[cell(x) for x in v] for k,v in roster.items()})


def run(root,recorded,out):
    a,_,_,_=published(root)
    roster=motor_roster(a,'R')
    selected=cases(a)
    if int(a.ids[NONREFRACTORY_ROW])!=NONREFRACTORY_ID:
        raise ValueError('unexpected sensory exception')
    with np.load(recorded/'joint_cut.npz',allow_pickle=False) as f:
        if not np.array_equal(f['body'],a.ids):
            raise ValueError('input order')
        optical=f['external_kick'].copy()
        recorded_sources=set(map(int,a.ids[f['point_interval']>0]))
    for x in selected['warm']:
        optical[a.lookup[x]]=0
    if any(a.kind[int(b)]!='R8y' for b in a.ids[optical!=0]):
        raise ValueError('non-optical kick after dropping VP2')
    # The four previously proposed right-leg sensory classes are a
    # superset diagnostic, not a claim of identical mechanical tuning.
    cols=['bodyId','type','entryNerve','rootSide']
    rows=read_table(root/'nodes.feather',columns=cols).to_pydict()
    extra={b for b,k,nerve,side in zip(*(rows[c] for c in cols),strict=True)
           if nerve=='ProLN' and side=='R' and k in {'SNpp39','SNpp41','SNpp51','SNpp53'}}
    acc=set(roster['accessory'])
    missing=sorted(set(roster['main'])-set(FLEXOR_BODIES))
    print('MOTOR_ROSTER',json.dumps(roster),'unused_main',missing,flush=True)
    results=dict(graph=GRAPH_ID,source_motor_labels=roster,unread_main=missing,extra_afferents=sorted(extra),
                 current_readout=sorted((*FLEXOR_BODIES,*EXTENSOR_BODIES)),cases={})
    saved=dict(body=a.ids)
    previous=set()
    for case,drive,forced in [
            ('arbitrary_vp2',np.zeros_like(optical),selected['warm']),
            ('joint',optical,selected['combined']),
            ('accessory',optical,selected['combined']|acc),
            ('four_sensory_types',optical,selected['combined']|acc|extra)]:
        solver=PointClosure(a.ptr,a.src,a.weights,drive,[NONREFRACTORY_ROW])
        period,upper,history=solver.solve({a.lookup[b] for b in forced})
        possible=set(map(int,a.ids[period>0]))
        if not previous<=possible or (case=='joint' and not recorded_sources<=possible):
            raise ArithmeticError('source inclusion control failed')
        previous=possible
        result=describe(a,solver,period,upper,history,forced,roster)
        results['cases'][case]=result
        saved[case+'_interval']=period
        saved[case+'_ceiling_units']=upper
        result['units_per_mv']=solver.scale
        result['packed_ages']=len(solver.h)
        print('REFIRE',case,'rounds',len(history),'total',len(possible),'additional',len(possible-forced),
              'PPL',sorted(possible.intersection(PPL)),
              'motor',sorted((possible-forced).intersection(set().union(*roster.values()))),
              'relay',result['limiting_except_r8'],flush=True)
        for b in sorted(set(TARGETS)|set(PPL)|set().union(*roster.values())):
            if b not in forced:
                i=a.lookup[b]
                print('REGION',case,b,int(period[i]),int(upper[i])/solver.scale)
        out.mkdir(exist_ok=True)
        (out/'refire.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
        np.savez_compressed(out/'refire.npz',**saved)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('recorded'),Path('vertical'))
