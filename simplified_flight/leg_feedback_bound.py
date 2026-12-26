"""Can peripheral input, alone or with recorded activity, start a flexor?"""
from collections import Counter,defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pyarrow.feather import read_table

from .pitch_readout import GRAPH_ID,published,observations,conditional,profile,depolarization
from .thermal_escape_replay import A,B,C,DELAY,REFRACTORY,THRESHOLD,REST
from .refire_access import motor_roster
from .thermal_access import NONREFRACTORY_ID
from .resident_pilot import RIGHT_KNEE_AFFERENT_BODY
from .vertical_archives import RESPONSE,CLOCK,LABELS,fetch


def train_bound(n):
    # An eligible cell starts from reset with g=0. The threshold test
    # precedes the kick, so firing again takes at least R+1 ticks.
    lag=np.arange(n)
    kernel=C*(A**lag-B**lag)/(A-B)
    best=np.zeros(n)
    spacing=REFRACTORY+1
    for age in range(1,n):
        best[age]=max(best[age-1],kernel[age]+best[max(0,age-spacing)])
    return best[np.maximum(0,lag-DELAY)]


def cohorts(a,root):
    table=read_table(root/'nodes.feather',columns=['bodyId','class','subclass','rootSide','entryNerve'])
    records=table.to_pylist()
    right={r['bodyId']:r['subclass'] for r in records if r['class']=='mechanosensory_proprioceptive'
           and r['rootSide']=='R' and r['entryNerve']=='ProLN'}
    kind={a.kind[b] for b in right if b==RIGHT_KNEE_AFFERENT_BODY}
    if not kind or NONREFRACTORY_ID in right: raise ValueError('invalid peripheral candidates')
    groups={'sensor':{RIGHT_KNEE_AFFERENT_BODY},'type':{b for b in right if a.kind[b] in kind},
            'chordotonal':{b for b in right if right[b]=='chordotonal organ'},
            'campaniform':{b for b in right if right[b]=='campaniform sensilla'},'all':set(right)}
    print('PERIPHERY',{k:len(v) for k,v in groups.items()},flush=True)
    return groups


def optimistic(a,post,source_sets,gain,arrivals,limit):
    # The only released variables are the named direct inputs. The rest
    # of the activity is fixed. Dropping all negative events gives a second,
    # more permissive test. Never add an afferent twice.
    n=len(limit)
    direct={x:int(w) for x,e,w in a.inputs(post) if x in source_sets['all']}
    peaks={}
    for k,sources in source_sets.items():
        y=np.zeros(n)
        pos=np.zeros(n)
        total=0.
        for x,e,m in a.inputs(post):
            scale=gain[a.lookup[x]]*m
            if x in sources:
                total+=max(0.,scale)
            elif x in arrivals and scale:
                tt=arrivals[x]
                y[tt]+=scale
                if scale>0: pos[tt]+=scale
        supply=total*limit
        full=depolarization(y)+supply
        over=depolarization(pos)+supply
        peaks[k]=dict(contacts=sum(w for x,w in direct.items() if x in sources),
                      source_max_mv=float(supply.max()),max_mv=float(full.max()),
                      no_inhibition_mv=float(over.max()),when=int(np.argmax(full)))
    return direct,peaks


def run(root,folder,out):
    fetch(CLOCK,LABELS,folder)
    a,_,_,_=published(root)
    spec,_,labels,_=conditional(folder,a,root)
    groups=cohorts(a,root)
    roster=motor_roster(a,'R')
    # Inspect all one-interneuron routes from the chosen afferent to the
    # main flexors. Do not choose a high-gain relay from observed responses.
    relay={x for b in roster['main'] for x,e,m in a.inputs(b)
           if any(y in groups['sensor'] for y,e,w in a.inputs(x))}
    targets=sorted(set(roster['main'])|relay)
    print('LEG_TARGETS',roster,'relay',[(x,a.kind[x]) for x in sorted(relay)],flush=True)
    reports={}
    active=Counter()
    links={}
    reference={}
    for meta,z in observations():
        if meta['graph']!=GRAPH_ID or meta['profile']!=spec or meta['induction']:
            raise ValueError('archived graph or sign profile')
        key=meta['condition']
        unit=profile(spec,labels,key.split('-',1)[1])
        n=meta['ticks']
        limit=train_bound(n)
        for k in meta['episodes']:
            rec=z[k+'_events']
            outgoing=defaultdict(list)
            relevant=set(targets)|set().union(*roster.values())|groups['all']
            for t,b in rec:
                outgoing[int(b)].append(int(t))
            arrival={b:t+DELAY for b,t in ((b,np.array(v,dtype=np.intp)) for b,v in outgoing.items())}
            arrival={b:t[t<n] for b,t in arrival.items()}
            result={}
            for post in targets:
                direct,result[post]=optimistic(a,post,groups,unit,arrival,limit)
                links[post]=direct
            events={b:outgoing[b] for b in relevant if b in outgoing}
            active.update({b:len(v) for b,v in events.items()})
            angle=np.degrees(z[k+'_body'][:,3])
            reference[key+'_'+k]=[float(angle.min()),float(angle.max()),float(np.ptp(angle))]
            reports[key+'_'+k]=dict(selected_emissions=events,bound=result)
    for b in targets:
        maximum={k:[max(r['bound'][b][k][field] for r in reports.values())
            for field in ('contacts','max_mv','no_inhibition_mv')] for k in groups}
        print('LEG_BOUND',b,a.kind[b],active[b],maximum,flush=True)
    print('LEG_EVENTS',[(b,a.kind[b],active[b]) for b in sorted(active) if active[b]],flush=True)
    print('KNEE_DEG',min(a[0] for a in reference.values()),max(a[1] for a in reference.values()),
          max(a[2] for a in reference.values()),flush=True)
    out.mkdir(exist_ok=True)
    summary=dict(graph=GRAPH_ID,source=RESPONSE,groups={k:sorted(v) for k,v in groups.items()},
                 types={b:a.kind[b] for b in targets+sorted(groups['all'])},roster=roster,
                 anatomy=links,events=active,reference_angle_deg=reference,results=reports,
                 spacing_ticks=REFRACTORY+1,delay=DELAY,threshold=THRESHOLD,
                 scope='point impulse envelope for frozen non-intervened arrivals, no feedback prediction')
    (out/'leg.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('recorded'),Path('vertical'))
