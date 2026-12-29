"""Can leg feedback recruit a first spike in a currently silent motor pool?

Replay only the complete incoming rows of the affected cells. No neural
state, vision or learning is simulated on the rest of the graph.
"""
from collections import defaultdict
from io import BytesIO
from pathlib import Path
import json
import numpy as np

from .pitch_crossed import GRAPH_ID,SUSTAINED,read_archive
from .retinal_vertical import published
from .point_frontier import chemistry
from .flight_vision import FlightVision
from .pitch_response import assign
from .pitch_readout import depolarization
from .leg_sources import annotation,motor_roster
from .thermal_escape_replay import A,B,C,DELAY,REFRACTORY,REST,THRESHOLD,DT_MS
from .resident_pilot import RIGHT_KNEE_AFFERENT_BODY
from .live_thermal_bench import AristaTonicProbe,BASE
from .live_signed_point import Topology


def histories():
    with read_archive(SUSTAINED) as z:
        manifest=json.loads(z.read('sustained_manifest.json'))
        for folder in manifest['members']:
            meta=json.loads(z.read(folder+'/live.json'))
            if (meta['graph']!=GRAPH_ID or meta['model']!=manifest['point_model'] or
                    meta['induction'] or meta['spatial_apl'] or meta['dt_ms']!=DT_MS):
                raise ValueError('unmatched parent')
            with np.load(BytesIO(z.read(folder+'/live.npz')),allow_pickle=False) as f:
                yield meta,{k:f[k] for k in ('events','monitor','volts','receptor_ids')}


def cap(n):
    """Per-threshold-tick envelope in O(n) for one unit of synaptic weight.

    Choosing a spike at the oldest allowed lag eliminates the next R
    younger choices. Skipping it removes only that lag. No single schedule
    need achieve these optima at different evaluation times.
    """
    spacing=REFRACTORY+1
    lag=np.arange(n)
    kernel=C*(A**lag-B**lag)/(A-B)
    best=np.zeros(n)
    for t in range(DELAY+1,n):
        best[t]=max(best[t-1],kernel[t-DELAY]+best[max(0,t-spacing)])
    return best


def trials(a,top,unit,heat,sources,motor,meta,data):
    n=meta['end_tick']
    if top.owned!=meta['graded_pairs'] or len(data['volts'])!=n:
        raise ValueError('model boundary')
    grade={int(a.ids[t]) for op in top.operators for t in op[1]}
    excluded=heat|grade|set(map(int,data['receptor_ids']))|set(map(int,a.ids[top.continuous]))
    times=defaultdict(list)
    for t,b in data['events']:
        times[int(b)].append(int(t))
    index={b:np.array(ts,np.intp) for b,ts in times.items()}
    record={int(b):j for j,b in enumerate(data['monitor'])}
    if any(np.any(np.diff(tt)<=REFRACTORY) for tt in index.values()):
        raise ValueError('unexpected refractory interval')
    bound=cap(n)
    rows={}
    def inputs(y):
        if y not in rows:
            rows[y]=[(x,m*unit[a.lookup[x]]) for x,e,m in a.inputs(y)
                     if unit[a.lookup[x]]]
        return rows[y]

    def upper(y,variable):
        """variable maps each source to a lower bound on first emission.

        Fixed histories and the bound are combined BEFORE maximizing
        over threshold ticks. Inhibitory variable inputs may fall silent.
        """
        if y in excluded:
            raise ValueError(('unmodeled recipient',y))
        arr=np.zeros(n)
        weights=defaultdict(float)
        for x,w in inputs(y):
            if x in variable:
                if w>0:
                    weights[variable[x]]+=w
            elif x in index:
                tt=index[x]+DELAY
                arr[tt[tt<n]]+=w
        v=depolarization(arr)
        for start,w in weights.items():
            if start<n:
                v[start:]+=w*bound[:n-start]
        return v

    def where(v):
        t=int(np.argmax(v))
        hits=np.flatnonzero(v>THRESHOLD)
        return dict(max_mv=float(v[t]),tick=t,first_not_excluded=int(hits[0]) if len(hits) else None)

    saved={}
    for y in sorted(motor):
        if y in index:
            saved[y]=dict(recorded_first_spike=int(index[y][0]))
            continue
        v=upper(y,{})
        if y in record and not np.array_equal(data['volts'][:,record[y]],v):
            idx=np.flatnonzero(data['volts'][:,record[y]]!=v)[0]
            raise ArithmeticError(('motor reconstruction',y,int(idx),v[idx],data['volts'][idx,record[y]]))
        if np.any(v>THRESHOLD):
            raise ArithmeticError(('unexpected active recipient',y))
        saved[y]=dict(fixed=where(v),exact_voltage_replay=y in record)
    result={}
    for group,S in sources.items():
        causal={x:0 for x in S}
        # First hop is evaluated with every other incoming history held
        # fixed. A previously emitting or externally driven relay gets
        # the entire allowed envelope. No attribution to a particular
        # excitatory train follows from that relaxation.
        Z={z for y in motor for z,w in inputs(y) if z not in S and z!=y}
        mod={}
        stay=set()
        for z in sorted(Z):
            if not any(x in S for x,w in inputs(z)):
                continue
            if z in index or z in excluded:
                mod[z]=0
                continue
            h=np.flatnonzero(upper(z,causal)>THRESHOLD)
            if len(h):
                mod[z]=int(h[0])
            else:
                stay.add(z)
        cases={}
        for y in sorted(motor):
            if y in index:
                continue
            live=[z for z,w in inputs(y) if z in mod and z!=y]
            two=causal|{z:mod[z] for z in live}
            cases[y]=dict(direct_weights={x:float(w) for x,w in inputs(y) if x in S},
                direct=where(upper(y,causal)),with_one_relay=where(upper(y,two)),
                allowed_relays=live,
                excluded_relays=[z for z,w in inputs(y) if z in stay])
        result[group]=dict(sources=sorted(S),baseline_events={b:len(times[b]) for b in S},
                           relay_first_possible=mod,relay_silent=sorted(stay),motors=cases)
    return dict(ticks=n,recorded=saved,interventions=result)


def run():
    root=Path('resources')
    root.mkdir(exist_ok=True)
    a,vision,paths,_=published(root)
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    spec,labels,lock=chemistry(a,root)
    unit,_=assign(a,root,spec,labels,lock,'no_current')
    heat,_=AristaTonicProbe(a.ids,allocation='per_arista').project(0,BASE,1)
    heat=set(map(int,a.ids[heat]))
    roster=motor_roster(a,'R')
    motor=set(roster['main']+roster['accessory'])
    group={b for b,r in annotation(root).items() if r['rootSide']=='R' and
           a.kind[b] in ('SNpp39','SNpp41','SNpp50','SNpp51')}
    if RIGHT_KNEE_AFFERENT_BODY not in group:
        raise ValueError('unmatched right knee candidate')
    sources=dict(single={RIGHT_KNEE_AFFERENT_BODY},proln_named=group)
    out=dict(graph=GRAPH_ID,parent=SUSTAINED,roster=roster,
             threshold_mv=THRESHOLD,dt_ms=DT_MS,delay=DELAY,spacing=REFRACTORY+1,
             assumption='fixed remaining events, overapproximation through one relay, no force response',
             histories={})
    top=None
    for meta,data in histories():
        if top is None:
            top=Topology(a,paths,vision,labels,on_path='relay',vertical='bilateral',
                         l2_return_to=list(map(int,data['receptor_ids'])))
        report=trials(a,top,unit,heat,sources,motor,meta,data)
        out['histories'][meta['name']]=report
        for g,x in report['interventions'].items():
            for pool in ('main','accessory'):
                cases=[(y,x['motors'][y]) for y in roster[pool] if y in x['motors']]
                print('ACCESS',meta['name'],g,pool,len(cases),
                      *[max(((z[k]['max_mv'],y) for y,z in cases),default=None)
                        for k in ('direct','with_one_relay')],len(x['relay_first_possible']),len(x['relay_silent']),flush=True)
    Path('afferent.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for name,report in out['histories'].items():
        print('BOUND',name,json.dumps(report,allow_nan=False,separators=(',',':')))


if __name__=='__main__':
    run()
