"""Short engineering test of live molecular voltage on one registered ray."""
import json
from pathlib import Path
import numpy as np

from .embodied import EyeFrame
from .flight_vision import FlightVision
from .live_signed_point import Topology,LivePoint
from .molecular_eye import MolecularEye
from .pitch_response import assign
from .point_frontier import chemistry
from .retinal_vertical import GRAPH_ID,published
from .thermal_escape_replay import DT_MS,REST,THRESHOLD,DELAY


def same(x,y):
    if type(x)!=type(y):raise AssertionError('snapshot type')
    if hasattr(x,'__dataclass_fields__'):
        for field in x.__dataclass_fields__:same(getattr(x,field),getattr(y,field))
    elif isinstance(x,(tuple,list)):
        for a,b in zip(x,y,strict=True):same(a,b)
    elif isinstance(x,np.ndarray):
        if x.shape!=y.shape or x.dtype!=y.dtype or x.tobytes()!=y.tobytes():
            raise AssertionError('snapshot array')
    elif x!=y:raise AssertionError('snapshot value')


def frame(vision,value,tick):
    image=np.full(vision.image_shape,value,np.float32)
    return EyeFrame(tick,image,image)


def first(x):
    return int(np.flatnonzero(x)[0]) if np.any(x) else None


def first_order(graph,point,mon,count_in,l1_positions,emit_delta,observed_rate,observed_step):
    """High precision isolated first change through the same two owners.

    Sum every tonic source at each destination. Until the first arrival the
    equilibrium step cancels exactly, including all recurrent terms.
    """
    from decimal import Decimal as D, localcontext
    from .thermal_escape_replay import A
    def activation(x,cfg):
        return ((1-(-D(DT_MS)/D(cfg['release_tau_ms'])).exp())*
                (1/(1+(-x/D(cfg['rise_mv'])).exp())-D('.5')))
    def charge(g,j):
        return (1-(-D(DT_MS)*g).exp())*j/g
    with localcontext() as ctx:
        # Keep over twice the decimal precision needed to round back to FP64.
        ctx.prec=2*(np.finfo(float).precision+2)
        zero=D(0)
        cfg0=graph.operators[0][3]
        src,dst,counts,cfg=graph.operators[-2]
        start=[int(mon[i]) for i in l1_positions]
        neighbors=mon[1+len(count_in):]
        targets=start+neighbors.tolist()
        base={j:[zero,zero] for j in targets}
        for _,ends,n,c in graph.operators:
            inside=np.isin(ends,targets)
            for k in np.flatnonzero(inside):
                j=int(ends[k])
                g=D(c['max_rate_per_contact_ms'])*int(n[k])/2
                base[j][0]+=g
                base[j][1]+=g*(D(c['chloride_mv'])-D(REST))
        def signal(j,amount,c):
            g,cur=base[j]
            inc=amount*D(c['max_rate_per_contact_ms'])*(1-(-D(DT_MS)/D(c['receptor_tau_ms'])).exp())
            return inc,charge(g+inc,cur+inc*(D(c['chloride_mv'])-D(REST)))-charge(g,cur)
        dpre=activation(D(float(emit_delta)),cfg0)
        l1drive={}
        for i,j in zip(l1_positions,start,strict=True):
            _,v=signal(j,count_in[i-1]*dpre,cfg0)
            l1drive[j]=activation(v*D(A),cfg)
        result=[]
        for i,j in enumerate(neighbors):
            k=np.flatnonzero((dst==j)&np.isin(src,start))
            if not len(k):raise AssertionError('not an L1 neighbor')
            x=sum(int(counts[e])*l1drive[int(src[e])] for e in k)
            inc,v=signal(j,x,cfg)
            result.append(dict(body=int(graph.ids[j]),n=int(counts[k].sum()),ideal_rate=float(inc),
                  rate_delta=float(observed_rate[i]),ideal_mv=float(v),
                  correctly_rounded_delta_mv=float(D(REST)+v)-REST,live_delta_mv=float(observed_step[i])))
        return result


def run():
    root,out,parent=Path("resources"),Path("vertical"),Path("reference_run")
    root.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    saved=json.loads((parent/"before.json").read_text())
    protocol=json.loads((parent/"result.json").read_text())
    a,_,paths,_=published(root)
    spec,labels,lock=chemistry(a,root)
    gain,_=assign(a,root,spec,labels,lock,"no_current")
    vision=FlightVision.from_files(root/"status.csv",root/"body_ids.npy",ray_profile="mcns")
    graph=Topology(a,paths,vision,labels,on_path="relay")
    body=int(min(vision.body_ids[vision.registered_mask()]))
    row=a.lookup[body]
    edges=[(int(y),int(n)) for key in ('l1','l2','retina_to_l3')
           for x,y,n in paths[key] if x==body]
    immediate={y:n for y,n in edges}
    if len(edges)!=len(immediate) or not {'L1','L2'}<={a.kind[b] for b in immediate}:
        raise ValueError('incomplete direct path')
    l1={y for y in immediate if a.kind[y]=='L1'}
    downstream=sorted({int(y) for x,y,n in graph.on_edges if x in l1})
    targets=[body,*sorted(immediate),*downstream]
    monitor=np.array([a.lookup[b] for b in targets],np.intp)
    unowned=int(np.count_nonzero(a.src==row))-len(immediate)
    print("SINGLE_BODY",body,edges,len(downstream),unowned,flush=True)

    def fresh():
        eye=MolecularEye(vision,{body:saved},protocol['photon_rate_s'])
        return LivePoint(graph,gain,monitor,retina=eye)

    point=fresh()
    start,_,off,_=protocol["ticks"]
    width=off-start
    light=point.retina.rates(frame(vision,1.,0))[None,:]
    dark=point.retina.rates(frame(vision,0.,width))[None,:]
    if dark.any() or not light.all():raise AssertionError('camera range')
    drive=np.zeros((1,len(a.ids)))
    control=np.empty(0,np.intp)
    with np.load(parent/"response.npz",allow_pickle=False) as ref:
        delta=ref['light'][:,0]-ref['dark'][:,0]
        expected_events=list(zip(ref['event_tick']-start,ref['event_offset_s'],ref['population_rank'],strict=True))
    emit=first(delta)
    split=emit+1
    arrive=emit+DELAY
    relay=arrive+1+DELAY
    stop=int(delta.argmax())+1+2*DELAY+1
    actual=[]
    # From the published contacts, independently of the scatter/release operator.
    cfg=graph.operators[0][3]
    change=.5*np.tanh(delta[emit]/(2*cfg['rise_mv']))*(-np.expm1(-DT_MS/cfg['release_tau_ms']))
    factor=change*cfg['max_rate_per_contact_ms']*(-np.expm1(-DT_MS/cfg['receptor_tau_ms']))
    ort=point.owners[0][0]
    idx=np.searchsorted(ort.target_indices,[a.lookup[y] for y in immediate])
    baseline=ort.baseline_conductance_rate_per_ms
    expected=np.zeros_like(baseline)
    expected[idx]=np.array(list(immediate.values()))*factor

    def step(p,t):
        p.advance(t,drive,induction=0,observe_nodes=control,light=light if t<width else dark)

    second=point.owners[-2][0]
    neighbors=monitor[1+len(immediate):]
    sel=np.searchsorted(second.target_indices,neighbors)
    base2=second.baseline_conductance_rate_per_ms[sel]
    for t in range(stop):
        step(point,t)
        events,opened,current=point.retina.last[0]
        actual.extend((t,when,rank) for when,rank in events)
        if t==emit:
            state=point.checkpoint()
            route=state.graded[0]
            if np.array_equal(route.history[t%len(route.history)],route.history[(t-1)%len(route.history)]):
                raise AssertionError('split missed changed release')
        if t==arrive-1 and not np.array_equal(ort.conductance_rate_per_ms,baseline):
            raise AssertionError('early delivery')
        if t==relay-1:
            if not np.array_equal(second.conductance_rate_per_ms[sel],base2):
                raise AssertionError('early second leg')
        if t==relay:
            rates=second.conductance_rate_per_ms[sel]-base2
            check=first_order(graph,point,monitor,[immediate[b] for b in sorted(immediate)],
                    [targets.index(y) for y in l1],delta[emit],rates,point.v[neighbors]-REST)
        if t==arrive:
            got=ort.conductance_rate_per_ms-baseline
            if not np.array_equal(got!=0,expected!=0) or not expected.any():
                raise AssertionError('wrong active targets')
            error=float(np.max(abs(got-expected)))
            # Existing analytical vs FP64 graph tolerance, on the incremental signal.
            np.testing.assert_allclose(got,expected,rtol=1e-10,atol=1e-8)
            print('SINGLE_ORT',emit,arrive,float(change),float(max(got)),error,flush=True)
    events,voltage=point.evidence()
    if (actual!=expected_events or not np.array_equal(voltage[:,0],REST+delta[:stop]) or
            not (voltage[:,0]>THRESHOLD).any() or any(b==body for t,b in events)):
        raise AssertionError('wrong optical history, voltage or point event')
    if len(events) and events[0,0]<=relay:
        raise AssertionError('not an isolated silent first-delivery test')
    resumed=fresh()
    resumed.restore(state)
    for t in range(split,stop):step(resumed,t)
    same(point.checkpoint(),resumed.checkpoint())
    same(voltage[split:],resumed.evidence()[1])
    same(events[events[:,0]>=split],resumed.evidence()[0])

    obs=voltage-REST
    groups=['R1-6' if i==0 else a.kind[b] for i,b in enumerate(targets)]
    summary={}
    for group in dict.fromkeys(groups):
        block=obs[:,np.array(groups)==group]
        t=first(np.any(block!=0,axis=1))
        summary[group]=dict(cells=block.shape[1],first_tick=t,
            min_mv=float(block.min()),max_mv=float(block.max()),
            first_active=0 if t is None else int((block[t]!=0).sum()))
        if group in ('L1','L2','L3') and (t!=arrive or not (block[t]<0).all()):
            raise AssertionError((group,'wrong sign or delay'))
        if group in ('Mi1','Tm3'):
            summary[group]['strict_first_voltage']=t==relay and bool((block[t]>0).all())
        print('SINGLE_GROUP',group,summary[group],flush=True)

    for i,rec in enumerate(check):
        block=obs[:,1+len(immediate)+i]
        rec['kind']=groups[1+len(immediate)+i]
        rec['first_tick']=first(block)
        rec['initial_positive']=bool(rec['first_tick'] is not None and block[rec['first_tick']]>0)
        print('PRECISION',rec,flush=True)
    strict=all(rec['first_tick']==relay and rec['initial_positive'] for rec in check)
    print('FIRST_VOLTAGE_CRITERION',strict,flush=True)
    result=dict(first_step=check,strict_first_voltage=strict,graph=GRAPH_ID,nodes=len(a.ids),pairs=len(a.weights),graded_pairs=graph.owned,
        chemistry=lock,circuit=point.identity,retina=point.retina.identity,vision=vision.identity,
        selection='minimum registered body ID',receptor=body,direct=edges,other_output_pairs=unowned,
        incoming_pairs=int(a.ptr[row+1]-a.ptr[row]),sites=saved['sites'],absorptions=len(actual),
        dt_ms=DT_MS,origin=start,flash_ticks=width,rate_s=float(light[0,0]),
        first_release=emit,first_arrival=arrive,first_relay_prediction=relay,delay=DELAY,
        delta_release=float(change),absolute_rate_error_per_ms=error,rest_mv=REST,
        first_above_point_threshold=first(voltage[:,0]>THRESHOLD),point_events=len(events),
        ticks=stop,split=split,resumed_same_bytes=True,induction=0,
        biological_acceptance=False,scope='one dark-referenced receptor, graded feedforward, uncalibrated',
        groups=summary)
    np.savez_compressed(out/'single.npz',body=np.array(targets),group=np.array(groups),
        tick=np.arange(stop),delta_mv=obs,point_events=events,ort_target=a.ids[ort.target_indices[idx]],
        ort_expected=expected[idx],ort_observed=got[idx])
    (out/'single.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('SINGLE_FINISHED',body,split,stop,len(events),len(actual),result['first_above_point_threshold'],flush=True)
    if not strict: print('FIRST_VOLTAGE_MISS numerical report saved; original criterion failed',flush=True)


if __name__=="__main__":
    run()
