"""Finite response at the externally anchored Mi1/Tm3 release operating point."""
from pathlib import Path
import json
import numpy as np
from reference.absorbed_light_assay import DARK,WIDTH,FLUX,SEED,MICROVILLI
from reference.absorbed_photons import Receptor
from reference.dark_conductance import LI_V,E_SYN
from reference.dark_gq import RATE_PER_G
from .l2_receptor_return import ReturnEye
from .retinal_vertical import GRAPH_ID,published
from .flight_vision import FlightVision
from .live_signed_point import Topology,LivePoint
from .thermal_escape_replay import DELAY,DT_MS,REST
from .point_frontier import chemistry
from .pitch_response import assign
from .molecular_ray import frame,first
from .graded_equilibrium import tangent
from .relay_operating import traces,certificate
from .landing_event_trace import VISUAL,DN
from .thermal_access import PPL,MOTOR_BODIES


def readings(a,kind):
    classes=('L1','L2','Mi1','Tm3','Pm2a','Li17','VS','DNp22',*VISUAL,*DN)
    rows={f:np.flatnonzero(kind==f) for f in classes}
    for f in ('T4','T5'):
        rows[f]=np.array([i for i,label in enumerate(kind) if str(label).startswith(f)],np.intp)
    for k,ids in [('PPL',PPL),('motor',MOTOR_BODIES)]:
        rows[k]=np.array([a.lookup[x] for x in ids],np.intp)
    return {k:x for k,x in rows.items() if len(x)}


def run():
    out,root=Path('vertical'),Path('resources')
    out.mkdir(exist_ok=True)
    root.mkdir(exist_ok=True)
    prior=Path('parent/intrinsic-full')
    parent=json.loads((prior/'response.json').read_text())
    with np.load(prior/'response.npz',allow_pickle=False) as z:ref=dict(z)
    anchor,times,tr=next(traces())
    if anchor!='on':raise ValueError('unexpected reference')
    offset={f:x[0]-REST for f,x in tr.items()}
    a,_,paths,_=published(root)
    spec,labels,lock=chemistry(a,root)
    units,_=assign(a,root,spec,labels,lock,'no_current')
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    cells=sorted(parent['molecular_bodies'])
    body=parent['aperture']
    graph=Topology(a,paths,vision,labels,on_path='relay',l2_return_to=cells,relay_offsets_mv=offset)
    if (parent['graph'],parent['vision'],parent['dt_ms'],parent['graded'],parent['delay'],
        parent['conditions']['before']['stop'])!=(GRAPH_ID,vision.identity,DT_MS,graph.owned,DELAY,DARK):
        raise ValueError('incompatible source')
    kind=np.array([a.kind[int(x)] for x in a.ids])
    groups=readings(a,kind)
    other=Path('earlier/graded-dark')
    loops=json.loads((other/'dark.json').read_text())['components']
    with np.load(other/'dark.npz',allow_pickle=False) as z:
        blocks=[np.array([a.lookup[int(x)] for x in z[f'body_{j}']]) for j in range(len(loops))]
    d,w,_,_=tangent(graph)
    gain=[certificate(d,w,b,kind=='L1') for b in blocks]
    print('FINITE_CERT',gain,flush=True)
    initial={}
    for b in cells:
        seed=SEED if b==body else [SEED,b]
        c=Receptor(MICROVILLI,seed).with_dark_source(RATE_PER_G,np.random.SeedSequence(seed).spawn(3)[2])
        initial[b]=c.checkpoint()
    empty=np.empty(0,np.intp)
    stim=np.zeros((1,len(a.ids)))
    def make():
        eye=ReturnEye(vision,initial,FLUX,resting_mv=LI_V,reversal_mv=E_SYN,share=1.)
        return LivePoint(graph,units,empty,retina=eye)
    obj=make()
    lo=obj.retina.rates(frame(vision,0.,0))[None,:]
    hi=lo.copy()
    j=cells.index(body)
    hi[0,j]=obj.retina.rates(frame(vision,1.,DARK))[j]
    l2=np.array([a.lookup[x] for x in parent['l2']])
    matches={}
    def step(point,name,index,rate):
        point.advance(point.tick,stim,induction=0,observe_nodes=empty,light=rate)
        eye=point.retina
        for field,value in [('receptors_from_dark_mV',point.v[eye.rows]-REST),
                            ('l2_from_dark_mV',point.v[l2]-REST),('return_nS',eye.used),
                            ('open',[x[1] for x in eye.last]),('photons',[len(x[0]) for x in eye.last])]:
            key=name+'_'+field
            difference=float(np.max(abs(ref[key][index]-value)))
            if difference:
                v=matches.setdefault(key,dict(tick=point.tick-1,max_abs=0.))
                v['max_abs']=max(difference,v['max_abs'])
    baseline=[]
    for t in range(DARK):
        step(obj,'before',t,lo)
        baseline.append([np.linalg.norm(obj.v[b]-REST) for b in blocks])
    baseline=np.array(baseline)
    info=[]
    for j,(b,item) in enumerate(zip(blocks,loops,strict=True)):
        period=item['ticks']
        y=baseline[:,j]
        start=first(y)
        n=(len(y)-start)//period if start is not None else 0
        rms=(np.sqrt(np.mean(y[start:start+n*period].reshape(n,period)**2,axis=1)).tolist() if n else [])
        info.append(dict(first=start,period_ticks=period,rms_norm_mV=rms,peak_norm_mV=float(y.max())))
    print('FINITE_DARK',len(obj.journal),info,flush=True)
    snap=obj.checkpoint()
    sham=make()
    sham.restore(snap)
    fork=len(obj.journal)
    ticks=parent['conditions']['pulse']['stop']-DARK
    arrays=dict(dark_norms=baseline,before_spikes=np.array(obj.journal,np.int64).reshape(-1,2))
    for f in groups:
        arrays['effect_'+f]=np.empty((ticks,2))
    for j in range(ticks):
        step(obj,'pulse',j,hi if j<WIDTH else lo)
        step(sham,'control',j,lo)
        for f,rows in groups.items():
            diff=obj.v[rows]-sham.v[rows]
            arrays['effect_'+f][j]=[diff.min(),diff.max()]
    effects={}
    for f,rows in groups.items():
        y=arrays['effect_'+f]
        effects[f]=dict(cells=len(rows),first_relative_tick=first(np.any(y!=0.,axis=1)),
                        min_mV=float(y.min()),max_mV=float(y.max()))
        if y.any():print('FINITE_OUT',f,effects[f],flush=True)
    for key,events in [('pulse',obj.journal[fork:]),('control',sham.journal)]:
        arrays[key+'_spikes']=np.asarray(events,np.int64).reshape(-1,2)
    print('FINITE_PAIR',len(obj.journal)-fork,len(sham.journal),matches,flush=True)
    report=dict(graph=GRAPH_ID,pairs=len(a.weights),nodes=len(a.ids),graded=graph.owned,
        prior='dark-relay-20261227',model=obj.identity,vision=vision.identity,chemistry=lock,
        input_landmark='Fig. 3a on, first sample, average of individual sigmoids',
        terminal_measured=False,dt_ms=DT_MS,induction=0,spatial_apl=False,intervention='relay_offsets_mv',
        source_differences=matches,small_gain=gain,dark=info,points={k:len(arrays[k+'_spikes'])
          for k in ('before','pulse','control')},paired=effects,activation_applied_to_body_count=int(graph.continuous.sum()),
        biological_acceptance=False)
    np.savez_compressed(out/'conditional.npz',**arrays)
    (out/'conditional.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
