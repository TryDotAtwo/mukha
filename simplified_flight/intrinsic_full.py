"""Let real molecular events reach the recurrent groups, retaining all point edges."""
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


class HoldOutput:
    """Diagnostic only. Clamp presynaptic deviations, not the receptors or queues."""
    def __init__(self,point):
        self.actual=point.joint
        self.rows=point.retina.rows
        if np.isin(self.rows,self.actual.targets).any():raise ValueError('clamp is also postsynaptic')

    def deliver(self,t,owners,v,ready):
        physical=v[self.rows]
        v[self.rows]=REST
        try:self.actual.deliver(t,owners,v,ready)
        finally:v[self.rows]=physical


def point_input(a,point,sources):
    top=point.topology
    r=top.routes
    hits=[]
    for i in sources:
        for j in point.retina.rows:
            u,v=(i,j) if top.outgoing else (j,i)
            lo,hi=r.indptr[u:u+2]
            m=r.data[lo:hi][r.indices[lo:hi]==v]
            for w in m:
                if w*point.units[i]:
                    b=int(a.ids[i])
                    hits.append(dict(source=b,kind=a.kind[b],target=int(a.ids[j]),
                                     contacts=int(w),weighted=float(w*point.units[i])))
    return hits


def metrics(records,blocks,start):
    if not records:return {},{}
    arrays={k:np.asarray(v) for k,v in zip(records[0],zip(*(x.values() for x in records)),strict=True)}
    stats={}
    for j,(rows,period,q) in enumerate(blocks):
        label='loop'+str(j)
        norm=arrays[label+'_norm']
        proj=arrays[label+'_proj']
        when=first(norm>0.)
        d=dict(first=None if when is None else start+when,
               peak_norm_mV=float(norm.max()),peak_cell_mV=float(arrays[label+'_max'].max()),
               end_norm_mV=float(norm[-1]),period_ticks=period)
        if when is not None:
            # Complete consecutive periods starting from first activity.
            k=(len(norm)-when)//period
            norm=norm[when:when+k*period].reshape(k,period)
            proj=proj[when:when+k*period].reshape(k,period)
            d.update(period_rms_norm_mV=np.sqrt(np.mean(norm**2,axis=1)).tolist(),
                period_plane_energy_fraction=np.divide((proj**2).sum(axis=1),(norm**2).sum(axis=1),
                  out=np.zeros(k),where=(norm**2).sum(axis=1)>0).tolist())
        stats[label]=d
    return arrays,stats


def run():
    out,root=Path('vertical'),Path('resources')
    out.mkdir(exist_ok=True)
    root.mkdir(exist_ok=True)
    path=Path('parent/intrinsic-retina')
    parent=json.loads((path/'intrinsic.json').read_text())
    prior=Path('earlier/graded-dark')
    lin=json.loads((prior/'dark.json').read_text())
    a,_,paths,_=published(root)
    spec,labels,lock=chemistry(a,root)
    units,_=assign(a,root,spec,labels,lock,'no_current')
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    cells=sorted(parent['projection']['driven'])
    body=parent['aperture']
    l2=np.array([a.lookup[x] for x in parent['projection']['l2']],np.intp)
    graph=Topology(a,paths,vision,labels,on_path='relay',l2_return_to=cells)
    if (parent['graph'],parent['vision'],parent['dt_ms'],parent['start_of_pulse'],
        parent['pulse_ticks'],parent['rate_per_g'],parent['sites'],lin['graph'],lin['delay'],
        lin['graded_pairs']+len(graph.l2_return[1]))!=(
        GRAPH_ID,vision.identity,DT_MS,DARK,WIDTH,RATE_PER_G,MICROVILLI,GRAPH_ID,DELAY,graph.owned):
        raise ValueError('wrong parent experiment')
    blocks=[]
    with np.load(prior/'dark.npz',allow_pickle=False) as p:
        for j,item in enumerate(lin['components']):
            rows=np.array([a.lookup[int(x)] for x in p[f'body_{j}']],np.intp)
            m=p[f'initial_mode_mv_{j}']
            basis=np.column_stack((m.real,m.imag))
            if np.linalg.matrix_rank(basis)!=2:raise ValueError('degenerate oscillation')
            blocks.append((rows,item['ticks'],np.linalg.qr(basis)[0]))
    initial={}
    for b in cells:
        seed=SEED if b==body else [SEED,b]
        c=Receptor(MICROVILLI,seed).with_dark_source(RATE_PER_G,np.random.SeedSequence(seed).spawn(3)[2])
        initial[b]=c.checkpoint()
    empty=np.empty(0,np.intp)
    stim=np.zeros((1,len(a.ids)))
    def make(state=None):
        eye=ReturnEye(vision,initial,FLUX,resting_mv=LI_V,reversal_mv=E_SYN,share=1.)
        obj=LivePoint(graph,units,empty,retina=eye)
        if eye.identity!=parent['owner']:raise ValueError('different molecular ownership')
        if state is not None:obj.restore(state)
        return obj

    point=make()
    low=point.retina.rates(frame(vision,0.,0))[None,:]
    if low.any():raise ValueError('unexpected light')
    high=low.copy()
    idx=cells.index(body)
    high[0,idx]=point.retina.rates(frame(vision,1.,DARK))[idx]
    output={}
    status={}
    cut=None
    names=('receptors_from_dark_mV','l2_from_dark_mV','return_nS','open')
    with np.load(path/'intrinsic.npz',allow_pickle=False) as p:expected=dict(p)

    def record(obj,name,stop):
        nonlocal cut
        t0=obj.tick
        k=len(obj.journal)
        records=[]
        failed=None
        while obj.tick<stop:
            t=obj.tick
            slot=t%DELAY
            emitted=obj.queued[slot,:obj.count[slot]].copy()
            pulse=name=='pulse' and DARK<=t<DARK+WIDTH
            try:obj.advance(t,stim,induction=0,observe_nodes=empty,light=high if pulse else low)
            except ValueError as e:
                if str(e)!='external receptor received unsupported point input':raise
                failed=dict(reason=str(e),tick=t,emit_tick=t-DELAY,edges=point_input(a,obj,emitted))
                if not failed['edges']:raise
                break
            eye=obj.retina
            row=dict(receptors_from_dark_mV=obj.v[eye.rows]-REST,l2_from_dark_mV=obj.v[l2]-REST,
                     return_nS=eye.used,open=[x[1] for x in eye.last],
                     photons=[len(x[0]) for x in eye.last],events=int(obj.count[slot]))
            for j,(rows,period,q) in enumerate(blocks):
                v=obj.v[rows]-REST
                label='loop'+str(j)
                row[label+'_norm']=np.linalg.norm(v)
                row[label+'_max']=np.max(abs(v))
                row[label+'_proj']=np.linalg.norm(q.T@v)
                if cut is None and name=='before' and v.any():
                    cut=obj.checkpoint()
                    print('DARK_CUT',t+1,j,int(a.ids[rows[np.argmax(abs(v))]]),flush=True)
            records.append(row)
        events=np.asarray(obj.journal[k:],np.int64).reshape(-1,2)
        arrays,stat=metrics(records,blocks,t0)
        detail=dict(start=t0,stop=obj.tick,failed=failed,events=len(events),
            first_event=events[0].tolist() if len(events) else None,loops=stat)
        if records:
            detail.update(photons=int(arrays['photons'].sum()),peak_l2_mV=float(abs(arrays[names[1]]).max()))
            if name!='held':
                compare={}
                for key in names:
                    x,y=arrays[key],expected[name+'_'+key][:len(records)]
                    if x.shape!=y.shape:raise ValueError('unmatched projected rows')
                    i=first(np.any(x!=y,axis=1))
                    compare[key]=dict(first_diff=None if i is None else i+t0,max_abs=float(abs(x-y).max()))
                detail['motif']=compare
            output.update({name+'_'+key:value for key,value in arrays.items()})
        output[name+'_spikes']=events
        if failed:print('DARK_FAILURE',failed['tick'],failed['edges'][:1],flush=True)
        print('DARK_RESULT',name,obj.tick,detail['first_event'],len(events),detail.get('motif'),flush=True)
        for j,item in stat.items():print('DARK_LOOP',name,j,item,flush=True)
        status[name]=detail
        return obj.valid

    if record(point,'before',DARK):
        snapshot=point.checkpoint()
        record(make(snapshot),'control',parent['ticks'])
        record(point,'pulse',parent['ticks'])
        if status['pulse']['failed'] is None and status['control']['failed'] is None:
            if status['control']['photons'] or status['pulse']['photons']!=parent['absorptions']:
                raise AssertionError('different photon exposure')
            dy=output['pulse_'+names[1]]-output['control_'+names[1]]
            status['paired']=dict(first_l2=first(dy.any(axis=1)),peak_l2_mV=float(abs(dy).max()))
            print('DARK_PAIR',status['paired'],flush=True)
    if cut is not None:
        held=make(cut)
        held.joint=HoldOutput(held)
        record(held,'held',DARK)
    np.savez_compressed(out/'response.npz',**output)
    report=dict(graph=GRAPH_ID,vision=vision.identity,model=point.identity,chemistry=lock,dt_ms=DT_MS,
        nodes=len(a.ids),pairs=len(a.weights),graded=graph.owned,delay=DELAY,induction=0,
        spatial_apl=False,molecular_bodies=cells,l2=parent['projection']['l2'],aperture=body,
        reference='graded-dark spatial plane and periods from relay-physiology-20261227',
        clamp_start=cut.tick if cut is not None else None,conditions=status,biological_acceptance=False)
    (out/'response.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
