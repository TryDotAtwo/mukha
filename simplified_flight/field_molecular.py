"""Paired full-field molecular pulse on the registered MaleCNS receptors."""
from pathlib import Path
from time import perf_counter
import json
import resource
import numpy as np
from reference.absorbed_light_assay import WIDTH,FLUX,SEED,MICROVILLI
from reference.absorbed_photons import Receptor
from reference.dark_conductance import LI_V,E_SYN,dark
from reference.dark_gq import RATE_PER_G
from reference.packed_receptor import PackedReceptor
from .l2_receptor_return import ReturnEye
from .retinal_vertical import GRAPH_ID,published
from .flight_vision import FlightVision
from .live_signed_point import Topology,LivePoint
from .point_frontier import chemistry
from .pitch_response import assign
from .molecular_ray import frame,first,same
from .relay_operating import traces
from .relay_live import readings
from .thermal_escape_replay import A,DT_MS,REST,THRESHOLD


def new_cell(seed):
    c=Receptor(MICROVILLI,seed).with_dark_source(RATE_PER_G,np.random.SeedSequence(seed).spawn(3)[2])
    c.state=dark(float(LI_V))
    return c


class PackedEye(ReturnEye):
    cell_type=PackedReceptor

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.cells=tuple(self.cell_type(cell) for cell in self.cells)

    def restore(self,tick,saved,v):
        super().restore(tick,saved,v)
        self.cells=tuple(self.cell_type(cell) for cell in self.cells)


def agreement(n,cell_type=PackedReceptor):
    """Same supported molecular population and streams across the real pulse."""
    from .l2_current import G0
    ref=new_cell(SEED)
    cell=cell_type(Receptor.restore(ref.checkpoint()))
    light=opened=attempts=0
    for t in range(n):
        rate=FLUX if t<WIDTH else 0.
        args=(t,rate)
        x=ref.advance(*args,tonic=(G0,E_SYN))
        y=cell.advance(*args,tonic=(G0,E_SYN))
        if (x!=y or cell.last_dark!=ref.last_dark or
                np.asarray(cell.state).tobytes()!=np.asarray(ref.state).tobytes()):
            raise AssertionError(('different molecular output at tick',t,x,y,cell.state,ref.state))
        light+=len(y[0])
        opened+=y[1]
        attempts+=len(cell.last_dark)
        if t+1==WIDTH//2:
            at=cell.checkpoint()
            same(at,ref.checkpoint())
            cell=cell_type(Receptor.restore(at))
    same(ref.checkpoint(),cell.checkpoint())
    if not min(light,opened,attempts):raise AssertionError(('insensitive path',light,opened,attempts))
    print('PACKED_AGREE',n,light,opened,attempts,cell.n,flush=True)
    return dict(ticks=n,photons=light,open_ticks_sum=opened,spontaneous_proposals=attempts,
                packed_restore=WIDTH//2,checkpoint_identical=True)


def run():
    out,root=Path('vertical'),Path('resources')
    out.mkdir(exist_ok=True)
    root.mkdir(exist_ok=True)
    parent=json.loads(Path('parent/intrinsic-full/response.json').read_text())
    phase=parent['conditions']['pulse']
    length=phase['stop']-phase['start']
    check=agreement(length)
    key,_,tr=next(traces())
    if key!='on':raise ValueError('reference')
    offset={f:x[0]-REST for f,x in tr.items()}
    a,_,paths,_=published(root)
    spec,labels,lock=chemistry(a,root)
    units,_=assign(a,root,spec,labels,lock,'no_current')
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    if (GRAPH_ID,vision.identity)!=(parent['graph'],parent['vision']):raise ValueError('wrong graph')
    cells=sorted(map(int,vision.body_ids[vision.registered_mask()]))
    graph=Topology(a,paths,vision,labels,on_path='relay',l2_return_to=cells,relay_offsets_mv=offset)
    base={x:new_cell(SEED if x==parent['aperture'] else [SEED,x]).checkpoint() for x in cells}
    empty=np.empty(0,np.intp)
    stim=np.zeros((1,len(a.ids)))
    def make():
        eye=PackedEye(vision,base,FLUX,resting_mv=LI_V,reversal_mv=E_SYN,share=1.)
        return LivePoint(graph,units,empty,retina=eye)
    pulse=make()
    sham=make()
    sham.restore(pulse.checkpoint())
    del base
    lo=pulse.retina.rates(frame(vision,0.,0))[None,:]
    hi=pulse.retina.rates(frame(vision,1.,0))[None,:]
    if lo.any() or not hi.any():raise AssertionError('empty contrast')
    print('FIELD',len(cells),len(graph.l2_return[1]),int((hi>0.).sum()),hi.min(),hi.max(),flush=True)
    groups=readings(a,np.array([a.kind[int(x)] for x in a.ids]))
    groups['R']=pulse.retina.rows
    eligible=np.flatnonzero(~(graph.continuous|pulse.external))
    arm=('pulse','sham')
    traces_out={}
    events={}
    clocks={}
    top={}
    for name in arm:
        events[name]=np.zeros(len(cells),np.int64)
        clocks[name]=[]
        top[name]=[]
    curves={k:[] for k in groups}
    start=perf_counter()
    for t in range(length):
        for name,obj in zip(arm,(pulse,sham),strict=True):
            i=int(eligible[np.argmax(obj.v[eligible])])
            peak=float(REST+A*(obj.v[i]-REST))
            top[name].append((peak,int(a.ids[i])))
            obj.advance(t,stim,induction=0,observe_nodes=empty,light=hi if obj is pulse and t<WIDTH else lo)
            events[name]+=np.fromiter((len(row[0]) for row in obj.retina.last),np.int64,count=len(cells))
            clocks[name].extend((t,j,*q[:-1]) for j,c in enumerate(obj.retina.cells) for q in c.last_dark)
        for label,index in groups.items():
            delta=pulse.v[index]-sham.v[index]
            curves[label].append((delta.min(),delta.max(),np.linalg.norm(delta)))
        if pulse.journal or sham.journal:break
    elapsed=perf_counter()-start
    if clocks['pulse']!=clocks['sham'] or events['sham'].sum() or not events['pulse'].sum():
        raise ValueError('mismatched clocks or exposure')
    result=dict(graph=GRAPH_ID,model=pulse.identity,chemistry=lock,vision=vision.identity,
        nodes=len(a.ids),pairs=len(a.weights),graded_pairs=graph.owned,l2_returns=len(graph.l2_return[1]),
        registered=len(cells),microvilli_per_body=MICROVILLI,clock_check=check,ticks=pulse.tick,
        window=length,dt_ms=DT_MS,flux_per_s=FLUX,pulse_ticks=WIDTH,induction=0,spatial_apl=False,
        proposals=len(clocks['pulse']),first_hits={},effects={},advance_wall_s=elapsed,
        max_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),biological_acceptance=False)
    print('FIELD_RESOURCE',pulse.tick,elapsed,result['max_rss_kib'],result['proposals'])
    traces_out['body']=np.array(cells,np.int64)
    for name,obj in zip(arm,(pulse,sham),strict=True):
        peak=np.asarray(top[name])
        k=int(peak[:,0].argmax())
        body=int(peak[k,1])
        traces_out[name+'_photons']=events[name]
        traces_out[name+'_pre']=peak[:,0]
        traces_out[name+'_winner']=peak[:,1].astype(np.int64)
        row=result['first_hits'][name]=dict(photons=int(events[name].sum()),lit=int((events[name]>0).sum()),
            peak_mV=float(peak[k,0]),tick=k,body=body,kind=a.kind[body],
            spike_ids=[body_id for tick,body_id in obj.journal])
        print('FIELD_POINT',name,row,flush=True)
    for name,series in curves.items():
        y=np.array(series)
        traces_out['response_'+name]=y
        item=result['effects'][name]=dict(n=len(groups[name]),first=first(y[:,2]),
            min_mV=float(y[:,0].min()),max_mV=float(y[:,1].max()),peak_norm_mV=float(y[:,2].max()))
        if item['first'] is not None:print('FIELD_SIGNAL',name,item)
    np.savez_compressed(out/'field.npz',**traces_out)
    (out/'field.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
