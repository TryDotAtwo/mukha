"""Five molecular membranes on the anatomically closed, clamped L2 motif."""
from pathlib import Path
import json
import numpy as np

from reference.absorbed_light_assay import DARK,WIDTH,FLUX,SEED,MICROVILLI
from reference.absorbed_photons import Receptor
from reference.dark_conductance import LI_V,E_SYN
from reference.dark_gq import RATE_PER_G
from .l2_current import Projection
from .l2_receptor_return import ReturnEye
from .retinal_vertical import GRAPH_ID,published
from .flight_vision import FlightVision
from .live_signed_point import Topology
from .thermal_escape_replay import A,DELAY,DT_MS,REST,THRESHOLD
from .point_frontier import chemistry
from .molecular_ray import frame,first,same


class Motif:
    def __init__(self,a,graph,vision,initial,anchor):
        rows=[a.lookup[b] for b in sorted(initial)]
        self.eye=ReturnEye(vision,initial,FLUX,resting_mv=LI_V,reversal_mv=E_SYN,share=1.)
        self.eye.bind(graph)
        self.proj=Projection(a,graph,rows,anchor)
        if not np.array_equal(self.proj.sources,self.proj.joint.targets):
            raise ValueError('L2 integrator has an unrepresented cell')
        self.k=0

    def step(self,rates):
        t=self.k
        p=self.proj
        # Same passive preparation and pre-delivery sampling as LivePoint.
        p.v[p.sources]=REST+A*(p.v[p.sources]-REST)
        if np.any(p.v[p.sources]>THRESHOLD):
            raise ArithmeticError(('L2 threshold outside projection',t))
        self.eye.advance(t,rates,p.v)
        p.joint.deliver(t,p.owners,p.v,p.ready)
        self.eye.no_return(p.v)
        self.k+=1
        return (p.v[p.rows]-REST,p.v[p.sources]-REST,self.eye.used,
                [cell[1] for cell in self.eye.last])

    def snapshot(self):
        p=self.proj
        return (self.k,p.v[p.rows],p.v[p.sources],self.eye.checkpoint(self.k),
                tuple(o.checkpoint() for o,_ in p.owners))

    def resume(self,saved):
        t,rv,lv,eye,forward=saved
        p=self.proj
        p.v[p.rows],p.v[p.sources]=rv,lv
        self.eye.restore(t,eye,p.v)
        for (o,_),state in zip(p.owners,forward,strict=True):
            if state.tick!=t:raise ValueError('forward time')
            o.restore(state)
        self.k=t

    def record(self,stop,lo,hi):
        records=[]
        photons=[]
        attempts=[]
        while self.k<stop:
            t=self.k
            records.append(self.step(hi if DARK<=t<DARK+WIDTH else lo))
            for j,c in enumerate(self.eye.cells):
                photons.extend((t,j,*a) for a in self.eye.last[j][0])
                attempts.extend((t,j,*a) for a in c.last_dark)
        return tuple(map(np.asarray,zip(*records))),photons,attempts


def run():
    out,root,prior=Path('vertical'),Path('resources'),Path('parent')
    out.mkdir(exist_ok=True)
    root.mkdir(exist_ok=True)
    from zipfile import ZipFile
    with ZipFile('retinal-return.zip') as archive:
        parent=json.loads(archive.read('l2-current/lic_loop.json'))
        pulse=json.loads(archive.read('l2-return/loop.json'))
    a,_,paths,_=published(root)
    _,labels,_=chemistry(a,root)
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    if (GRAPH_ID,vision.identity,DELAY)!=(pulse['graph'],pulse['vision'],pulse['delay']):
        raise ValueError('parent mismatch')
    body=pulse['receptor']
    cells=sorted(parent['interventions']['local']['driven'])
    graph=Topology(a,paths,vision,labels,on_path='relay',l2_return_to=cells)
    initial={}
    for b in cells:
        # The original aperture retains the optical RNG of the parent run.
        seed=SEED if b==body else [SEED,b]
        c=Receptor(MICROVILLI,seed).with_dark_source(RATE_PER_G,np.random.SeedSequence(seed).spawn(3)[2])
        initial[b]=c.checkpoint()
    def make():
        return Motif(a,graph,vision,initial,a.lookup[body])
    obj=make()
    if obj.proj.info!=parent['interventions']['local']:raise ValueError('different projection')
    i=obj.proj.anchor
    off=obj.eye.rates(frame(vision,0.,0))
    high=off.copy()
    high[i]=obj.eye.rates(frame(vision,1.,DARK))[i]
    pre,nothing,background=obj.record(DARK,off,off)
    rv,l2,g,opened=pre
    print('GQ_DARK',len(background),len(nothing),opened.max(),rv.min(),rv.max(),l2.min(),l2.max(),flush=True)
    split=obj.snapshot()
    # The clock state is serialized as ordinary JSON before injection into the child.
    eye,route=split[3]
    ref,cells_at=eye
    portable=split[:3]+(((ref,tuple(json.loads(json.dumps(cells_at,allow_nan=False)))),route),split[4])
    stop=DARK+pulse['steps']
    bright,hits,source=obj.record(stop,off,high)
    child=make()
    child.resume(portable)
    replay,again,again_source=child.record(stop,off,high)
    same(bright,replay)
    same(child.snapshot(),obj.snapshot())
    if again!=hits or source!=again_source:raise AssertionError('restart changed arrivals')
    control=make()
    control.resume(portable)
    dark,none,shadow=control.record(stop,off,off)
    if none or nothing or [x[:-1] for x in source]!=[x[:-1] for x in shadow]:
        raise AssertionError('exposure contamination or mismatched dark proposals')
    with np.load(prior/'absorbed-light/response.npz',allow_pickle=False) as record:
        expect=[(t,i,u,j) for t,u,j in zip(record['event_tick'],record['event_offset_s'],
                                          record['population_rank'],strict=True)]
    if hits!=expect or not hits:raise AssertionError('optics changed')
    accepted=[x[0] for x in background if x[-1]]
    k=first(opened.any(axis=1))
    lag=first(l2.any(axis=1))
    dv=bright[0]-dark[0]
    dy=bright[1]-dark[1]
    start=first(dv.any(axis=1))
    read=first(dy.any(axis=1))
    print('GQ_TIMES',accepted,k,lag,start,read,flush=True)
    if not accepted or k is None or k<accepted[0] or lag is None or lag<k+DELAY:
        raise AssertionError('dark path has no attributed response')
    if start is None or read is None or read<start+DELAY:raise AssertionError('unexpected visual response')
    print('GQ_SIGNAL',len(hits),len(source),float(abs(dv[:,i]).max()),dy.min(),dy.max(),flush=True)
    keys=('receptors_from_dark_mV','l2_from_dark_mV','return_nS','open')
    arrays={name+'_'+key:x for name,z in [('before',pre),('pulse',bright),('control',dark)]
            for key,x in zip(keys,z,strict=True)}
    np.savez_compressed(out/'intrinsic.npz',**arrays)
    info=dict(graph=GRAPH_ID,vision=vision.identity,owner=obj.eye.identity,projection=obj.proj.info,
        sites=MICROVILLI,aperture=body,dt_ms=DT_MS,rate_per_g=RATE_PER_G,ticks=stop,
        start_of_pulse=DARK,pulse_ticks=WIDTH,absorptions=len(hits),dark_proposals=background,
        pulse_proposals=source,sham_proposals=shadow,first_dark_open=k,first_l2=lag,
        dark_l2_peak_abs_mv=float(abs(l2).max()),dark_receptor_peak_abs_mv=float(abs(rv).max()),
        pulse_l2_peak_abs_effect_mv=float(abs(dy).max()),first_paired_voltage=start,
        first_paired_l2=read,checkpoint_equal=True,absorptions_equal=True,
        full_cns_trajectory=False,biological_acceptance=False)
    (out/'intrinsic.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
