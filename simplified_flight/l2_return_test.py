"""One weak pulse on the same previously selected registered receptor."""
from pathlib import Path
import json
import numpy as np
from reference.absorbed_light_assay import WIDTH,FLUX
from reference.dark_conductance import LI_V,E_SYN
from .retinal_vertical import GRAPH_ID,published,PARAMETERS
from .flight_vision import FlightVision
from .live_signed_point import LivePoint,Topology
from .thermal_escape_replay import A,DELAY,DT_MS,REST
from .l2_receptor_return import ReturnEye
from .point_frontier import chemistry
from .pitch_response import assign
from .molecular_ray import first,frame,same


def run():
    root,out,prior=Path('resources'),Path('vertical'),Path('parent')
    root.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    saved=json.loads((prior/'absorbed-light/before.json').read_text())
    protocol=json.loads((prior/'molecular-ray/single.json').read_text())
    a,_,paths,_=published(root)
    spec,labels,lock=chemistry(a,root)
    gain,_=assign(a,root,spec,labels,lock,'no_current')
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    body=int(min(vision.body_ids[vision.registered_mask()]))
    if (body,vision.identity,GRAPH_ID,DELAY)!=(protocol['receptor'],protocol['vision'],protocol['graph'],protocol['delay']):
        raise ValueError('different aperture, anatomy or clock')
    graph=Topology(a,paths,vision,labels,on_path='relay',l2_return_to=[body])
    keys,src,dst,n,edges=graph.l2_return
    if len(src)!=1 or graph.owned!=protocol['graded_pairs']+len(src):
        raise ValueError('previous one-partner diagnostic not applicable')
    pre=int(src[0])
    post=int(dst[0])
    if not any(x==body and y==a.ids[pre] for x,y,count in paths['l2']):
        raise ValueError('no forward partner')
    r=graph.routes
    col,val=(pre,post) if graph.outgoing else (post,pre)
    lo,hi=map(int,r.indptr[col:col+2])
    if np.any(r.data[lo:hi][r.indices[lo:hi]==val]):
        raise AssertionError('duplicate contribution in final point graph')
    print('L2_PAIR',body,int(a.ids[pre]),int(edges[0]),int(n[0]),flush=True)
    def make(f):
        eye=ReturnEye(vision,{body:saved},FLUX,resting_mv=LI_V,reversal_mv=E_SYN,share=f)
        return LivePoint(graph,gain,np.array([post,pre]),retina=eye)
    active,held=make(1.),make(0.)
    high=active.retina.rates(frame(vision,1.,0))[None,:]
    low=active.retina.rates(frame(vision,0.,WIDTH))[None,:]
    stop=protocol['ticks']
    stim=np.zeros((1,len(a.ids)))
    empty=np.empty(0,np.intp)

    def step(obj):
        t=obj.tick
        obj.advance(t,stim,induction=0,observe_nodes=empty,light=high if t<WIDTH else low)
        eye=obj.retina
        arrival,opened,pA=eye.last[0]
        if obj.journal:raise ArithmeticError(('unexpected spike',obj.journal[0]))
        return (eye.cells[0].state[0],obj.v[pre]-REST,eye.incoming()[0],eye.used[0],
                opened,pA,eye.cells[0].state[-1],len(arrival)),arrival

    records=[]
    optical=[]
    emit=None
    state=None
    for t in range(stop):
        rec,arr=step(active)
        alt,other=step(held)
        if arr!=other:raise AssertionError('unequal exposures')
        records.append((rec,alt))
        optical.append(arr)
        if emit is None and rec[4]:emit=t
        if emit is not None and t==emit+DELAY+1:
            state=active.checkpoint()
            route=state.retina[1]
            if route.release[0]>=.5 or rec[2]!=rec[3]:
                raise AssertionError('inactive split')
    if state is None:raise AssertionError('no release in window')
    child=make(1.)
    child.restore(state)
    for t in range(state.tick,stop):
        obs,arr=step(child)
        same(np.asarray(records[t][0]),np.asarray(obs))
        if arr!=optical[t]:raise AssertionError('input history changed on resume')
    same(active.checkpoint(),child.checkpoint())

    on,off=np.asarray(records).transpose(1,0,2)
    g0=active.retina.base_nS
    recv=first(on[:,2]!=g0)
    used=first(on[:,3]!=g0)
    dv=on[:,0]-off[:,0]
    first_v=first(dv)
    l2_first=first(on[:,1])
    print('L2_TIMES',emit,l2_first,state.tick,recv,used,first_v,flush=True)
    if (l2_first!=emit+DELAY or recv!=l2_first+1+DELAY or used!=recv+1 or
        not np.array_equal(on[:-1,2],on[1:,3]) or (off[:,3]!=g0).any() or
        first_v is None or first_v<used or on[recv,2]>=g0 or dv[first_v]>=0):
        raise AssertionError('causal timing or sign')

    # Independent convolution. With this single L2 input the published
    # contact multiplicity cancels in fractional release. Do not infer a
    # per-contact conductance from the result.
    pre_v=np.r_[0.,A*on[:-1,1]]
    signal=np.tanh(pre_v/(2*PARAMETERS['rise_mv']))
    def smooth(x,tau):
        u=np.exp(-DT_MS/tau)
        return np.convolve(x,(1-u)*u**np.arange(len(x)))[:len(x)]
    release=smooth(signal,PARAMETERS['release_tau_ms'])
    expected=g0*smooth(np.r_[np.zeros(DELAY),release[:-DELAY]],PARAMETERS['receptor_tau_ms'])
    err=float(np.max(abs(expected-(on[:,2]-g0))))
    peak=float(np.max(abs(expected)))
    if not peak or err>=peak:raise AssertionError('return indistinguishable from a silent path')
    np.testing.assert_allclose(on[:,2]-g0,expected,rtol=1e-10,atol=1e-8)
    l2diff=on[:,1]-off[:,1]
    audible=first(l2diff)
    if audible is None or audible<first_v+DELAY:
        raise AssertionError('missing or anticipatory return to L2')
    data=dict(graph=GRAPH_ID,vision=vision.identity,chemistry=lock,nodes=len(a.ids),pairs=len(a.weights),
              receptor=body,l2=int(a.ids[pre]),edge_id=int(edges[0]),contacts=int(n[0]),point_weight=0,
              profile_on=active.identity,profile_held=held.identity,graded_pairs=graph.owned,
              g_dark_nS=g0,v_dark_mv=LI_V,reversal_mv=E_SYN,dt_ms=DT_MS,delay=DELAY,
              steps=stop,split=state.tick,emission=emit,l2_first=l2_first,arrival=recv,
              integrated=used,first_voltage_difference=first_v,first_l2_difference=audible,
              peak_modulation_nS=peak,max_convolution_error_nS=err,point_events=0,
              photons=int(on[:,7].sum()),peak_receptor_difference_mv=float(abs(dv).max()),
              peak_l2_difference_mv=float(abs(l2diff).max()),first_difference_mv=float(dv[first_v]),
              opening_differences=int((on[:,4]!=off[:,4]).sum()),resume_equal=True,
              fields=['Vm_mV','L2_from_dark_mV','next_g_nS','used_g_nS','open','pre_TRP_pA','ns','photons'],
              fractions=[1,0],induction=0,biological_acceptance=False)
    (out/'loop.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/'loop.npz',tick=np.arange(stop),active=on,held=off,expected_g_change_nS=expected)
    print('L2_EFFECT',peak,err,first_v,audible,max(abs(dv)),max(abs(l2diff)),data['opening_differences'],flush=True)
    print('L2_RESUME',state.tick,stop,len(active.journal),data['photons'],flush=True)


if __name__=='__main__':run()
