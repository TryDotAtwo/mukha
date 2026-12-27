"""First-spike enclosure for physiological release from rest, prior to point feedback."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from scipy.sparse import csr_matrix
from reference.absorbed_light_assay import DARK,FLUX,SEED,MICROVILLI
from reference.absorbed_photons import Receptor
from reference.dark_conductance import LI_V,E_SYN
from reference.dark_gq import RATE_PER_G
from .l2_receptor_return import ReturnEye
from .retinal_vertical import GRAPH_ID,published
from .flight_vision import FlightVision
from .live_signed_point import Topology,LivePoint
from .point_frontier import chemistry
from .pitch_response import assign
from .molecular_ray import frame
from .relay_operating import traces
from .lamina_ort import offset_groups
from .thermal_escape_replay import A,DT_MS,REST,THRESHOLD


def kernel(g):
    return np.divide(-np.expm1(-DT_MS*g),g,out=np.full_like(g,DT_MS),where=g>0.)


def boxes(reversals,low,high,tonic):
    # A corner with the largest (smallest) presynaptic activation at
    # the highest reversals maximizes (minimizes) the fractional objective.
    e=reversals[:,None]
    b=kernel(tonic.sum(axis=0))*(e*tonic).sum(axis=0)
    lower=np.zeros_like(b)
    upper=np.zeros_like(b)
    mono=(high>0).sum(axis=0)==1
    f=(kernel(low.sum(axis=0)),kernel(high.sum(axis=0)))
    for z in (low,high):
        g=z.sum(axis=0)
        h=kernel(g)
        value=(h*(z*e).sum(axis=0)-b)/(1-A+A*h*g)
        lower[mono]=np.minimum(lower[mono],value[mono])
        upper[mono]=np.maximum(upper[mono],value[mono])
    mixed=np.flatnonzero(~mono & (low!=high).any(axis=0))
    if len(mixed):
        for sign,store in [(1.,upper),(-1.,lower)]:
            z=low[:,mixed].copy()
            for j in [-1,*np.argsort(-sign*reversals)]:
                if j>=0:z[j]=high[j,mixed]
                g=z.sum(axis=0)
                drive=(e*z).sum(axis=0)
                for h in f:
                    value=(h[mixed]*drive-b[mixed])/(1-A+A*h[mixed]*g)
                    store[mixed]=sign*np.maximum(sign*store[mixed],sign*value)
    return lower,upper


class Envelope:
    def __init__(self,top):
        self.source=np.unique(np.concatenate([x for x,_,_,_ in top.operators]))
        self.target=np.unique(np.concatenate([y for _,y,_,_ in top.operators]))
        self.tosrc=np.intersect1d(self.source,self.target,return_indices=True)[1:]
        self.rise,={cfg['rise_mv'] for *_,cfg in top.operators}
        self.e=np.unique([cfg['chloride_mv']-REST for *_,cfg in top.operators])
        self.groups=[]
        self.ops=[]
        for rev in self.e:
            rows=[]
            for x,y,n,cfg in top.operators:
                if cfg['chloride_mv']-REST!=rev:continue
                rows.append((np.searchsorted(self.source,x),np.searchsorted(self.target,y),
                             n*cfg['max_rate_per_contact_ms']))
                if 'source_offsets_mv' in cfg:
                    sel=np.unique(x)
                    for ix,dv in offset_groups(sel,cfg['source_offsets_mv']):
                        self.groups.append((np.searchsorted(self.source,sel[ix]),dv))
            x,y,w=map(np.concatenate,zip(*rows,strict=True))
            self.ops.append(csr_matrix((w,(y,x)),shape=(len(self.target),len(self.source))))
        self.inner=[op[self.tosrc[1]] for op in self.ops]
        self.base=self.sigmoid(np.zeros(len(self.source)))
        self.const=self.rates(self.ops,self.base)

    def sigmoid(self,y):
        q=.5+.5*np.tanh(.5*y/self.rise)
        for pos,dv in self.groups:
            q[pos]=(.5+.5*np.tanh(.5*(y[pos,None]+dv)/self.rise)).mean(axis=1)
        return q

    @staticmethod
    def rates(ops,f):
        return np.stack([op@f for op in ops])

    def bound(self,inputs):
        src,tgt=self.tosrc
        ext=np.isin(self.source,inputs)
        low,high=self.base.copy(),self.base.copy()
        low[ext],high[ext]=0.,1.
        tonic=self.const[:,tgt]
        it=0
        while True:
            it+=1
            vs=boxes(self.e,self.rates(self.inner,low),self.rates(self.inner,high),tonic)
            z=np.zeros_like(low)
            z[src]=A*vs[0]
            newlow=np.minimum(low,self.sigmoid(z))
            z[src]=A*vs[1]
            newhigh=np.maximum(high,self.sigmoid(z))
            if not np.isfinite([newlow,newhigh]).all():raise ArithmeticError('nonfinite interval')
            if np.array_equal(low,newlow) and np.array_equal(high,newhigh):break
            low,high=newlow,newhigh
        lo,hi=boxes(self.e,self.rates(self.ops,low),self.rates(self.ops,high),self.const)
        for v,f,sign in [(lo,low,-1),(hi,high,1)]:
            z=np.zeros_like(low)
            z[src]=A*v[tgt]
            if np.any(sign*(self.sigmoid(z)-f)>0):raise ArithmeticError('not invariant')
        return lo,hi,it,int(ext.sum())


def witness(a,root,spec,labels,lock,graph,cells,aperture,vision):
    units,_=assign(a,root,spec,labels,lock,'no_current')
    initial={}
    for b in cells:
        seed=SEED if b==aperture else [SEED,b]
        c=Receptor(MICROVILLI,seed).with_dark_source(RATE_PER_G,np.random.SeedSequence(seed).spawn(3)[2])
        initial[b]=c.checkpoint()
    eye=ReturnEye(vision,initial,FLUX,resting_mv=LI_V,reversal_mv=E_SYN,share=1.)
    empty=np.empty(0,np.intp)
    obj=LivePoint(graph,units,empty,retina=eye)
    light=eye.rates(frame(vision,1.,0))[None,:]
    stim=np.zeros((1,len(a.ids)))
    eligible=np.flatnonzero(~(graph.continuous|obj.external))
    peak=(REST,None,None)
    photons=np.zeros(len(cells),np.int64)
    for k in range(DARK):
        # First threshold uses the preceding post-delivery potential.
        i=int(eligible[obj.v[eligible].argmax()])
        sample=float(REST+A*(obj.v[i]-REST))
        if sample>peak[0]:peak=(sample,k,int(a.ids[i]))
        obj.advance(k,stim,induction=0,observe_nodes=empty,light=light)
        photons+=[len(x[0]) for x in eye.last]
        if obj.journal:break
    return dict(identity=obj.identity,exposure_s=light[0].tolist(),absorptions=photons.tolist(),
                ticks=obj.tick,peak_pre_mV=peak[0],peak_tick=peak[1],body=peak[2],
                kind=a.kind[peak[2]] if peak[2] else None,first_hits=obj.journal)


def run():
    root,out=Path('resources'),Path('vertical')
    root.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    parent=json.loads(Path('parent/intrinsic-full/response.json').read_text())
    key,_,tr=next(traces())
    if key!='on':raise ValueError('reference')
    offset={f:x[0]-REST for f,x in tr.items()}
    a,_,paths,_=published(root)
    spec,labels,lock=chemistry(a,root)
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    cells=sorted(parent['molecular_bodies'])
    graph=Topology(a,paths,vision,labels,on_path='relay',l2_return_to=cells,relay_offsets_mv=offset)
    if (GRAPH_ID,vision.identity,graph.owned)!=(parent['graph'],parent['vision'],parent['graded']):
        raise ValueError('different network')
    env=Envelope(graph)
    res=dict(graph=GRAPH_ID,profile='ON first-sample release ensemble',source='Fig. 3a',
             induction=0,dt_ms=DT_MS,threshold_mV=THRESHOLD,rest_mV=REST,biological_acceptance=False)
    data=dict(body=a.ids[env.target])
    for name,inputs in [('local',np.array([a.lookup[x] for x in cells])),
                        ('registered',vision.indices[vision.registered_mask()])]:
        lo,hi,n,used=env.bound(inputs)
        point=~(graph.continuous[env.target]|np.isin(env.target,inputs))
        vmax=REST+A*hi
        possible=point&(vmax>THRESHOLD)
        worst=np.flatnonzero(point)[np.argmax(vmax[point])]
        kinds=Counter(a.kind[int(x)] or '(none)' for x in a.ids[env.target[possible]])
        item=res[name]=dict(input_bodies=len(inputs),registered_sources=used,iterations=n,
            maximum_upper_mV=float(vmax[worst]),argmax_body=int(a.ids[env.target[worst]]),
            unconstrained_crossings=int(possible.sum()),unresolved_types=dict(kinds))
        data[name+'_lower_mV']=lo
        data[name+'_upper_mV']=hi
        data[name+'_point']=point
        print('ENCLOSURE',name,item,flush=True)
    if res['local']['unconstrained_crossings']:
        res['one_white_step']=witness(a,root,spec,labels,lock,graph,cells,parent['aperture'],vision)
        print('SATURATION',res['one_white_step'],flush=True)
    np.savez_compressed(out/'envelope.npz',**data)
    (out/'envelope.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
