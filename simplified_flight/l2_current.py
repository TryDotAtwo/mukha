"""Reduced causal intervention on the published graded L2 and Ort pairs."""
from pathlib import Path
import json
from collections import Counter
import numpy as np

from reference.absorbed_photons import AREA_FACTOR,membrane
from reference.dark_conductance import LI_V,E_SYN,dark
from reference.wt_transfer import PIN,N,SUB,matrix,stats,backgrounds
from .retinal_vertical import GRAPH_ID,published,PARAMETERS
from .flight_vision import FlightVision
from .live_signed_point import Topology
from .joint_graded import JointGraded
from .lamina_ort import LaminaOrt
from .thermal_escape_replay import A,DELAY,DT_MS,REST,THRESHOLD
from .point_frontier import chemistry


G0=backgrounds()['tonic'][2][0]


def channel(x,y,n,config):
    return LaminaOrt(x,y,n,dt_ms=DT_MS,delay_ticks=DELAY,
                     baseline_pre_mv=REST,release_midpoint_mv=REST,**config)


class Projection:
    def __init__(self,a,graph,rows,anchor):
        keep=np.isin(graph.l2_return[2],rows)
        pre,post,contacts,links=[m[keep] for m in graph.l2_return[1:]]
        if not len(pre):raise ValueError('empty return')
        self.sources=np.unique(pre)
        self.rows=np.asarray(rows,np.intp)
        self.anchor=np.flatnonzero(self.rows==anchor).item()
        self.ret=channel(pre,post,contacts,dict(PARAMETERS,chloride_mv=E_SYN))
        self.base=self.ret.baseline_conductance_rate_per_ms
        self.tgt=np.asarray([rows.index(y) for y in self.ret.target_indices],np.intp)
        self.ops=[]
        counts=Counter()
        for x,y,n,config in graph.operators:
            use=np.isin(y,self.sources)
            if use.any():
                self.ops.append((x[use],y[use],n[use],config))
                for i,j,c in zip(x[use],y[use],n[use],strict=True):
                    who='driven' if i in rows else ('L2' if i in self.sources else 'dark')
                    counts[(who,a.kind[int(a.ids[i])] or '(untyped)')]+=int(c)
        self.owners=[(channel(*op),None) for op in self.ops]
        self.joint=JointGraded(self.owners,self.ops)
        # Keep the original row addresses. Only active rows are updated.
        self.v=np.full(len(a.ids),REST)
        self.ready=np.zeros(len(a.ids),np.int64)
        self.g=np.full(len(rows),G0)
        self.info=dict(driven=list(map(int,a.ids[rows])),l2=list(map(int,a.ids[self.sources])),
            return_edges=list(map(int,links)),return_contacts=list(map(int,contacts)),
            forward_contacts={str(k[0])+'/'+str(k[1]):n for k,n in counts.items()})
        print('LC_BODY',self.info,flush=True)

    def step(self,t,voltage):
        self.v[self.sources]=REST+A*(self.v[self.sources]-REST)
        if np.any(self.v[self.sources]>THRESHOLD):
            raise ArithmeticError(('would fire, outside projection',t))
        self.v[self.rows]=REST+(voltage-LI_V)
        self.ret.advance_channels(t,self.v[self.ret.source_indices])
        self.joint.deliver(t,self.owners,self.v,self.ready)
        self.g[self.tgt]=G0*(self.ret.conductance_rate_per_ms/self.base)
        if np.any(self.g<0.) or np.any(self.g>2*G0):raise ArithmeticError('outside feedback budget')
        return self.v[self.sources]-REST


def experiment(projection,lic):
    states=[dark(LI_V) for _ in projection.rows]
    sampled=[[LI_V]*len(states)]
    l2,g=[],[]
    for i,p in enumerate(lic[:-1]):
        for j in range(SUB):
            g.append(projection.g.copy())
            states=[membrane(s,0,feedback=float(p)/AREA_FACTOR,tonic=(float(gi),E_SYN))
                    for s,gi in zip(states,projection.g,strict=True)]
            v=np.asarray([s[0] for s in states])
            l2.append(projection.step(SUB*i+j,v))
        sampled.append(v)
    return np.asarray(sampled),np.asarray(l2),np.asarray(g)


def run():
    root,out,prior=Path('resources'),Path('vertical'),Path('live')
    root.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    info=json.loads((prior/'loop.json').read_text())
    a,_,paths,_=published(root)
    _,labels,lock=chemistry(a,root)
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    if (info['graph'],info['vision'],info['delay'])!=(GRAPH_ID,vision.identity,DELAY):
        raise ValueError('wrong live parent')
    anchor=a.lookup[info['receptor']]
    reg=set(map(int,vision.indices[vision.registered_mask()]))
    src={int(a.ids[a.lookup[x]]) for x,e,c in a.inputs(info['receptor'])
         if a.kind[x]=='L2' and labels[a.lookup[x]]=='acetylcholine'}
    together=sorted({a.lookup[x] for x,y,n in paths['l2'] if y in src and a.lookup[x] in reg})
    if anchor not in together:raise ValueError('missing registered anchor')
    graph=Topology(a,paths,vision,labels,on_path='relay',l2_return_to=list(map(int,a.ids[together])))
    def make(rows):return Projection(a,graph,rows,anchor)
    ref=make([anchor])
    if ref.info['l2']!=[info['l2']]:raise ValueError('wrong partner for replay')
    with np.load(prior/'loop.npz',allow_pickle=False) as frozen:
        first=frozen['active']
        seen=[]
        for t,row in enumerate(first):
            used=ref.g[0]
            dl2=ref.step(t,np.array([row[0]]))[0]
            seen.append([dl2,ref.g[0],used])
    errors=abs(np.asarray(seen)-first[:,1:4]).max(axis=0)
    print('LC_REPLAY',errors.tolist(),flush=True)
    np.testing.assert_allclose(seen,first[:,1:4],rtol=1e-10,atol=1e-8)

    lic=matrix('NS_xf_BG105_MacroC').mean(axis=1)[-N:]
    cases={'single':[anchor]}
    if len(together)>1:cases['local']=together
    with np.load('parent/dark-constraint/prediction.npz',allow_pickle=False) as old:
        curves={'tonic':old['tonic']}
    arrays={'time_ms':np.arange(N),'tonic':curves['tonic']}
    anatomy={}
    for name,rows in cases.items():
        project=make(rows)
        v,l2,g=experiment(project,lic)
        anatomy[name]=project.info
        i=project.anchor
        curves[name]=v[:,i]
        arrays.update({name+'_receptors_mV':v,name+'_L2_delta_mV':l2,name+'_return_nS':g})
        delta=v[:,i]-curves['tonic']
        if not np.any(delta):raise ArithmeticError('silent pathway')
        print('LC_DRIVE',name,delta.min(),delta.max(),g[:,i].min(),g[:,i].max(),
              l2.min(),l2.max(),flush=True)
    np.savez_compressed(out/'lic_loop.npz',**arrays)
    measured=matrix('WTVol')[:N,:].T
    scores={name:[stats(v,y) for y in measured] for name,v in curves.items()}
    flat=[float(abs(y-y.mean()).mean()) for y in measured]
    for name,rows in scores.items():
        print('LC_SCORE',name,[(round(z['mae'],4),round(z['centered_mae'],4))
              for z in rows],sum(z['centered_mae']<r for z,r in zip(rows,flat,strict=True)),flush=True)
    record=dict(graph=GRAPH_ID,vision=vision.identity,source_revision=PIN,chemistry=lock,
        aperture=info['receptor'],interventions=anatomy,
        parent_max_abs_l2_next_used=errors.tolist(),dt_ms=DT_MS,current_is_simulated=True,
        centered_constant_mv=flat,errors_mv=scores,biological_acceptance=False)
    (out/'lic_loop.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
