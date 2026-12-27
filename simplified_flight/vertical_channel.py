"""Matched-history channel interventions. No optical generator in this diagnostic."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .retinal_vertical import GRAPH_ID,published
from .flight_vision import FlightVision
from .live_signed_point import Topology,LivePoint
from .point_frontier import chemistry
from .pitch_response import assign
from .thermal_escape_replay import REST,DT_MS
from .relay_operating import traces
from .molecular_ray import first


ON=('T4d_VS','T4d_LPi43','T4c_LPi34')
OFF=('T5d_VS','T5d_LPi43','T5c_LPi34')
FACTORS={'intact':(),'held_T4':ON,'held_T5':OFF,'held_both':ON+OFF}


class Boundary:
    """Deliver stored R displacements at the normal optical phase. No new checkpointing."""
    uses_l2_return=True
    identity='diagnostic-only-recorded-column-boundary'
    def __init__(self,rows):
        self.rows=rows

    def bind(self,top):
        if tuple(top.ids[self.rows])!=top.l2_return[0]:raise ValueError('wrong cells')
        mask=np.zeros(len(top.ids),bool)
        mask[self.rows]=True
        return mask

    def check(self,t,drive,light):
        if t!=0 or drive.any() or light.shape!=(len(drive),len(self.rows)):
            raise ValueError('recorded optically driven history only')

    def advance(self,t,sample,v):
        self.sample=sample
        v[self.rows]=sample

    def no_return(self,v):
        if not np.array_equal(v[self.rows],self.sample):
            raise ValueError('new direct graded input into a receptor')


class Hold:
    """Change only the drive of selected presynaptic release filters."""
    def __init__(self,owner):
        self.owner=owner
        self.fixed=np.full(len(owner.source_indices),REST)
    def __getattr__(self,k):
        return getattr(self.owner,k)
    def advance_channels(self,t,v):
        self.owner.advance_channels(t,self.fixed)


def run():
    import os,sys
    from numpy._core._multiarray_umath import __cpu_features__
    start=perf_counter()
    disabled=os.getenv('NPY_DISABLE_CPU_FEATURES','')
    features=[k for k,v in __cpu_features__.items() if v]
    dispatch=np.lib.introspect.opt_func_info(func_name='tanh|expm1|exp
    root,out=Path('resources'),Path('vertical')
    root.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    data=Path('input')
    par=json.loads((data/'cockpit.json').read_text())
    if par['graded_profile']!='bilateral' or par['graph']!=GRAPH_ID or par['induction'] or par['spatial_apl']:
        raise ValueError('wrong parent mode')
    if any(q['events'] for q in par['arms'].values()):raise ValueError('not a silent point history')
    from .retinal_vertical import staged
    a,_,paths,_=(staged if (root/'graph.zip').exists() else published)(root)
    spec,labels,lock=chemistry(a,root)
    units,_=assign(a,root,spec,labels,lock,'no_current')
    key,_,tr=next(traces())
    if key!='on':raise ValueError('reference')
    offset={f:x[0]-REST for f,x in tr.items()}
    view=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    with np.load(data/'cockpit.npz',allow_pickle=False) as z:
        cells=list(map(int,z['body_ids']))
        ids=z['record_ids']
        types=z['record_types']
        history={k:z[k+'_voltage'] for k in par['arms']}
    if len(set(cells))!=len(cells) or not np.isin(cells,ids).all():raise ValueError('R observations')
    graph=Topology(a,paths,view,labels,on_path='relay',l2_return_to=cells,
                   relay_offsets_mv=offset,vertical='bilateral')
    if graph.owned!=par['graded_pairs'] or not set(ON+OFF)<=set(graph.roles):
        raise ValueError('different owners')
    ri=np.array([a.lookup[b] for b in cells])
    rec=np.array([a.lookup[b] for b in ids])
    where={int(b):i for i,b in enumerate(ids)}
    column=np.array([where[b] for b in cells])
    afferent=np.unique(graph.l2_return[1])
    mon=np.concatenate((rec,afferent))
    total=par['ticks']
    drive=np.broadcast_to(np.zeros(len(a.ids)),(total,len(a.ids)))
    result=dict(graph=GRAPH_ID,parent=par['model'],phasic_holds=FACTORS,dt_ms=DT_MS,ticks=total,
                identical_reference=True,identical_l2=True,dispatch=dispatch,disabled=disabled,biological_acceptance=False,branches={})
    groups={k:np.flatnonzero(types==k) for k in ('VS','LPi34','LPi43','T4c','T4d','T5c','T5d')}
    arrays={}
    for name,cols in groups.items():arrays['ids_'+name]=ids[cols]
    for arm,volts in history.items():
        receptor=np.ascontiguousarray(volts[:,column])
        baseline=None
        for tag,freeze in FACTORS.items():
            point=LivePoint(graph,units,mon,retina=Boundary(ri))
            for i,k in enumerate(graph.roles):
                if k in freeze:
                    owner,tonic=point.owners[i]
                    point.owners[i]=Hold(owner),tonic
            # Match the per-tick contact sensing call boundaries.
            for t in range(total):
                point.advance(t,drive[t:t+1],induction=0,observe_nodes=ri[:0],light=receptor[t:t+1])
            events,trace=point.evidence()
            if len(events):raise ValueError(('point recruitment',arm,tag,events[0]))
            if tag=='intact':
                x=trace[:,:len(rec)]
                if not np.array_equal(x,volts):
                    t,i=np.argwhere(x!=volts)[0]
                    print('FIRST_MISMATCH',arm,int(t),int(ids[i]),x[t,i],volts[t,i],flush=True)
                    for k in ['R',*groups]:
                        ix=column if k=='R' else groups[k]
                        change=np.abs(x[:,ix]-volts[:,ix])
                        print('DRIFT',k,first(np.max(change,axis=1)),int((change!=0).sum()),
                              float(np.max(change)),flush=True)
                    # Repeat only if the platform offers a distinct vector-math
                    # dispatch for the same FP64 kernels. Do not relax equality.
                    if not disabled and 'AVX512F' in features:
                        os.environ['NPY_DISABLE_CPU_FEATURES']=','.join(k for k in features if k.startswith('AVX512'))
                        print('DISPATCH_CONTROL',os.environ['NPY_DISABLE_CPU_FEATURES'],flush=True)
                        os.execv(sys.executable,[sys.executable,'-u','-m',__spec__.name])
                    raise ValueError('recorded molecular boundary does not reproduce vertical voltages')
                baseline=trace[:,len(rec):].copy()
            elif not np.array_equal(trace[:,len(rec):],baseline):
                raise ValueError(('L2 source changed',arm,tag))
            print('MATCH',arm,tag,len(ids),len(afferent),len(events),flush=True)
            for k,cols in groups.items():
                y=trace[:,cols]
                if k in ('VS','LPi34','LPi43'):
                    arrays[arm+'_'+tag+'_'+k]=y
                elif tag!='intact':
                    # Eliminate duplicated populations, retain per-tick feedback magnitude.
                    arrays[arm+'_'+tag+'_'+k+'_feedback']=np.abs(y-volts[:,cols]).max(axis=1)
            del trace,point
    for k in ('VS','LPi34','LPi43'):
        delta={p:arrays['plus_'+p+'_'+k]-arrays['minus_'+p+'_'+k] for p in FACTORS}
        row=result['branches'][k]={}
        delta.update(T4_contrast=delta['intact']-delta['held_T4'],
                     T5_contrast=delta['intact']-delta['held_T5'],
                     interaction=delta['intact']-delta['held_T4']-delta['held_T5']+delta['held_both'])
        for name,y in delta.items():
            r=row[name]=dict(max_abs_mV=float(np.max(abs(y))),l2_norm_mV=float(np.linalg.norm(y)),
                             first=first(np.max(abs(y),axis=1)))
            print('BRANCH',k,name,r,flush=True)
    result['wall_seconds']=perf_counter()-start
    np.savez_compressed(out/'channel.npz',**arrays)
    (out/'channel.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
,signature='float64')
    print('HOST',features,disabled,dispatch,flush=True)
    root,out=Path('resources'),Path('vertical')
    root.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    data=Path('input')
    par=json.loads((data/'cockpit.json').read_text())
    if par['graded_profile']!='bilateral' or par['graph']!=GRAPH_ID or par['induction'] or par['spatial_apl']:
        raise ValueError('wrong parent mode')
    if any(q['events'] for q in par['arms'].values()):raise ValueError('not a silent point history')
    a,_,paths,_=published(root)
    spec,labels,lock=chemistry(a,root)
    units,_=assign(a,root,spec,labels,lock,'no_current')
    key,_,tr=next(traces())
    if key!='on':raise ValueError('reference')
    offset={f:x[0]-REST for f,x in tr.items()}
    view=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    with np.load(data/'cockpit.npz',allow_pickle=False) as z:
        cells=list(map(int,z['body_ids']))
        ids=z['record_ids']
        types=z['record_types']
        history={k:z[k+'_voltage'] for k in par['arms']}
    if len(set(cells))!=len(cells) or not np.isin(cells,ids).all():raise ValueError('R observations')
    graph=Topology(a,paths,view,labels,on_path='relay',l2_return_to=cells,
                   relay_offsets_mv=offset,vertical='bilateral')
    if graph.owned!=par['graded_pairs'] or not set(ON+OFF)<=set(graph.roles):
        raise ValueError('different owners')
    ri=np.array([a.lookup[b] for b in cells])
    rec=np.array([a.lookup[b] for b in ids])
    where={int(b):i for i,b in enumerate(ids)}
    column=np.array([where[b] for b in cells])
    afferent=np.unique(graph.l2_return[1])
    mon=np.concatenate((rec,afferent))
    total=par['ticks']
    drive=np.broadcast_to(np.zeros(len(a.ids)),(total,len(a.ids)))
    result=dict(graph=GRAPH_ID,parent=par['model'],phasic_holds=FACTORS,dt_ms=DT_MS,ticks=total,
                identical_reference=True,identical_l2=True,biological_acceptance=False,branches={})
    groups={k:np.flatnonzero(types==k) for k in ('VS','LPi34','LPi43','T4c','T4d','T5c','T5d')}
    arrays={}
    for name,cols in groups.items():arrays['ids_'+name]=ids[cols]
    for arm,volts in history.items():
        receptor=np.ascontiguousarray(volts[:,column])
        baseline=None
        for tag,freeze in FACTORS.items():
            point=LivePoint(graph,units,mon,retina=Boundary(ri))
            for i,k in enumerate(graph.roles):
                if k in freeze:
                    owner,tonic=point.owners[i]
                    point.owners[i]=Hold(owner),tonic
            point.advance(0,drive,induction=0,observe_nodes=ri[:0],light=receptor)
            events,trace=point.evidence()
            if len(events):raise ValueError(('point recruitment',arm,tag,events[0]))
            if tag=='intact':
                x=trace[:,:len(rec)]
                if not np.array_equal(x,volts):
                    t,i=np.argwhere(x!=volts)[0]
                    raise ValueError(('mismatch',arm,int(t),int(ids[i]),x[t,i],volts[t,i]))
                baseline=trace[:,len(rec):].copy()
            elif not np.array_equal(trace[:,len(rec):],baseline):
                raise ValueError(('L2 source changed',arm,tag))
            print('MATCH',arm,tag,len(ids),len(afferent),len(events),flush=True)
            for k,cols in groups.items():
                y=trace[:,cols]
                if k in ('VS','LPi34','LPi43'):
                    arrays[arm+'_'+tag+'_'+k]=y
                elif tag!='intact':
                    # Eliminate duplicated populations, retain per-tick feedback magnitude.
                    arrays[arm+'_'+tag+'_'+k+'_feedback']=np.abs(y-volts[:,cols]).max(axis=1)
            del trace,point
    for k in ('VS','LPi34','LPi43'):
        delta={p:arrays['plus_'+p+'_'+k]-arrays['minus_'+p+'_'+k] for p in FACTORS}
        row=result['branches'][k]={}
        delta.update(T4_contrast=delta['intact']-delta['held_T4'],
                     T5_contrast=delta['intact']-delta['held_T5'],
                     interaction=delta['intact']-delta['held_T4']-delta['held_T5']+delta['held_both'])
        for name,y in delta.items():
            r=row[name]=dict(max_abs_mV=float(np.max(abs(y))),l2_norm_mV=float(np.linalg.norm(y)),
                             first=first(np.max(abs(y),axis=1)))
            print('BRANCH',k,name,r,flush=True)
    result['wall_seconds']=perf_counter()-start
    np.savez_compressed(out/'channel.npz',**arrays)
    (out/'channel.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
