"""Causal comparison on the ancestors of the recruited visual group."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order
from .retinal_vertical import GRAPH_ID,published
from .flight_vision import FlightVision
from .live_signed_point import Topology
from .point_frontier import chemistry
from .joint_graded import JointGraded
from .l2_current import channel
from .thermal_escape_replay import A,DELAY,DT_MS,REST,THRESHOLD
from .molecular_ray import first


def ancestors(top,block,monitor,inputs):
    # A reverse traversal from one member covers the whole strongly connected
    # group. Outside inputs on the boundary must stay at rest or be supplied.
    x,y=map(np.concatenate,zip(*[(x,y) for x,y,_,_ in top.operators],strict=True))
    n=len(top.ids)
    rel=csr_matrix((np.ones(len(x),bool),(y,x)),shape=(n,n))
    def reach(mat,seed):
        return breadth_first_order(mat,int(seed),directed=True,return_predecessors=False)
    back=np.union1d(reach(rel,block[0]),reach(rel,monitor))
    forward=np.unique(np.concatenate([reach(rel.T.tocsr(),i) for i in inputs]))
    rows=np.intersect1d(back,forward)
    if not np.isin(np.r_[block,monitor],rows).all():
        raise ValueError('an observed target has no graded path from the input')
    changing=np.setdiff1d(rows,inputs)
    if (np.isin(y,changing)&np.isin(x,forward)&~np.isin(x,rows)).any():
        raise ValueError('unrepresented input')
    return changing


def intervention(top,rows,block,is_l1,mode):
    # The odd slots hold the same source at rest. Keeping them interleaved
    # preserves summation order for targets with both held and active inputs.
    ops=[]
    stopped=[]
    inside=np.zeros(len(top.ids),bool)
    inside[block]=True
    for x,y,n,config in top.operators:
        selected=np.isin(y,rows)
        if not selected.any():continue
        x,y,n=(v[selected] for v in (x,y,n))
        within=inside[x]&inside[y]
        masks={'normal':np.zeros(len(x),bool),'into_L1':within&is_l1[y],
               'relay_to_relay':within&~is_l1[x]&~is_l1[y]}
        flag=masks[mode]
        stopped.extend(zip(top.ids[x[flag]].tolist(),top.ids[y[flag]].tolist(),n[flag].tolist(),strict=True))
        ops.append((2*x+flag,2*y,n,config))
    owners=[(channel(*op),None) for op in ops]
    return owners,JointGraded(owners,ops),np.array(stopped,dtype=np.int64).reshape(-1,3)


def trial(a,graph,rows,block,inputs,monitor,signal,is_l1,mode):
    owners,joint,pairs=intervention(graph,rows,block,is_l1,mode)
    r=2*rows
    b=2*block
    v=np.full(2*len(a.ids),REST)
    ready=np.zeros(len(v),np.int64)
    can_fire=~graph.continuous[rows]
    values=[]
    hit=None
    for t,light in enumerate(signal):
        v[r]=REST+A*(v[r]-REST)
        trigger=can_fire&(v[r]>THRESHOLD)
        before=float(v[2*monitor])
        v[2*inputs]=REST+light
        joint.deliver(t,owners,v,ready)
        dv=v[b]-REST
        values.append((np.linalg.norm(dv),np.max(abs(dv)),before))
        if trigger.any():
            hit=dict(tick=t,bodies=sorted(map(int,a.ids[rows[trigger]])))
            break
    rec=np.array(values)
    return rec,pairs,hit


def run():
    root,out=Path('resources'),Path('vertical')
    root.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    saved=Path('parent/intrinsic-full')
    history=json.loads((saved/'response.json').read_text())
    prior=Path('earlier/graded-dark')
    lin=json.loads((prior/'dark.json').read_text())
    info=history['conditions']
    if (history['graph'],history['dt_ms'],history['delay'],lin['graph'])!=(GRAPH_ID,DT_MS,DELAY,GRAPH_ID):
        raise ValueError('incompatible graph or time')
    with np.load(saved/'response.npz',allow_pickle=False) as z:source=dict(z)
    active,=[j for j in range(len(lin['components'])) if np.any(source[f'before_loop{j}_norm'])]
    with np.load(prior/'dark.npz',allow_pickle=False) as z:ids=z[f'body_{active}']
    a,_,paths,_=published(root)
    _,labels,_=chemistry(a,root)
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    cells=history['molecular_bodies']
    graph=Topology(a,paths,vision,labels,on_path='relay',l2_return_to=cells)
    if graph.owned!=history['graded'] or vision.identity!=history['vision']:raise ValueError('different profile')
    first_time,first_body=info['before']['first_event']
    monitor=a.lookup[first_body]
    inputs=np.array([a.lookup[x] for x in cells])
    block=np.array([a.lookup[int(x)] for x in ids])
    rows=ancestors(graph,block,monitor,inputs)
    is_l1=np.array([a.kind[int(x)]=='L1' for x in a.ids])
    src=source['before_receptors_from_dark_mV']
    split=history['clamp_start']
    stop=first_time+1
    if len(source['held_spikes']):raise ValueError('point feedback required')
    held=src.copy()
    held[split:]=0.
    changed={}
    for key in ('before','pulse','control'):
        journal=source[key+'_spikes']
        changed[key]={int(x):a.kind[int(x)] for x in np.unique(journal[:,1])}
    print('TYPES',a.kind[first_body],changed['before'],flush=True)
    c=Counter(map(tuple,source['pulse_spikes'].tolist()))
    d=Counter(map(tuple,source['control_spikes'].tolist()))
    both=c&d
    print('DELTA',[(x,a.kind[x]) for t,x in c-both],flush=True)
    print('ROWS',len(rows),Counter(a.kind[int(a.ids[i])] for i in rows),flush=True)
    period=lin['components'][active]['ticks']
    data={}
    results={}
    for mode in ('normal','into_L1','relay_to_relay'):
        for name,drive in [('before',src[:stop]),('held',held)]:
            key=mode+'_'+name
            values,pairs,hit=trial(a,graph,rows,block,inputs,monitor,drive,is_l1,mode)
            data[mode+'_contacts']=pairs
            data[key]=values
            result=dict(frozen_pairs=len(pairs),frozen_contacts=int(pairs[:,2].sum()),
                       peak_observer_pre_mV=float(values[:,2].max()),peak_norm_mV=float(values[:,0].max()),
                       peak_cell_mV=float(values[:,1].max()),hit=hit,end_tick_exclusive=len(values))
            if mode=='normal':
                if name=='before' and (not hit or hit['tick']!=first_time or first_body not in hit['bodies']):
                    raise AssertionError(('wrong point readout',hit,first_time,first_body))
                if name=='held' and hit:raise AssertionError('extra point emission')
                k=f'loop{active}_'
                check=[]
                for j,measure in enumerate(['norm','max']):
                    ref=source['before_'+k+measure][:stop] if name=='before' else np.r_[
                        source['before_'+k+measure][:split],source['held_'+k+measure]]
                    err=abs(values[:,j]-ref)
                    check.append(float(err.max()))
                    if err.any():raise AssertionError(('observed state differs',j,first(err),err.max()))
                result.update(observer_max_error_mV=check)
            begin=first(source[f'before_loop{active}_norm'])
            n=(len(values)-begin)//period
            if n>0:
                bins=values[begin:begin+n*period,0].reshape(n,period)
                result['rms_period_mV']=np.sqrt(np.mean(bins**2,axis=1)).tolist()
            results[key]=result
            print('CAUSAL',key,result,flush=True)
    np.savez_compressed(out/'circuit.npz',**data)
    summary=dict(parent='dark-relay-20261227',graph=GRAPH_ID,dt_ms=DT_MS,active_component=active,
        period_ticks=period,clamp_start=split,represented_rows=len(rows),
        columns=['voltage_norm_mV','max_abs_mV','monitor_before_delivery_mV'],monitor=first_body,
        point_labels=changed,results=results,point_feedback=False,biological_acceptance=False)
    (out/'circuit.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
