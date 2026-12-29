"""What reaches the original gamma1 partition in two untrained histories?"""
from collections import Counter,defaultdict
from hashlib import file_digest
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from numba import njit

from .local_expression import PAIRS_SHA
from .teacher_inputs import layout
from .pitch_crossed import SUSTAINED,GRAPH_ID,DT_MS,MOTOR_BODIES
from .live_gamma1 import GROUPS,H,one,coefficients


def checked(path,digest):
    with path.open('rb') as stream:
        if file_digest(stream,'sha256').hexdigest()!=digest:
            raise ValueError(path)
    return path


def read_inputs(folder):
    recorded={}
    with ZipFile(checked(folder/'visual-sustained.zip',SUSTAINED[1])) as z:
        info=json.loads(z.read('sustained_manifest.json'))
        for part in info['members']:
            meta=json.loads(z.read(part+'/live.json'))
            if (meta['graph']!=GRAPH_ID or meta['model']!=info['point_model'] or
                    meta['induction'] or meta['spatial_apl'] or meta['dt_ms']!=DT_MS):
                raise ValueError('different recording configuration')
            with np.load(BytesIO(z.read(part+'/live.npz')),allow_pickle=False) as f:
                t=f['events']
                if len(t)!=meta['events']:
                    raise ValueError('incomplete events')
                rows=defaultdict(list)
                for tick,b in t:
                    rows[int(b)].append(int(tick))
                if any(not (u==sorted(set(u)) and 0<=u[0]<=u[-1]<meta['end_tick'])
                       for u in rows.values()):
                    raise ValueError('invalid spiking history')
                if meta['name'] in recorded:
                    raise ValueError('duplicate recording')
                recorded[meta['name']]=(meta,dict(rows),set(map(int,f['receptor_ids'])))
    (a,minus,r0),(b,plus,r1)=(recorded[k] for k in ('minus','plus'))
    if (len(recorded)!=2 or r0!=r1 or a['angle_deg']>=0 or b['angle_deg']<=0 or
            any(a[k]!=b[k] for k in ('end_tick','thermal_c','model','retina','dt_ms','graded_pairs'))):
        raise ValueError('unpaired recordings')
    return a,b,(minus,plus),r0


def contrast(cells,histories):
    seq=[{int(x):row[int(x)] for x in cells if int(x) in row} for row in histories]
    keys=[set(r) for r in seq]
    changed=[x for x in keys[0]|keys[1] if seq[0].get(x,[])!=seq[1].get(x,[])]
    delta=[(t,x) for x in changed
           for t in set(seq[0].get(x,[]))^set(seq[1].get(x,[]))]
    return dict(sources=len(set(cells)),active=list(map(len,keys)),
                spikes=[sum(map(len,r.values())) for r in seq],
                first_spike=[min((v[0] for v in r.values()),default=None) for r in seq],
                same_active=len(keys[0]&keys[1]),different_trains=len(changed),
                different_count=sum(len(seq[0].get(x,[]))!=len(seq[1].get(x,[])) for x in changed),
                first_difference=min(delta,default=None))


@njit
def integrate(inputs,teachers,pre,teach,group,params,coeff):
    # Axis order KC history, teacher history, pair. No replay into the graph.
    out=np.zeros((2,2,len(pre)))
    for i in range(len(pre)):
        k=group[i]
        for s in range(2):
            for u in range(2):
                state=(0.,0.,0.,1.,0.)
                for t in range(inputs.shape[2]):
                    state,_=one(state,t,int(inputs[s,pre[i],t]),int(teachers[u,teach[i],t]),
                                True,params[k],coeff[k],H)
                out[s,u,i]=state[2]
    return out


def terminal(m,n):
    def component(a):
        means=(a*n).sum(axis=2)/n.sum()
        def difference(x):
            return dict(changed_pairs=int(np.count_nonzero(x)),
                        changed_contacts=int(n[x!=0].sum()),
                        signed=float((n*x).sum()/n.sum()),
                        absolute=float((n*np.abs(x)).sum()/n.sum()))
        return dict(mean_by_kc_teacher=means.tolist(),
                    kc_difference_at_fixed_teacher=[difference(a[1,j]-a[0,j]) for j in range(2)],
                    teacher_difference_at_fixed_kc=[difference(a[i,1]-a[i,0]) for i in range(2)])
    return dict(mark=component(m),unit_probe=component(np.exp(-m)))


def analyze(graph,folder):
    a,b,histories,lit=read_inputs(folder)
    ids,ptr,src,w,kinds,_=layout(graph)
    idx={int(x):i for i,x in enumerate(ids)}
    kinds=np.array(kinds,object)
    if not lit<=idx.keys():
        raise ValueError('camera outside graph')
    with np.load(checked(folder/'selected_pairs.npz',PAIRS_SHA),allow_pickle=False) as p:
        edge,pre,post,teachers,group,n,full=(p[k].astype(np.int64) for k in
           ('edge_ids','pre','post','teacher','group_ids','selected_contacts','total_contacts'))
    if (np.any(np.diff(edge)<=0) or np.any(n<1) or np.any(n>full)
            or not np.array_equal(pre,src[edge]) or not np.array_equal(w[edge],full)
            or not np.array_equal(post,np.searchsorted(ptr[1:],edge,side='right'))
            or set(kinds[teachers])!={'PPL101'} or set(kinds[post])!={'MBON11'}
            or not all(v and v.startswith('KC') for v in kinds[pre])):
        raise ValueError('contact membership')
    def trains(x):
        unique,inv=np.unique(x,return_inverse=True)
        out=np.zeros((2,len(unique),a['end_tick']),np.uint8)
        for s,row in enumerate(histories):
            for i,d in enumerate(unique):
                out[s,i,row.get(int(ids[d]),[])]=1
        return out,inv.ravel()
    inp,pid=trains(pre)
    teach,tid=trains(teachers)
    if np.any(group<0) or np.any(group>=len(GROUPS)) or H!=a['dt_ms']/1000.:
        raise ValueError('parameter group or clock')
    m=integrate(inp,teach,pid,tid,group,GROUPS,coefficients(GROUPS))
    if not np.isfinite(m).all() or np.any(m<0):
        raise ArithmeticError('invalid mark')
    def from_rows(targets):
        return np.concatenate([np.arange(ptr[y],ptr[y+1],dtype=np.int64) for y in targets])
    def count_contacts(t,source):
        e=from_rows(t)
        e=e[np.isin(src[e],source)]
        return dict(pairs=int(len(e)),contacts=int(w[e].sum()),
                    active_input=contrast(set(map(int,ids[src[e]])),histories))
    opening=np.array([i for i,k in enumerate(kinds) if k in ('R1-R6',)
                      or (k or '').startswith(('R7','R8'))],dtype=np.int64)
    camera=np.asarray(sorted(idx[x] for x in lit))
    ame=np.flatnonzero(kinds=='aMe12')
    output=dict(graph=GRAPH_ID,mask=PAIRS_SHA,source=SUSTAINED,
         angles=[a['angle_deg'],b['angle_deg']],order=['minus','plus'],ticks=a['end_tick'],
         dt_ms=DT_MS,model=a['model'],lit=dict(Counter(kinds[camera])),
         receptors={},ame12=contrast(ids[ame],histories),kc={},
         targets=contrast(np.unique(ids[post]),histories),teachers={},motor=contrast(MOTOR_BODIES,histories),
         total_pairs=len(edge),selected_contacts=int(n.sum()),closed_loop_learning=False)
    for k in sorted(set(kinds[opening])):
        group_indices=np.flatnonzero(kinds==k)
        output['receptors'][k]=dict(total=len(group_indices),mapped=int(np.sum(np.isin(group_indices,camera))),
                  to_ame12=count_contacts(ame,group_indices))
    for y in sorted(set(teachers)):
        output['teachers'][int(ids[y])]=contrast([ids[y]],histories)
    for k in sorted({v for v in kinds if (v or '').startswith('KC')}):
        ix=np.flatnonzero(kinds==k)
        row=output['kc'][k]=dict(all=contrast(ids[ix],histories),
                     from_ame12=count_contacts(ix,ame),by_target={})
        for y in sorted(set(post)):
            mask=(kinds[pre]==k)&(post==y)
            d=row['by_target'][int(ids[y])]=dict(total=count_contacts([y],ix),
                selected_pairs=int(mask.sum()),selected_contacts=int(n[mask].sum()))
            if mask.any():
                d['selected']=contrast(np.unique(ids[pre[mask]]),histories)
                d.update(terminal(m[:,:,mask],n[mask]))
    return output


if __name__=='__main__':
    print(json.dumps(analyze(*map(Path,sys.argv[1:])),allow_nan=False,indent=2))
