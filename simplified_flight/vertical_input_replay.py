"""Trace identified vertical ON/OFF inputs to VS from one scene at a time.

This is a counterfactual replay of the recorded input boundary, not a
replacement for the complete MaleCNS. Retain the original point clock,
delay, receptor kinetics, source equilibria and ordering of delivery.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import io
import json
import math
import tarfile
from urllib.request import urlopen

import numpy as np

from .descending_visual_inputs import load
from .dnovs2_phase_replay import BASELINE_PERIODS, REV, SHA, URL, VS, simulate
from .dnovs2_single_scene import drive, score
from .lamina_ort import LaminaOrt
from .t5_vs_opponency import (
    GRAPH_ID, LPI_TO_VS, DT_MS, DELAY_TICKS, REST_MV, MEMBRANE_TAU_MS,
    RELEASE_TAU_MS, RECEPTOR_TAU_MS, RELEASE_RISE_MV, ACH_REVERSAL_MV,
    ACH_MAX_RATE_PER_CONTACT_MS, GLUCL_REVERSAL_MV, GLUCL_MAX_RATE_PER_CONTACT_MS,
)

ARMS = ('zero','positive','negative')
DECAY = math.exp(-DT_MS/MEMBRANE_TAU_MS)
TOLERANCE = 2e-10  # binocular_native_graded.ORACLE_TOLERANCE_MV
FOCAL = LPI_TO_VS[0]
OLD = ('T4d_VS','T5d_VS','T5c_LPi','LPi_VS','T4d_point_R_VS')


def archive(path):
    if path:
        blob = path.read_bytes()
    else:
        with urlopen(URL,timeout=90) as f:
            blob = f.read()
    if sha256(blob).hexdigest()!=SHA:
        raise ValueError('different visual recording')
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:') as tf:
        def read(k):
            with tf.extractfile('result/'+k) as f:
                return f.read()
        meta = json.loads(read('population/result.json'))
        ctrl = json.loads(read('population_boundary/result.json'))
        if (meta['graph_sha256']!=GRAPH_ID or ctrl['graph_sha256']!=GRAPH_ID
                or meta['dt_ms']!=DT_MS or meta['delay_ticks']!=DELAY_TICKS
                or meta['induction'] is not False or not ctrl['parent_observations_bitwise']
                or ctrl['parent_traces_sha256']!=meta['traces_sha256']
                or any(ctrl['spike_counts'])):
            raise ValueError('wrong graph, clock or active point inputs')
        with np.load(io.BytesIO(read('population_boundary/cells.npz')),allow_pickle=False) as c:
            peaks = dict(zip(map(int,c['body']),map(float,c['peak_abs_mv']),strict=True))
        print('ARCHIVED',[(x.name,x.size) for x in tf.getmembers() if x.isfile()])
        return meta,peaks,np.load(io.BytesIO(read('population/traces.npz')),allow_pickle=False)


def anatomy(data,meta,observed,peak):
    ids,ptr,col,cnt = (data[k+'.npy'] for k in ('body_ids','indptr','indices','synapse_counts'))
    rows = data['nodes.feather'].select(['bodyId','compact_index','type','instance','rootSide'])
    cells = rows.sort_by('compact_index').to_pylist()
    if not np.array_equal([r['bodyId'] for r in cells],ids):
        raise ValueError('annotation order')
    index = {x['bodyId']:i for i,x in enumerate(cells)}
    def side(x):
        name,root=x['instance'] or '',x['rootSide']
        suffix=name[-1] if name.endswith(('_R','_L')) else None
        return suffix if root not in ('R','L') else root if suffix in (None,root) else None
    def to(body,kind,right=True):
        i=index[body]
        for e in range(int(ptr[i]),int(ptr[i+1])):
            v=cells[col[e]]
            if v['type']==kind and (not right or side(v)=='R'):
                yield (int(v['bodyId']),body,e,int(cnt[e]))
    chains = list(to(VS,'LPi34',False))
    paths={'T4d':list(to(VS,'T4d')), 'T5d':list(to(VS,'T5d')), 'LPi34':chains}
    for kind in ('T4c','T5c'):
        paths[kind] = [r for pre,_,_,_ in chains for r in to(pre,kind)]
    prior = {k:[tuple(r) for r in meta['pairs_replaced'][k]] for k in OLD}
    for name,kind in zip(OLD,('T4d','T5d','T5c','LPi34','T4d'),strict=True):
        if not set(prior[name])<=set(paths[kind]):
            raise ValueError('inconsistent CSR edge '+name)
    owned = {e for r in meta['pairs_replaced'].values() for _,_,e,_ in r}
    extra = {k:[edge for edge in v if edge[2] not in owned] for k,v in paths.items()}
    if extra['T4d']:
        raise ValueError('parent not complete on T4d')
    report = {}
    for kind,edges in paths.items():
        inputs={r[0] for r in edges}
        active={b for b in inputs if peak[b]>meta['point_voltage_floor_mv']}
        observed_here=inputs & observed
        report[kind] = dict(sources=len(inputs),pairs=len(edges),contacts=sum(r[3] for r in edges),
                            recorded=len(observed_here),responding=len(active),
                            missing_responding=len(active-observed),extra_pairs=len(extra[kind]),
                            extra_contacts=sum(r[3] for r in extra[kind]))
    return prior,extra,report


def samples(meta,traces,name,required):
    """Reconstruct prepared pre-voltages, sampled before all graded kicks."""
    bodies=list(map(int,traces['bodies']))
    t4=list(map(int,traces['t4_bodies']))
    def join(key):
        return np.concatenate([traces['common_'+key],traces[name+'_'+key]])
    v=join('point_voltage')
    if join('spikes').any() or np.any(join('point_synapse')[:,[bodies.index(b) for b in (VS,FOCAL)]]):
        raise ValueError('not a silent ordinary input')
    if not np.isfinite(v).all():
        raise ValueError('bad recording')
    raw={b:v[:,i] for i,b in enumerate(bodies) if b in required}
    keep=[i for i,b in enumerate(t4) if b in required]
    a=np.concatenate([traces['t4_common'][:,keep],traces['t4_'+name][:,keep]])
    for j,i in enumerate(keep):
        raw[t4[i]]=a[:,j]
    if required-set(raw):
        raise ValueError('missing source trace')
    joint=meta['pairs_replaced']['T4d_VS'][0][0]
    # All recorded ordinary cells have no arriving point spikes. Joint T4
    # has its own prepare kernel, and no subsequent voltage kick.
    prepared={b:(x if b==joint else np.r_[REST_MV,REST_MV+DECAY*(x[:-1]-REST_MV)])
              for b,x in raw.items()}
    return prepared,v[:,[bodies.index(b) for b in (VS,FOCAL)]]

def route_parameters(name,meta):
    t4=meta['population_route']
    if name.startswith('T4'):
        eq=t4['joint_baseline_and_midpoint_mv'] if name=='T4d_VS' else t4['point_baseline_and_midpoint_mv']
        return eq,t4['reversal_mv'],t4['max_rate_per_contact_ms']
    if name.startswith('LPi'):
        return REST_MV,GLUCL_REVERSAL_MV,GLUCL_MAX_RATE_PER_CONTACT_MS
    return REST_MV,ACH_REVERSAL_MV,ACH_MAX_RATE_PER_CONTACT_MS


def replay(meta,paths,pre,held=(),*,isolated_events=None):
    # Every active row is assigned once. A separate tonic load control
    # keeps exactly the same target conductances and holds only the new
    # motion input at rest. The original focal T5c remains active.
    e=[r[2] for branch in paths.values() for r in branch]
    if len(e)!=len(set(e)):
        raise ValueError('duplicate delivery')
    targets=[VS,FOCAL]+sorted({r[1] for rows in paths.values() for r in rows}-{VS,FOCAL})
    ix={b:i for i,b in enumerate(targets)}
    routes=[]
    limit=len(next(iter(pre.values())))
    for name,rows in paths.items():
        if not rows:
            continue
        a,b,_,n=np.array(rows,dtype=np.int64).T
        eq,rev,rate=route_parameters(name,meta)
        owner=LaminaOrt(a,b,n,dt_ms=DT_MS,delay_ticks=DELAY_TICKS,
                        release_tau_ms=RELEASE_TAU_MS,rise_mv=RELEASE_RISE_MV,
                        release_midpoint_mv=eq,baseline_pre_mv=eq,chloride_mv=rev,
                        max_rate_per_contact_ms=rate,receptor_tau_ms=RECEPTOR_TAU_MS)
        src=owner.source_indices
        dst=np.array([ix[x] for x in owner.target_indices])
        tonic=owner.baseline_delta_mv(np.full(len(dst),REST_MV))
        if name in held:
            data=np.broadcast_to(eq,(limit,len(src)))
        elif name.startswith('LPi'):
            data=np.array([ix[x] for x in src])
        else:
            data=np.ascontiguousarray(np.stack([pre[x] for x in src],axis=1))
        routes.append((owner,data,dst,tonic))
    history=np.empty((limit,len(targets)))
    v=np.full(len(targets),REST_MV)
    # Optional isolated output assay, from the point profile in
    # male_cns_artificial_profile_20261122.load_boundary. All outgoing
    # ordinary edges leave this assay. No returning point inputs.
    if isolated_events is not None:
        ready=np.zeros(len(v),dtype=np.int64)
        threshold=-45.
        refractory=22
    for t in range(limit):
        h=REST_MV+DECAY*(v-REST_MV)
        if isolated_events is not None:
            allowed=t>=ready
            h[~allowed]=v[~allowed]
            fired=allowed & (h>threshold)
            if fired.any():
                isolated_events.extend((t,int(targets[j]),float(h[j])) for j in np.flatnonzero(fired))
        v=h.copy()
        for owner,data,dst,tonic in reversed(routes):
            u=h[data] if data.ndim==1 else data[t]
            kick=owner.advance(t,u,h[dst])-tonic
            if isolated_events is not None:
                kick[~allowed[dst]]=0.
            v[dst]+=kick
        if isolated_events is not None and fired.any():
            v[fired]=REST_MV
            ready[fired]=t+refractory
        history[t]=v
    if not np.isfinite(history).all() or (isolated_events is None and history.max()>-45.):
        raise ValueError('unhandled activity in a proposed feedback source')
    return history[:,0].copy(),history[:,1].copy(),float(history.max())


def evaluate(meta,rows,arrays):
    source=np.asarray(rows)
    stride=round(1/DT_MS)
    period=BASELINE_PERIODS[1]
    inp=np.stack([drive(x,stride) for x in source])
    events,_,_=simulate(np.vstack((np.zeros(inp.shape[1]),inp)),period,.5)
    windows={'moving':meta['direction']['moving']['ticks_half_open'],
             'all':(meta['onset_tick'],inp.shape[1])}
    out={}
    for key,(start,stop) in windows.items():
        section=source[:,start:stop]
        dv=section[1:]-section[:1]
        results=score(events[:,1:],start,stop)
        out[key]=dict(mean_uv=(dv.mean(axis=1)*1000).tolist(),
                      peak_abs_uv=(np.max(abs(dv),axis=1)*1000).tolist(),
                      signed_events=results['both_signed'],
                      identical_with_stationary=[results[k]['identical'] for k in ('pos','neg')],
                      unique_intervals=results['phase_blind']['intervals']['unique_to_own_scene'],
                      unique_counts=results['phase_blind']['count']['unique_to_own_scene'])
    arrays['voltage']=source
    arrays['events']=np.column_stack(np.nonzero(events[:,1:])).astype(np.int32)
    return out


def run(args):
    meta,peak,traces=archive(args.source)
    observed=set(map(int,traces['bodies']))|set(map(int,traces['t4_bodies']))
    prior,extra,coverage=anatomy(load(args.graph),meta,observed,peak)
    print('COVERAGE',json.dumps(coverage),flush=True)
    print('PROFILE',json.dumps(meta['population_route']),flush=True)
    variants={'parent':(prior,())}
    if coverage['T4c']['sources']==coverage['T4c']['recorded']:
        on={**prior,'T4c':extra['T4c'],'LPi34':extra['LPi34']}
        variants['on_tonic']=(on,('T4c',))
        variants['on_live']=(on,())
        if all(coverage[k]['sources']==coverage[k]['recorded'] for k in ('T5c','T5d')):
            both={**on,'T5c':extra['T5c'],'T5d':extra['T5d']}
            variants['both_tonic']=(both,('T4c','T5c','T5d'))
            variants['both_direct']=(both,('T4c','T5c'))
            variants['both_opponent']=(both,('T5d',))
            variants['both_live']=(both,())
    required={p for routes,_ in variants.values() for key,edges in routes.items()
              if not key.startswith('LPi') for p,_,_,_ in edges}
    series={k:[] for k in variants}
    checks={}
    for name in ARMS:
        presyn,observed_pair=samples(meta,traces,name,required)
        for key,(paths,held) in variants.items():
            vs,lpi,high=replay(meta,paths,presyn,held)
            if key=='parent':
                err=np.abs(observed_pair-np.column_stack((vs,lpi)))
                checks[name]=err.max(axis=0).tolist()
                print('PARENT_ERROR_MV',name,checks[name],flush=True)
                wrong=np.argwhere(err>TOLERANCE)
                if len(wrong):
                    tick,col=wrong[0]
                    raise ValueError((name,int(tick),(VS,FOCAL)[col],
                                      observed_pair[tick,col],(vs,lpi)[col][tick]))
            series[key].append(vs)
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    result=dict(source=REV,graph=GRAPH_ID,arms=ARMS,parent_error_mv=checks,
                coverage=coverage,primary_model='on_live',experiments={})
    arrays={}
    for key,rows in series.items():
        fields={}
        obs=evaluate(meta,rows,fields)
        print('VS_RESPONSE',key,json.dumps(obs),flush=True)
        arrays.update({key+'_'+k:v for k,v in fields.items()})
        result['experiments'][key]=obs
    np.savez_compressed(out/'responses.npz',**arrays)
    (out/'result.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path)
    cli.add_argument('--graph',type=Path)
    run(cli.parse_args())
