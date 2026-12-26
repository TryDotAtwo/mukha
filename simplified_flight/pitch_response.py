"""Trace a visual difference to a motor command or to the end of a second window."""
from collections import Counter
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .live_thermal_bench import (
    GRAPH_ID,DT_S,BASE,PPL,PARENT_S,AristaTonicProbe,FlightVision,Topology,MOTOR_BODIES,
    SPRING_REFERENCES_RAD,EmbodiedFlight,PitchBench,_SilentPilot,body,build,
    mechanical_control,conditional,profile,published,source_body)
from .landing_event_trace import VISUAL,DN
from .thermal_escape_replay import DELAY
from .vertical_archives import fetch,LOOP


def as_events(table):
    result=set(map(tuple,table.tolist()))
    if len(result)!=len(table):
        raise ValueError('duplicate body and tick')
    return result


def site(a,b,unit):
    ix=a.lookup[b]
    edges=np.flatnonzero(a.src==ix)
    recipients=a.ids[np.searchsorted(a.ptr,edges,side='right')-1]
    out={}
    for y,e in zip(recipients,edges,strict=True):
        k=a.kind[int(y)] or '?'
        row=out.setdefault(k,[0,0])
        row[0]+=1
        row[1]+=int(a.weights[e])
    return dict(body=b,kind=a.kind[b],instance=a.instance[b],side=a.side[b],
                point_mv_per_contact=float(unit[ix]),anatomical_outputs=out)


def compare(a,live,control,unit,seen):
    def group(b):
        k=a.kind[b] or '?'
        if b in MOTOR_BODIES: return 'decoded'
        if b in PPL: return 'PPL101'
        if k in VISUAL: return 'VPN'
        for prefix in ('DN','KC','MBON'):
            if k.startswith(prefix): return prefix
        return 'other'
    changes=sorted(as_events(live)^as_events(control))
    if not changes:
        return dict(changes=0,earliest={},counts={})
    fire=as_events(live)
    earliest={}
    counts=Counter()
    for t,b in changes:
        k=group(b)
        counts[k]+=1
        if k not in earliest:
            earliest[k]=[t,b,a.kind[b],(t,b) in fire]
    t0=changes[0][0]
    first=[]
    for t,b in changes:
        if t!=t0: break
        if b not in seen: seen[b]=site(a,b,unit)
        first.append((int(b),a.kind[b],(t,b) in fire))
    return dict(changes=len(changes),earliest=earliest,counts=dict(counts),first_tick=t0,
                first=first,earliest_possible_point_arrival=t0+DELAY)


def motors(rows):
    z=rows['events']
    return z[np.isin(z[:,1],MOTOR_BODIES)]


def assign(a,root,spec,labels,lock,variant):
    """Preserve the previous consensus, including its stated uncertainties."""
    if variant in spec['variants']:
        return profile(spec,labels,variant),None
    if variant not in ('no_current','per_cell'):
        raise ValueError(variant)
    from .first_chemistry_event import observed
    from .thermal_type_evidence import transmitter,CHEMICALS
    details=observed(a,root,lock)
    choices=Counter()
    signed=dict(spec['shared_assumptions'],unclear=0)
    base=list(labels)
    for i,nt in enumerate(labels):
        if nt!='unclear': continue
        r=details(int(a.ids[i]))
        marker=transmitter(r['ground_truth'])
        cell=transmitter(r['individual'])
        if variant=='per_cell':
            if marker in CHEMICALS:
                base[i]=marker
            elif marker in ('missing','unclear') and cell in CHEMICALS:
                base[i]=cell
        choices[base[i]]+=1
    gain=np.array([signed[x]*spec['weight_mv_per_contact'] for x in base],float)
    print('SIGN_POLICY',variant,dict(choices),flush=True)
    return gain,dict(policy=variant,counts=dict(choices),source=lock,
                     unclassified_fast_sign=0,confidence_threshold=None)


def run(root,folder,out,condition):
    arm,variant=condition.split('-',1)
    if arm not in ('sham','warm'): raise ValueError(arm)
    a,_,paths,_=published(root)
    spec,original,labels,lock=conditional(folder,a,root)
    unit,policy=assign(a,root,spec,labels,lock,variant)
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    xml=source_body(root)
    neutral=EmbodiedFlight(PitchBench(0.),body(xml,0),_SilentPilot(),(5.,3.))
    top=Topology(a,paths,vision,original)
    thermal=AristaTonicProbe(a.ids,allocation='per_arista')
    prefix=round(PARENT_S/DT_S)+max(round(1/(f*DT_S)) for f in thermal.target_hz(BASE))
    base_steps=prefix//neutral.neural_ticks
    steps=base_steps+base_steps
    split=base_steps*neutral.neural_ticks
    n=steps*neutral.neural_ticks
    monitor=sorted(set(top.vs+top.dn+top.vpn)|set(MOTOR_BODIES)|set(PPL)|
                   {b for b,k in a.kind.items() if k in DN})
    angles=sorted(SPRING_REFERENCES_RAD)
    out.mkdir(exist_ok=True)
    trials={}
    from .refire_access import motor_roster
    leg=set().union(*motor_roster(a,'R').values())
    arrays={'monitor':np.array(monitor),'retina':vision.body_ids}
    meta=dict(graph=GRAPH_ID,condition=condition,induction=False,dt_s=DT_S,ticks=n,
              split=split,graded_pairs=top.owned,profile=spec,episodes={},first_sites={},
              monitor_types=[a.kind[b] for b in monitor])
    if policy is not None:
        meta['unclear_policy']=policy
        arrays['effective_point_mv_per_contact']=unit
    for k,angle in [('blind',angles[0])]+[(str(x),x) for x in angles]:
        rows,cost=build(a,vision,top,unit,neutral.eyes,xml,angle,arm,steps,monitor,occluded=k=='blind')
        if bool(np.any(rows['drive']))==(k=='blind'): raise ValueError('missing or leaked input')
        trials[k]=rows
        meta['episodes'][k]=dict(spikes=len(rows['events']),motor=motors(rows).tolist(),seconds=cost)
        emitted=Counter(int(b) for t,b in rows['events'] if b in leg)
        meta['episodes'][k]['leg_emissions']=dict(emitted)
        print('RIGHT_LEG',condition,k,dict(emitted),flush=True)
        for field,x in rows.items():
            arrays[k+'_'+field]=x
    # Read controls only after simulation, never as live input.
    if policy is None:
        manifest=json.loads((Path(__file__).resolve().parents[1]/
            'remote_work/flight_vertical_20261226/loop_manifest.json').read_text())
        key,=[k for k in manifest['members'] if k.endswith('-'+condition)]
        fetch(LOOP,(key+'/live.npz',key+'/live.json'),folder)
        old=json.loads((folder/'live.json').read_text())
        if old['graph']!=GRAPH_ID or old['condition']!=condition or old['vehicle_steps']!=base_steps:
            raise ValueError('different parent')
    blind=trials['blind']
    bm=motors(blind)
    print('OCCLUDED',condition,len(blind['events']),len(bm),bm[:5].tolist(),flush=True)
    for angle in angles:
        k=str(angle)
        rows=trials[k]
        report=meta['episodes'][k]
        live=rows['events']
        if policy is None:
            with np.load(folder/'live.npz') as z:
                old_events=z[k+'_events']
            prefix_events=live[live[:,0]<split]
            report['prefix_identical']=np.array_equal(old_events,prefix_events)
            if not report['prefix_identical']:
                report['prefix_change']=compare(a,prefix_events,old_events,unit,meta['first_sites'])
                print('PREFIX_CHANGED',k,report['prefix_change'],flush=True)
        report['vs_blind']=compare(a,live,blind['events'],unit,meta['first_sites'])
        print('NEURAL_EFFECT',condition,angle,report['vs_blind'],flush=True)
        if angle==angles[0]:
            pose,ref=blind['body'],blind['vehicle']
        else:
            pose,ref=mechanical_control(a,xml,angle,bm,n)
            arrays[k+'_control_body']=pose
            arrays[k+'_control_vehicle']=ref
        dx=rows['body']-pose
        dv=rows['vehicle']-ref
        same=np.array_equal(motors(rows),bm)
        if same and (np.any(dx) or np.any(dv)):
            np.savez_compressed(out/'failed.npz',**arrays)
            raise ArithmeticError('matched drive changed mechanics on the same machine')
        outcome=dict(identical_motor=same,peak_command_delta=float(abs(dx[:,-1]).max()),
                     peak_applied_delta=float(abs(dv[:,1]).max()),final_deg=math.degrees(rows['vehicle'][-1,2]),
                     absolute_error_change_deg=math.degrees(abs(rows['vehicle'][-1,2])-abs(ref[-1,2])),
                     first_contact_tick=next((int(r[0]) for r in rows['body'] if r[4] or r[5]),None))
        report['mechanics']=outcome
        print('CONTROL_EFFECT',condition,angle,len(live),len(motors(rows)),outcome,flush=True)
    left,right=[trials[str(x)] for x in angles]
    meta['opposite']=compare(a,left['events'],right['events'],unit,meta['first_sites'])
    delta=abs(left['voltage']-right['voltage'])
    contrast={}
    for j,b in enumerate(monitor):
        k=a.kind[b] or '?'
        if not np.any(delta[:,j]): continue
        t=int(np.flatnonzero(delta[:,j])[0])
        peak=float(delta[:,j].max())
        first,largest=contrast.get(k,(n,0.))
        contrast[k]=[min(first,t),max(largest,peak)]
    meta['opposite_voltage']=contrast
    print('OPPOSITE',condition,meta['opposite'],flush=True)
    print('TYPE_MV',condition,contrast,flush=True)
    for b,entry in meta['first_sites'].items():
        print('EARLY_SITE',b,entry['kind'],entry['instance'],entry['point_mv_per_contact'],
              {k:v for k,v in entry['anatomical_outputs'].items() if k.startswith('DN')},flush=True)
    (out/'response.json').write_text(json.dumps(meta,allow_nan=False,indent=2)+'\n')
    np.savez_compressed(out/'response.npz',**arrays)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('recorded'),Path('vertical'),os.environ['BACKGROUND'])
