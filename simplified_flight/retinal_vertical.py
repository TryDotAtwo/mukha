"""Conditional replay from the same optics and OFF circuitry as the native pilot.

The solver is valid up to the first threshold crossing in this subnetwork,
with no additional point synapses active. It does not simulate the rest of
MaleCNS, drive the craft or set a flight verdict.
"""
import csv
from dataclasses import replace
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from .binocular_reafference_check import render
from .cockpit import Pose
from .descending_visual_inputs import RELEASE
from .dnovs2_phase_replay import REV, SHA, URL
from .embodied import EyeFrame
from .flight_vision import FlightVision
from .lamina_ort import LaminaOrt
from .optics import CockpitOptics
from .pitch_bench import PitchBench
from .resident_lamina_ort_check import PARAMETERS, EDGE_SHA
from .resident_ort_pilot import AdaptedFlightVision
from .t5_ct1_slice import GRAPH_FILES, GRAPH_ID
from .vertical_input_replay import (ARMS, DT_MS, DECAY, DELAY_TICKS, REST_MV,
                                    TOLERANCE, evaluate, replay)
from .vs_native_off_population import off_paths
from .vs_visual_population import Anatomy, VS


def published(root):
    """Use the original anatomy and vision readers for provenance and column selection."""
    with urlopen(RELEASE,timeout=120) as response, (root/'graph.zip').open('wb') as f:
        shutil.copyfileobj(response,f)
    files = {**{k:'malecns_v1_candidates/'+k for k in (*GRAPH_FILES,'body_ids.npy')},
             'l1.csv':'r16_l1_column_edges_v1/direct_edges.csv',
             'l2.csv':'r16_l1_l2_paths_v1/l2_direct_edges.csv',
             'status.csv':'r16_l1_l2_paths_v1/receptor_path_status.csv'}
    with ZipFile(root/'graph.zip') as z:
        for k,suffix in files.items():
            entries=[m for m in z.namelist() if m.endswith(suffix)]
            if len(entries)!=1:
                raise ValueError((suffix,[m for m in z.namelist() if 'r16_l' in m][:15]))
            with z.open(entries[0]) as src,(root/k).open('wb') as target:
                shutil.copyfileobj(src,target)
    return staged(root)


def staged(root):
    """Reopen an already staged graph with the same input checks as first use."""
    anat=Anatomy(root,root/'status.csv')
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy')
    paths,endpoints=off_paths(anat,root/'l2.csv')
    for role in ('l1','l2'):
        table=root/(role+'.csv')
        if sha256(table.read_bytes()).hexdigest()!=EDGE_SHA[role]:
            raise ValueError('different receptor edge list')
        with table.open(newline='') as f:
            paths[role]=[(int(r['r16_body_id']),int(r[role+'_body_id']),int(r['synapse_contacts']))
                         for r in csv.DictReader(f)]
    print('ROUTES',json.dumps({k:[len(v),sum(r[2] for r in v)] for k,v in paths.items()}))
    return anat,vision,paths,endpoints


def reference(paths,endpoints):
    with urlopen(URL,timeout=100) as response:
        blob=response.read()
    if sha256(blob).hexdigest()!=SHA:
        raise ValueError('recording revision')
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:') as tar:
        def get(name):
            with tar.extractfile('result/'+name) as f:
                return f.read()
        opt=json.loads(get('optics/result.json'))
        parent=json.loads(get('yaw/result.json'))
        full=json.loads(get('yaw_boundary/result.json'))
        pop=json.loads(get('population/result.json'))
        off={k:paths[k] for k in ('retina_to_l3','lamina_to_tm','tm_to_t5')}
        # vs_native_off_population wrote text with the native line ending.
        body=json.dumps({**off,**endpoints},separators=(',',':')).encode()
        encodings={sha256(body+eol).hexdigest():repr(eol) for eol in (b'\r\n',b'\n')}
        check=parent['off_paths_sha256']
        print('PATHS',check,encodings.get(check),flush=True)
        if (any(x['graph_sha256']!=GRAPH_ID for x in (opt,parent,full,pop))
                or full['parent_traces_sha256']!=parent['traces_sha256']
                or any(full['spike_counts']) or tuple(opt['arms'])!=ARMS
                or opt['dt_ms']!=DT_MS or check not in encodings):
            raise ValueError(('graph, trace, silent boundary or OFF path mismatch',check,encodings,full['spike_counts'],opt['arms']))
        def archive(path):
            return np.load(io.BytesIO(get(path)),allow_pickle=False)
        return opt,pop,archive('optics/frames.npz'),archive('yaw/traces.npz'),archive('yaw_boundary/cells.npz')


def camera(optics_record):
    poses=tuple(Pose(tuple(x),tuple(map(tuple,m))) for x,m in
                zip(optics_record['camera_origin_mm'],optics_record['camera_rotation'],strict=True))
    return CockpitOptics(optics_record['optical_center_mm']),poses


def pitch_exposures(opt,frames,*,check_parent=True,optics_override=None):
    optics,poses=camera(opt)
    if optics_override is not None:
        optics=optics_override
    ticks=frames['exposure_ticks']
    angle=frames['yaw_deg']  # same angular schedule, rotation around the Y axis
    bench=PitchBench(0.)
    neutral=bench.state()
    on=opt['baseline_ticks']
    ramp=opt['ramp_ticks']
    scenes=[]
    for trajectory in angle:
        seq=[]
        for t,deg in zip(ticks,trajectory,strict=True):
            bench.tick=int(t*DT_MS/(1000.*bench.dt))
            bench.pitch_rad=math.radians(float(deg))
            speed=trajectory[-1]/(ramp*DT_MS/1000.) if on<t<on+ramp else 0.
            bench.velocity=math.radians(float(speed))
            craft=replace(bench.state(),foot_clearance=neutral.foot_clearance)
            seq.append(render(optics,craft,poses,int(t)))
        scenes.append(seq)
    if check_parent and not all(np.array_equal(image,frames['rgb'][0,0,i]) for i,image in
               enumerate((scenes[0][0].left_rgb,scenes[0][0].right_rgb))):
        raise ValueError('re-rendered neutral view differs from original camera')
    return scenes


def stimuli(opt,frames,vision):
    rgb=frames['rgb']
    ticks=frames['exposure_ticks']
    if not np.array_equal(frames['bodies'],vision.body_ids) or not np.all(np.diff(ticks)==opt['hold_ticks']):
        raise ValueError('retinal order or clock')
    yaw=[[EyeFrame(int(t),*pair) for t,pair in zip(ticks,arm,strict=True)] for arm in rgb]
    projector=AdaptedFlightVision(vision,yaw[0][0],baseline_scope=opt['projector']['baseline_scope'],
                                   contrast_gain=opt['projector']['contrast_gain'])
    def project(scenes):
        return np.asarray([[projector.project(f)[1] for f in row] for row in scenes])
    existing=project(yaw)
    if projector.metadata()!=opt['projector'] or not np.array_equal(existing,frames['projected_mv']):
        raise ValueError('optical reader failed to reproduce the recorded yaw drive')
    imposed=project(pitch_exposures(opt,frames))
    fork=opt['common_exposures']
    if np.any(imposed[0]) or np.any(imposed[:,:fork]) or not np.isfinite(imposed).all():
        raise ValueError('stationary drive, prefix or optical values invalid')
    for side,mask in [('L',vision._left),('R',vision._right)]:
        stats=[int(np.any(x[:,mask]!=0,axis=0).sum()) for x in imposed[1:]]
        print('PITCH_RECEPTORS',side,stats,flush=True)
    return existing,imposed

def compact_path(paths):
    lamina=paths['l1']+paths['l2']+paths['retina_to_l3']
    return [('Ort',lamina,PARAMETERS['chloride_mv']), ('Tm',paths['lamina_to_tm'],0.),
            ('T5',paths['tm_to_t5'],0.)]


def path_trace(drives,hold,retinal,rows,watch,*,emit=False,lamina_feedback=None):
    """All presynaptic samples precede all deliveries on the same tick.

    With no point spikes or additional external inputs, only leak, the
    projected retinal drive and the named delayed owners affect these cells.
    """
    ids=sorted(set(retinal)|set(watch)|{b for _,route,_ in rows for x,y,n in route for b in (x,y)})
    index={b:i for i,b in enumerate(ids)}
    optic=[index[b] for b in retinal]
    watch=[index[b] for b in watch]
    pairs=set()
    layers=[]
    for role,triples,rev in rows:
        edges={(a,b) for a,b,n in triples}
        if len(edges)!=len(triples) or pairs & edges:
            raise ValueError('double ownership '+role)
        pairs.update(edges)
        a,b,n=np.array([(index[x],index[y],n) for x,y,n in triples]).T
        route=LaminaOrt(a,b,n,dt_ms=DT_MS,delay_ticks=DELAY_TICKS,
                        baseline_pre_mv=REST_MV,release_midpoint_mv=REST_MV,
                        **{**PARAMETERS,'chloride_mv':rev})
        tonic=route.baseline_delta_mv(np.full(len(route.target_indices),REST_MV))
        layers.append((route,tonic))
    t=0
    v=np.full(len(ids),REST_MV)
    result=np.empty((hold*len(drives),len(watch)))
    # Optional regional experiment. One state per selected lamina cell.
    feedback=lamina_feedback(index) if lamina_feedback is not None else None
    active=np.array(optic)
    for drive in drives:
        for _ in range(hold):
            h=REST_MV+DECAY*(v-REST_MV)
            if feedback is not None:
                feedback.prepare(v,h)
            if h.max()>-45. or not np.isfinite(h).all():
                raise ValueError(('left silent regime',t,ids[int(h.argmax())],float(h.max())))
            h[active]+=drive
            v=h.copy()
            for owner,tonic in reversed(layers):
                dst=owner.target_indices
                v[dst]+=owner.advance(t,h[owner.source_indices],h[dst])-tonic
            result[t]=(h if emit else v)[watch]
            t+=1
    return result


def t5_inputs(anat,endpoints):
    return sorted({x for triples in endpoints.values() for x,y,n in triples if anat.side[x]=='R'})


def agreement(opt,drives,traces,peaks,vision,paths,observed):
    """Check polarity-resolved recorded time series, then all contrast peaks."""
    columns={int(x):i for i,x in enumerate(traces['bodies'])}
    watched=sorted(set(observed)&set(columns))
    if not watched:
        raise ValueError('no time-series overlap')
    idx=[observed.index(b) for b in watched]
    coord=[columns[b] for b in watched]
    fork=opt['hold_ticks']*opt['common_exposures']
    errors=[]
    for i,scene in enumerate(ARMS[1:],1):
        wave=path_trace(drives[i],opt['hold_ticks'],vision.body_ids,compact_path(paths),observed)
        expected=np.concatenate((traces['common_point_voltage'][:,coord],
                                 traces[scene+'_point_voltage'][:,coord]))
        err=np.abs(wave[:,idx]-expected)
        errors.append(float(err.max()))
        print('T5_TRACES',scene,watched,errors[-1],flush=True)
        wrong=np.argwhere(err>TOLERANCE)
        if wrong.size:
            t,j=map(int,wrong[0])
            raise ValueError(('T5',scene,t,watched[j],float(expected[t,j]),float(wave[t,idx[j]])))
        if i==1:
            pos=wave
    delta=np.abs(pos[fork:]-wave[fork:])
    order=dict(zip(map(int,peaks['body']),range(len(peaks['body']))))
    indices=[order[b] for b in observed]
    expected=peaks['peak_abs_mv'][indices]
    peak=delta.max(axis=0)
    err=abs(peak-expected)
    print('T5_PEAKS',len(peak),float(err.max()),flush=True)
    if not (expected>TOLERANCE).any() or np.any(err>TOLERANCE):
        j=int(err.argmax())
        raise ValueError(('T5 contrast validation',observed[j],expected[j],peak[j]))
    active=delta>1e-8
    onset=np.where(active.any(0),active.argmax(0)+fork,-1)
    return dict(n=len(observed),recorded_overlap=watched,time_series_error_mv=errors,
                max_peak_error_mv=float(err.max()),active=int(active.any(0).sum()),
                first_tick_differences=int(np.sum(onset!=peaks['first_voltage_tick'][indices])))


def t5_paths(anat,endpoints,meta):
    routes = meta['pairs_replaced']
    prior = {k:routes[k] for k in ('T5d_VS','T5c_LPi','LPi_VS')}
    owned = {r[2] for group in prior.values() for r in group}
    def edges(targets,kind,right=True):
        return [(x,y,e,n) for y in targets for x,e,n in anat.typed(anat.inputs(y),kind)
                if (not right or anat.side[x]=='R') and e not in owned]
    cells=[x for x,_,_ in anat.typed(anat.inputs(VS),'LPi34')]
    extra={'T5d':edges([VS],'T5d'),'T5c':edges(cells,'T5c'),'LPi34':edges([VS],'LPi34',False)}
    return {**prior,**extra}


def run(root,output):
    anat,vision,paths,endpoints=published(root)
    opt,meta,frames,traces,peaks=reference(paths,endpoints)
    yaw,pitch=stimuli(opt,frames,vision)
    cells=t5_inputs(anat,endpoints)
    validation=agreement(opt,yaw,traces,peaks,vision,paths,cells)
    print('YAW_MATCH',json.dumps(validation),flush=True)
    downstream=t5_paths(anat,endpoints,meta)
    variants={'graded':(), 'direct':('T5c_LPi','T5c'), 'opponent':('T5d_VS','T5d')}
    store={k:[] for k in variants}
    sensory={}
    raw={}
    for name,drive in zip(ARMS,pitch,strict=True):
        emit=path_trace(drive,opt['hold_ticks'],vision.body_ids,compact_path(paths),cells,emit=True)
        pre={b:emit[:,j] for j,b in enumerate(cells)}
        raw['t5_'+name]=emit
        active=np.max(np.abs(emit-REST_MV),axis=0)>1e-8
        sensory[name]={k:sum(int(on) for b,on in zip(cells,active) if anat.kind[b]==k)
                       for k in ('T5c','T5d')}
        print('PITCH_T5',name,json.dumps(sensory[name]),flush=True)
        for key,held in variants.items():
            x,_,_=replay(meta,downstream,pre,held)
            store[key].append(x)
    arrays={}
    results={}
    for key,waves in store.items():
        fields={}
        obs=evaluate(meta,waves,fields)
        results[key]=obs
        arrays.update({key+'_'+k:v for k,v in fields.items()})
        print('PITCH_OFF',key,json.dumps(obs),flush=True)
    output.mkdir(exist_ok=True)
    summary=dict(parent=REV,graph=GRAPH_ID,yaw=validation,active=sensory,experiments=results,
                 scene='pitch at the original settled yaw camera pose',arm_order=ARMS,
                 vs_body=VS,source_samples='prepared',induction=False)
    (output/'result.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(output/'response.npz',**arrays)
    np.savez_compressed(output/'inputs.npz',cells=cells,retina=vision.body_ids,drive=pitch,**raw)


if __name__=='__main__':
    with TemporaryDirectory() as work:
        run(Path(work),Path('vertical'))
