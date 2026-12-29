"""Live bilateral vision, ambient VP2 and physical pitch actuation."""
import os
from pathlib import Path
from time import perf_counter
import json
import resource
import math
import numpy as np
from reference.absorbed_light_assay import FLUX,SEED,MICROVILLI
from reference.dark_conductance import LI_V,E_SYN
from .retinal_vertical import GRAPH_ID,published
from .flight_vision import FlightVision
from .live_signed_point import Topology,LivePoint
from .point_frontier import chemistry
from .pitch_response import assign
from .relay_operating import traces
from .thermal_escape_replay import DT_MS,REST
from .field_molecular import new_cell,agreement
from .live_thermal_bench import body,source_body,PitchBench,SPRING_REFERENCES_RAD,EmbodiedFlight
from .resident_pilot import ResidentPilot,MOTOR_BODIES


from reference.strict_membrane import CompiledReceptor
from .ambient_response import PARENT,difference
from .vertical_archives import fetch
from .live_thermal_bench import BASE,AristaTonicProbe,PPL
from .lens_positions import lens_centres
from .eye_geometry import APERTURE_DEG
from .continuous_photons import ContinuousCamera
from .cockpit_molecular import MarkedEye
from .landing_event_trace import DN,VISUAL

PULSE=('https://github.com/TryDotAtwo/mukha/releases/download/visual-response-20261228/visual-response.zip',
       '497aa9f46cc780cba87682dc14436fea6eded72434835c5d0c7f87f755ce4724')


class LiveEye(MarkedEye):
    cell_type=CompiledReceptor


def run(name):
    start=perf_counter()
    ref=Path('check')
    intrinsic=json.loads(Path('parent/intrinsic-full/response.json').read_text())
    trial=intrinsic['conditions']['pulse']
    verified=agreement(trial['stop']-trial['start'],CompiledReceptor)
    fetch(PARENT,['continuous-photons/cockpit.'+k for k in ('json','npz')],ref)
    fetch(PULSE,['ambient-response/ambient.'+k for k in ('json','npz')],ref)
    parent=json.loads((ref/'cockpit.json').read_text())
    pulse=json.loads((ref/'ambient.json').read_text())
    n,m=pulse['steps'],parent['ticks']
    angles=sorted(SPRING_REFERENCES_RAD)
    if (pulse['graph']!=GRAPH_ID or parent['graph']!=GRAPH_ID or pulse['optical_ticks']!=m
            or pulse['dt_ms']!=DT_MS or pulse['induction'] or angles!=parent['angles_deg']
            or pulse['spike_to_motor']!=list(MOTOR_BODIES)):
        raise ValueError('different assay')
    angle=dict(zip(('minus','plus'),angles,strict=True))[name]
    out,root=Path('vertical'),Path('resources')
    out.mkdir(exist_ok=True)
    root.mkdir(exist_ok=True)
    key,_,tr=next(traces())
    if key!='on':raise ValueError('reference')
    offset={f:x[0]-REST for f,x in tr.items()}
    a,_,paths,_=published(root)
    spec,labels,lock=chemistry(a,root)
    units,_=assign(a,root,spec,labels,lock,'no_current')
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    assets=lens_centres(axis_field='ucl_rot')
    vision=ContinuousCamera(root,vision,assets,aperture_deg=APERTURE_DEG,white=FLUX,
                            sites=MICROVILLI,seed=SEED,score=True)
    cells=sorted(map(int,vision.body_ids[vision.registered_mask()]))
    top=Topology(a,paths,vision,labels,on_path='relay',l2_return_to=cells,
                 relay_offsets_mv=offset,vertical='bilateral')
    base={x:new_cell(SEED if x==intrinsic['aperture'] else [SEED,x]).checkpoint() for x in cells}
    xml=source_body(root)
    eye=LiveEye(vision,base,FLUX,resting_mv=LI_V,reversal_mv=E_SYN,share=1.)
    del base
    eye.reset_record()
    with np.load(ref/'cockpit.npz',allow_pickle=False) as z:
        recorded=z[name+'_voltage']
        prior_photons=z[name+'_photons']
        checkids=z['record_ids']
        if z['body_ids'].tolist()!=cells:raise ValueError('different aperture list')
    with np.load(ref/'ambient.npz',allow_pickle=False) as z:
        clipped=z[name+'_events']
        pulse_vehicle=z[name+'_recorded_craft']
        silent=z[name+'_motor_off_craft']
        heat_ids=z['thermal_ids']
        heat_mv=z['thermal_increments_mv']
    ci=np.array([a.lookup[int(b)] for b in checkids],np.intp)
    kind=np.array([a.kind[int(b)] or '' for b in a.ids])
    keep=np.flatnonzero(np.isin(kind,(*DN,*VISUAL,'VS','DNp22','Pm4','TRN_VP2','DNp31','IN12A001'))|
                        np.isin(a.ids,(*MOTOR_BODIES,*PPL)))
    circuit=LivePoint(top,units,keep,retina=eye)
    # R voltages and photon counts plus their contiguous export copies.
    columns=len(eye.rows)
    reserve=n*columns*(np.dtype(np.float64).itemsize+prior_photons.dtype.itemsize)*2
    circuit.plan_delivery(n,reserve=reserve,folder=root)
    if (top.owned!=pulse['graded_pairs'] or top.owned!=parent['graded_pairs']
            or lock['sha256']!=parent['chemistry']['sha256'] or vision.identity!=parent['vision']
            or circuit.identity!=parent['model']):
        raise ValueError(('different circuit',circuit.identity,parent['model']))
    thermal=AristaTonicProbe(a.ids,allocation='per_arista')
    ht,kicks=thermal.project(0,BASE,1)
    if not np.array_equal(heat_ids,a.ids[ht]) or not np.array_equal(heat_mv,kicks):
        raise ValueError('different background')
    drive=np.zeros(len(a.ids))
    drive[ht]=kicks
    pilot=ResidentPilot(circuit,a.ids,None,thermal=thermal)
    bench=PitchBench(math.radians(angle))
    rig=EmbodiedFlight(bench,body(xml,angle),pilot,(5.,3.),eye_origin='eye_mass',facet_sensor=vision)
    if n%rig.neural_ticks or m%rig.neural_ticks:raise ValueError('incomplete vehicle step')
    report=dict(name=name,angle_deg=angle,graph=GRAPH_ID,graph_size=[len(a.ids),len(a.weights)],
                model=circuit.identity,retina=vision.identity,graded_pairs=top.owned,thermal_c=BASE,
                reference=PARENT,pulse=PULSE,agreement=verified,induction=False,dt_ms=DT_MS,
                spatial_apl=False,training=False,biological_acceptance=False)
    posture=[]
    craft_log=[]
    clock=[]
    eyes=[]
    motor=[]
    observed=[]
    def capture(plant,cockpit,frame):
        eyes.append(np.stack((frame.left_rgb,frame.right_rgb)))
        if not frame.photon_packet.identity==vision.identity:raise ValueError('image source')
    def sample(row):
        if row.tick:
            if (row.tick!=circuit.tick or pilot._vision_inputs is not rig.eyes.photon_packet
                    or not np.array_equal(pilot._drive,drive[None,:])):
                raise ValueError(('clock or sensory input',row.tick))
            motor.append(pilot.last_trace['spikes'][0])
            j=row.tick-1
            if j<m:
                v=circuit.v[ci]
                if not np.array_equal(v,recorded[j]):
                    i=int(np.flatnonzero(v!=recorded[j])[0])
                    raise ArithmeticError(('voltage mismatch',j,int(checkids[i]),v[i],recorded[j,i]))
                if not np.array_equal(eye.counts[-1],prior_photons[j]):
                    raise ArithmeticError(('photon mismatch',j))
            # Store R voltage for causal follow-up without resampling chemistry.
            observed.append(circuit.v[eye.rows])
        forces=[sum(v) for v in row.pitch_contact_normal_force_model_units]
        posture.append((row.tick,*pilot.activation,row.right_knee_opening_rad,*forces,
                        row.stick_rad[1],row.controls.pitch))
    sample(rig.cockpit.observe())
    def save():
        report['end_tick']=circuit.tick
        report['delivery']=circuit.delivery.report()
        report['elapsed_s']=perf_counter()-start
        report['max_rss_kib']=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        (out/'live.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        np.savez_compressed(out/'live.npz',events=np.asarray(circuit.journal,dtype=np.int64).reshape(-1,2),
            monitor=a.ids[keep],types=kind[keep],volts=np.asarray(circuit.volts),
            motor_ids=MOTOR_BODIES,motor=np.asarray(motor),posture=np.asarray(posture),
            vehicle=np.asarray(craft_log),eyes=np.asarray(eyes),clock=np.asarray(clock),
            receptor_ids=a.ids[eye.rows],receptor=np.asarray(observed),photons=np.asarray(eye.counts))
    print('LIVE',name,n,top.owned,len(cells),flush=True)
    begin=perf_counter()
    try:
        for _ in range(n//rig.neural_ticks):
            previous=posture[-1][-1]
            craft,last=rig.advance(temperature_c=BASE,induction=False,capture=capture,observe_body_step=sample)
            if craft.applied[1]!=previous or last.tick!=circuit.tick:
                raise AssertionError('physical pitch or clock')
            craft_log.append((craft.tick,craft.applied[1],bench.pitch_rad,bench.velocity))
            if circuit.tick%rig.eye_ticks==0 or circuit.tick==n:
                wall=perf_counter()-begin
                clock.append((circuit.tick,wall,len(circuit.journal)))
                if circuit.tick==m:
                    if circuit.journal:raise ArithmeticError('unexpected prefix spike')
                    report['matched_prefix']=m
                    report['prefix_wall_s']=wall
                print('FRAME',name,*clock[-1],circuit.journal[:1],flush=True)
    except (ArithmeticError,AssertionError,ValueError) as err:
        hits=eye.rows[circuit.inbox[eye.rows]!=0]
        report['stopped']=dict(reason=str(err),tick=circuit.tick,body=a.ids[hits].tolist(),
                               incoming=circuit.inbox[hits].tolist())
        save()
        raise
    events,volts=circuit.evidence()
    vehicle=np.asarray(craft_log)
    if (not np.array_equal(vehicle[:,0],silent[:,0]) or not np.array_equal(vehicle[:,0],pulse_vehicle[:,0])
            or not np.isfinite(volts).all() or not np.isfinite(vehicle).all()):
        raise ValueError('different vehicle clock or invalid trajectory')
    motor_journal=events[np.isin(events[:,1],MOTOR_BODIES)]
    if np.sum(motor)!=len(motor_journal) or not all(motor[t][MOTOR_BODIES.index(b)] for t,b in motor_journal):
        raise ArithmeticError('motor record mismatch')
    def metrics(other):
        dx=np.degrees(abs(vehicle[:,2])-abs(other[:,2]))
        return dict(peak_applied=float(abs(vehicle[:,1]-other[:,1]).max()),
                    mean_error_deg=float(dx.mean()),final_error_deg=float(dx[-1]))
    def first_matching(test):
        for t,b in events:
            typ=a.kind[int(b)] or '?'
            if test(typ):return [int(t),int(b),typ]
    report.update(events=len(events),photons=int(np.sum(eye.counts)),spontaneous_proposals=len(eye.proposals),
          duration_s=perf_counter()-begin,first=first_matching(lambda x:True),
          first_pm4=first_matching(lambda x:x=='Pm4'),first_vp2=first_matching(lambda x:x=='TRN_VP2'),
          first_dn=first_matching(lambda x:x.startswith('DN')),motor=motor_journal.tolist(),
          live_vs_pulse=difference(a,events,clipped),live_vs_motor_off=metrics(silent),
          live_vs_pulse_dynamics=metrics(pulse_vehicle),final_deg=float(np.degrees(vehicle[-1,2])))
    print('LIVE_RESULT',name,json.dumps(report,allow_nan=False),flush=True)
    save()


if __name__=='__main__':run(os.environ['ARM'])
