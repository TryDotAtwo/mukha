"""Full continuous molecular optics in the ordinary physical pitch session.

A new simulation starts from dark receptors with streams keyed uniformly
by anatomical body ID. Neither an old trace nor a reward waveform is
required. An explicit engineering profile permits KC release dynamics and induction.
"""
from dataclasses import asdict
from pathlib import Path
import json
import math
import resource
from time import perf_counter_ns

import numpy as np

from .ambient_live import (APERTURE_DEG,FLUX,SEED,MICROVILLI,LI_V,E_SYN,LiveEye,
    FlightVision,ContinuousCamera,lens_centres,new_cell,traces,REST,Topology,
    LivePoint,chemistry,assign,published,GRAPH_ID,AristaTonicProbe,PPL,BASE,
    EmbodiedFlight,PitchBench,source_body)
from .cockpit import DT_S
from reference.absorbed_photons import CAPACITANCE_UF_CM2
from .thermal_escape_replay import TAU_M_MS
from .l2_receptor_return import ReturnEye
from .foreleg_readout import ForelegPilot
from .pitch_session import resolve_transfer
from .pitch_snapshot import read,save
from .passive_pitch_contact_check import prepare_passive_pitch_start
from .registered_gaze import MANIFEST,XML
from .resident_pilot import RightKneeInput,RIGHT_KNEE_AFFERENT_BODY
from .retinal_vertical import staged
from .signed_heat_pulse import PARENT_S,WARM


SLOPE_PROFILE=('signed-point-slope-v1',CAPACITANCE_UF_CM2,TAU_M_MS)


class TimedEye(LiveEye):
    elapsed_ns=0
    group=None
    retinal_profile=None
    sample_density=False
    first_synaptic=None

    def take_point_trace(self,trace):
        # Sign, multiplicity and decay remain the point hypothesis.
        # Preserve the instantaneous current term dv/dt in mV/ms.
        if self.retinal_profile!=SLOPE_PROFILE:
            raise ValueError('unknown retinal transfer')
        self.point_density=(CAPACITANCE_UF_CM2/TAU_M_MS)*trace[self.rows]

    def plan(self,tick,execution):
        self._time(tick)
        start=perf_counter_ns()
        if execution=='batch':
            from .receptor_batch import ReceptorBatch
            self.group=ReceptorBatch(self.cells,self.dark,self.vision.sites,self.origin+tick)
        elif execution not in ('reference','auto'):
            raise ValueError('unknown molecular executor')
        return dict(execution='batch' if self.group else 'reference',requested=execution,
                    workers=self.group.workers if self.group else 1,
                    bind_ns=perf_counter_ns()-start)

    def _time(self,tick):
        if self.group is None:
            return super()._time(tick)
        if not self.group.clean or self.group.tick!=self.origin+tick:
            raise ValueError('receptor and graph clocks disagree')

    def _reference(self,cells,dark):
        if self.group is not None and cells is self.cells:
            return self.group.v
        return super()._reference(cells,dark)

    def _step_cells(self,t,light,g):
        sample=self.sample_density and self.first_synaptic is None and np.any(self.point_density)
        if sample:
            cells=self.cells if self.group is None else self.group.owners
            old={int(i):list(map(float,cells[int(i)].state)) for i in np.flatnonzero(self.point_density)}
        if self.group is None:
            super()._step_cells(t,light,g)
        else:
            counts=self.group.step(self.origin+t,light,g,self.reversal,self.proposals,feedback=self.point_density)
            self.counts.append(counts)
        if sample:
            self.first_synaptic=[dict(tick=t,position=i,state=before,after=list(map(float,cells[i].state)),
                    opened=int(self.last[i][1] if self.group is None else self.group.opened[i]),
                    tonic=[float(g[i]),self.reversal],density=float(self.point_density[i]))
                    for i,before in old.items()]

    def advance(self,t,light,v):
        start=perf_counter_ns()
        if self.group is None:
            super().advance(t,light,v)
        else:
            # Same L2 sample, phototransduction, voltage installation and
            # channel update. Sparse diagnostic marks were recorded in step.
            ReturnEye.advance(self,t,light,v)
        self.elapsed_ns+=perf_counter_ns()-start

    def class_count(self):
        if self.group is not None:
            return int(self.group.sizes.sum())
        return sum(cell.n for cell in self.cells)

    def checkpoint(self,tick):
        if self.group is not None:
            self.group.export()
        return super().checkpoint(tick)

    def restore(self,tick,saved,v):
        grouped=self.group is not None
        super().restore(tick,saved,v)
        if grouped:
            self.close()
            self.plan(tick,'batch')

    def close(self):
        if self.group is not None:
            self.group.close()
            self.group=None


def prepare_cabin(xml,args,*,throttle_contact=True,on_settle=None):
    return prepare_passive_pitch_start(xml,MANIFEST,args.tilt,spring_reference_rad=0.,
                   right_knee_model='mirrored_muscles',muscle_step='held',
                   t1_passive=getattr(args,'t1_passive','source'),on_settle=on_settle,
                   throttle_balance=getattr(args,'throttle_balance','single'),
                   throttle_contact=throttle_contact)


def setup(args):
    if args.occluded or args.on_path!='relay':
        raise ValueError('continuous molecular optics requires its bilateral relay profile')
    observations=json.loads(args.excitation.read_text()) if args.excitation else ()
    decoder=resolve_transfer(args.motor_transfer,observations)
    if decoder is None:
        raise ValueError('choose a muscle excitation bound or identified transfer')
    knee=None
    if args.knee_input is not None:
        knee=RightKneeInput(**json.loads(args.knee_input.read_text()))
    arm,mode=args.condition.split('-',1)
    if arm not in ('sham','warm','scheduled'):
        raise ValueError('unknown thermal input')
    root=args.inputs
    root.mkdir(exist_ok=True,parents=True)
    a,_,paths,_=(staged if args.reuse else published)(root)
    xml=root/'flymimic/assets/models'/XML if args.reuse else source_body(root)
    spec,labels,lock=chemistry(a,root)
    units,_=assign(a,root,spec,labels,lock,mode)
    key,_,reference=next(traces())
    if key!='on':
        raise ValueError('unexpected relay recording')
    offsets={family:x[0]-REST for family,x in reference.items()}
    retina=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    camera=ContinuousCamera(root,retina,lens_centres(axis_field='ucl_rot'),aperture_deg=APERTURE_DEG,
                            white=FLUX,sites=MICROVILLI,seed=SEED)
    top=Topology(a,paths,camera,labels,apl_map=args.apl_map,on_path='relay',l2_return_to=camera.keys,
                 relay_offsets_mv=offsets,vertical='bilateral')
    init={b:new_cell([SEED,b]).checkpoint() for b in camera.keys}
    eye=TimedEye(camera,init,FLUX,resting_mv=LI_V,reversal_mv=E_SYN,share=1.)
    del init
    eye.reset_record()
    profile=getattr(args,'retinal_current',None)
    if profile=='slope':
        eye.retinal_profile=SLOPE_PROFILE
    elif profile is not None:
        raise ValueError('unknown molecular input')
    keep=sorted(set(decoder.bodies)|set(PPL)|{RIGHT_KNEE_AFFERENT_BODY})
    local=None
    if getattr(args,'artificial_gamma1',None) is not None:
        from .live_gamma1 import LocalGamma
        local=LocalGamma(a,top)
        keep=sorted(set(keep)|set(local.spec['targets'])|set(local.spec['teachers']))
    circuit=LivePoint(top,units,[a.lookup[b] for b in keep],retina=eye,local=local)
    thermal=AristaTonicProbe(a.ids,allocation='per_arista')
    pilot=ForelegPilot(circuit,a.ids,None,thermal=thermal,scope='nerve',right_knee=knee,
                       drive=args.motor_transfer,observations=observations)
    # Report the actual afferent and chemical support. This diagnostic
    # does not enter the checkpoint or the physical control loop.
    from .internal_heat import coverage
    pilot.thermal_scope=coverage(a,circuit.units,thermal,topology=top)
    body=prepare_cabin(xml,args)
    rig=EmbodiedFlight(PitchBench(math.radians(args.tilt)),body,pilot,(5.,3.),
                       eye_origin='eye_mass',facet_sensor=camera)
    context=dict(graph=GRAPH_ID,pairs=int(len(a.weights)),size=len(a.ids),graded=top.owned,
        condition=args.condition,heat=[PARENT_S,BASE,WARM],tilt_deg=args.tilt,dt_s=DT_S,
        vision=camera.identity,retina=eye.identity,seed_rule='base-and-body-v1',
        circuit=circuit.identity,plant=rig.plant.snapshot()['schema'],body=body.model_identity,
        eye_ticks=rig.eye_ticks,vehicle_ticks=rig.neural_ticks,induction=False,spatial_apl=circuit.feedback is not None,
        muscle=json.loads(json.dumps(decoder.binding)),held=True,unassigned=[b for b in decoder.bodies
              if b not in decoder.channels],knee_hypothesis=asdict(knee) if knee else None,
        load_receptors=False,physiology_validated=False)
    if getattr(args,'throttle_balance','single')!='single':
        context['throttle_balance']=args.throttle_balance
    if body.t1_spring is not None:
        context['t1_spring']=list(body.t1_spring.binding)
        if args.t1_passive=='published-continuous':
            context['t1_mount']='rest-before-free-relaxation-v1'
    if circuit.feedback is not None:
        from .apl_cable import MAPPING
        context['apl']=dict(projection_sha256=MAPPING,profile='early-local-apl-v1',
                 ids=top.ids[circuit.feedback.indices].tolist(),pairs=len(top.apl[0].edge_id),
                 contacts=len(top.apl[0].source_row))
    if local is not None:
        # Only the rule, membership and clock are immutable. Induction is
        # the current invocation's input and may switch across a restore.
        del context['induction']
        context['local']=local.spec
    if knee is not None:
        from .cockpit import KNEE_OPENING
        context['knee_observer']=KNEE_OPENING
    if eye.retinal_profile is not None:
        context['retinal_current']=list(eye.retinal_profile)
    return rig,context,arm


def resume(rig,context,path):
    state=read(path,context)
    t=state.body.tick
    packet=state.eyes.photon_packet
    if (state.neural_start_tick!=0 or t!=state.pilot.tick or t!=state.pilot.circuit.tick
          or t%rig.neural_ticks or state.eyes.tick!=max(0,(t-1)//rig.eye_ticks*rig.eye_ticks)
          or packet is None or packet.identity!=context['vision'] or packet.start!=state.eyes.tick
          or len(packet.rows)!=rig.eye_ticks or any(r.tick!=packet.start+i for i,r in enumerate(packet.rows))):
        raise ValueError('inconsistent saved exposure or absolute tick')
    rig.restore(state)

def apply_mark_probe(circuit,policy):
    """Intervene on m at a restored boundary. Never change release in flight."""
    if policy not in ('keep','erase') or circuit.local is None or not circuit.valid:
        raise ValueError('expected a restored local contact state')
    owner=circuit.local
    before=owner.summary()
    from .recall_release import expression_probe
    sensitivity=expression_probe(owner.state,owner.group,owner.params,owner.coeff,circuit.tick)
    if policy=='erase':
        owner.state[:,2].fill(0.)
    return dict(operation=policy,at_tick=circuit.tick,before=before,expression=sensitivity,
                changed_marks=before['positive_marks'] if policy=='erase' else 0)


def body_sample(row):
    """Post-step readouts. The pilot sees a new opening on the next step only."""
    front,rear=(sum(face) for face in row.pitch_contact_normal_force_model_units)
    return (row.tick,row.right_knee_opening_rad,row.controls.pitch,row.controls.throttle,
            front,rear,row.left_knee_opening_rad)


def body_trace(samples):
    # Retain the six-column layout of the published passive trajectory.
    values=np.asarray(samples,dtype=np.float64)
    return dict(body=values[:,:-1],left_opening_rad=values[:,-1])


def run(args):
    start=perf_counter_ns()
    probe=getattr(args,'probe_gamma1_mark',None)
    planned=getattr(args,'exposure_plan',None)
    fork=getattr(args,'fork_sham',False)
    arm,mode=args.condition.split('-',1)
    if ((arm=='scheduled')!=(planned is not None) or
            fork and (planned is None or args.restore is None)):
        raise ValueError('scheduled input needs a plan, and a sham fork requires an explicit parent')
    if probe is not None and (args.restore is None or args.artificial_gamma1!='inference'
            or arm not in ('sham','scheduled') or getattr(args,'induction_until',None) is not None):
        raise ValueError('use an inference restore with no new induction or heating for the mark control')
    exposure=None
    if planned is not None:
        from .molecular_exposure import load_exposure
        if (getattr(args,'artificial_gamma1',None) not in ('inference','induction')
                or getattr(args,'induction_until',None) is not None):
            raise ValueError('the exposure plan owns the induction window of the gamma1 profile')
        exposure=load_exposure(planned,round(PitchBench.dt/DT_S))
    rig,context,arm=setup(args)
    if exposure is not None:
        if rig.neural_ticks!=exposure.stride:
            raise ValueError('incompatible exposure clock')
        # A new branch may inherit one ordinary sham parent. No fallback
        # to another condition, mount, graph, clock or historical schedule.
        if fork:
            resume(rig,dict(context,condition='sham-'+mode),args.restore)
        context['heat']=dict(plan=exposure.program,ambient_c=BASE,warm_c=WARM,
                             transfer='instantaneous-tonic-diagnostic')
    if args.restore is not None and not fork:
        resume(rig,context,args.restore)
    c=rig.pilot.circuit
    eye=c.retina
    induction=getattr(args,'artificial_gamma1',None)=='induction'
    first=c.tick
    if exposure is not None:
        exposure.check_entry(first,args.artificial_gamma1,probe,fork)
    until=getattr(args,'induction_until',None)
    if until is not None and (not induction or until<0 or until%rig.neural_ticks):
        raise ValueError('induction ends at an absolute vehicle boundary in induction mode')
    if (not first<args.end or args.end%rig.neural_ticks or
            args.cut is not None and (not first<args.cut<args.end or args.cut%rig.neural_ticks)):
        raise ValueError('end and cut must advance to a physical step boundary')
    args.output.mkdir(exist_ok=True,parents=True)
    for name in ('end.npz','checkpoint.npz','session.json'):
        if (args.output/name).exists():
            raise FileExistsError('supply a fresh output directory')
    # Run the intervention only after all biological state, clocks,
    # delayed messages and random streams have passed normal restore.
    mark_control=apply_mark_probe(c,probe) if probe is not None else None
    detailed=args.receptor_trace
    window=min(args.end-first,rig.eye_ticks)
    # The dense receptor recording, if requested, coexists with its
    # contiguous write buffer for at most one exposure.
    record_density=detailed and c.retinal_profile is not None
    eye.sample_density=record_density
    reserve=window*len(eye.rows)*np.dtype(np.int64).itemsize*((4 if detailed else 1)+2*record_density)
    from .eye_plan import EyePlan
    first_stop=min(args.end,(first//rig.eye_ticks+1)*rig.eye_ticks,
                   args.end if args.cut is None else args.cut)
    if until is not None and first<until<first_stop:
        first_stop=until
    if exposure is not None:
        first_stop=exposure.interval_end(first,first_stop)
    selection=EyePlan(eye,args.inputs,args.end-first,first_stop-first,reserve,args.retinal_execution)
    executor=eye.plan(first,selection.mode)
    executor['policy']=selection.details
    c.plan_delivery(args.end,folder=args.inputs,reserve=reserve,record_ticks=window)
    body=[]
    vehicle=[]
    receptor=[]
    density=[]
    stream=[]
    total_spikes=photons=dark=0
    report=dict(context=context,eye_execution=executor,start=first,induction=induction,
                local_start=c.local.summary() if c.local is not None else None,monitor_ids=c.topology.ids[c.monitor].tolist(),
                motor_projection=rig.pilot.decoder.coverage,thermal_projection=rig.pilot.thermal_scope,
                motor_ids=list(rig.pilot.decoder.bodies),receptor_ids=c.topology.ids[eye.rows].tolist(),
                full_receptor_trace=detailed,segments=stream,
                openings=dict(right='body[:,1]',left='left_opening_rad',
                              time='post-step body[:,0]',unit='rad',landmarks='femur/tibia/tarsus1'),
                body_fields=['tick','opening_rad','pitch','throttle','front','rear'],
                vehicle_fields=['step','applied_pitch','pitch_rad','velocity','temperature_c'],
                setup_ns=perf_counter_ns()-start)
    if mark_control is not None:
        report['mark_control']=mark_control
    if until is not None:
        report['induction_until']=until
        report['induction']=induction and first<until
    thermal_tick=round(PARENT_S/DT_S)
    if exposure is not None:
        report['induction']=exposure.writing(first)
        report['fork_sham']=fork
        report['vehicle_fields'].extend(('held_pitch_rad','heater_on','induction'))
        if first>=exposure.stop:
            report['passive_ticks_since_window']=first-exposure.stop
    elif thermal_tick%rig.neural_ticks:
        raise ValueError('thermal onset inside physical step')
    def record(row):
        if row.tick!=c.tick or rig.pilot._vision_inputs is not rig.eyes.photon_packet:
            raise ValueError('wrong sensory packet or body clock')
        body.append(body_sample(row))
        if detailed:
            receptor.append(c.v[eye.rows])
            if record_density:density.append(eye.point_density)
    step_ns=write_ns=0
    while c.tick<args.end:
        t=c.tick
        stop=min(args.end, (t//rig.eye_ticks+1)*rig.eye_ticks)
        if args.cut is not None and t<args.cut<stop:
            stop=args.cut
        if until is not None and t<until<stop:
            stop=until
        if exposure is not None:
            stop=exposure.interval_end(t,stop)
            writing=exposure.writing(t)
        else:
            writing=induction and (until is None or t<until)
        start_step=perf_counter_ns()
        eye_begin=eye.elapsed_ns
        for _ in range((stop-t)//rig.neural_ticks):
            if exposure is None:
                temp=WARM if arm=='warm' and c.tick>=thermal_tick else BASE
                apparatus=()
            else:
                hot=exposure.heater(c.tick,rig.plant)
                # This tuple is recorded by the apparatus only. The pilot
                # receives the peripheral temperature and induction flag.
                apparatus=(rig.plant.pitch_rad,hot,writing)
                temp=WARM if hot else BASE
            previous=rig.cockpit.observe().controls.pitch
            craft,last=rig.advance(induction=writing,temperature_c=temp,observe_body_step=record)
            if craft.applied[1]!=previous or c.tick!=last.tick:
                raise ArithmeticError('open-loop control or stale physics')
            vehicle.append((craft.tick,previous,rig.plant.pitch_rad,rig.plant.velocity,temp,*apparatus))
        elapsed=perf_counter_ns()-start_step
        step_ns+=elapsed
        if c.tick!=stop or len(body)!=stop-t or len(eye.counts)!=stop-t or len(c.volts)!=stop-t:
            raise ValueError('missing observations')
        before=perf_counter_ns()
        target=args.output/f'ticks-{t}-{stop}.npz'
        trace=dict(events=np.asarray(c.journal,np.int64).reshape(-1,2),
                   volts=np.asarray(c.volts),vehicle=np.asarray(vehicle),**body_trace(body))
        if not all(np.isfinite(a).all() for a in trace.values()):
            raise ArithmeticError('invalid physical or neural observation')
        if detailed:
            trace.update(receptor=np.asarray(receptor),photons=np.asarray(eye.counts))
        n_photons=sum(int(a.sum()) for a in eye.counts)
        photons+=n_photons
        dark+=len(eye.proposals)
        total_spikes+=len(c.journal)
        if record_density:
            trace['retinal_density_uA_cm2']=np.asarray(density)
        tmp=target.with_suffix('.part')
        with tmp.open('wb') as f:
            np.savez_compressed(f,**trace)
        tmp.replace(target)
        del trace
        stream.append(dict(start=t,end=stop,path=target.name,photons=n_photons,
                           dark_proposals=len(eye.proposals),spikes=len(c.journal),
                           classes=eye.class_count(),step_ns=elapsed,
                           retina_ns=eye.elapsed_ns-eye_begin))
        if c.local is not None:
            stream[-1].update(local=c.local.summary(),induction=writing)
        if c.feedback is not None:
            stream[-1]['apl_pending']=[int(np.count_nonzero(group[2])) for group in c.feedback.state]
        if selection.pending:
            mode=selection.observed(stream[-1]['retina_ns'])
            if mode!=executor['execution']:
                executor['switch']=dict(tick=stop,**eye.plan(stop,mode))
        c.journal.clear()
        c.volts.clear()
        body.clear()
        vehicle.clear()
        receptor.clear()
        density.clear()
        eye.reset_record()
        if stop==args.cut or stop==args.end:
            save(args.output/('end.npz' if stop==args.end else 'checkpoint.npz'),
                 context,rig.checkpoint())
        write_ns+=perf_counter_ns()-before
        print('OPTICAL_SEGMENT',json.dumps(stream[-1],allow_nan=False),flush=True)
    if record_density:
        report["first_synaptic"]=eye.first_synaptic
    eye.close()
    report.update(end=c.tick,photons=photons,dark_proposals=dark,spikes=total_spikes,
                  delivery=c.delivery.report(),step_ns=step_ns,retina_ns=eye.elapsed_ns,
                  trace_and_save_ns=write_ns,total_ns=perf_counter_ns()-start,
                  peak_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    (args.output/'session.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    print('OPTICAL_END',json.dumps({k:report[k] for k in ('end','photons','spikes','dark_proposals',
          'step_ns','retina_ns','total_ns','peak_rss_kib','trace_and_save_ns')}),flush=True)
