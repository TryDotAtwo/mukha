"""First optical feedback on the physical pitch rig using molecular receptors."""
from pathlib import Path
from time import perf_counter
import json
import resource
import math
import numpy as np
from reference.absorbed_light_assay import FLUX,SEED,MICROVILLI
from reference.dark_conductance import LI_V,E_SYN
from .retinal_vertical import GRAPH_ID,published
from .flight_vision import FlightVision,_RGB_COEFFICIENTS
from .live_signed_point import Topology,LivePoint
from .point_frontier import chemistry
from .pitch_response import assign
from .molecular_ray import first
from .relay_operating import traces
from .relay_live import readings
from .thermal_escape_replay import DT_MS,REST
from .field_molecular import PackedEye,new_cell
from .live_thermal_bench import body,source_body,PitchBench,SPRING_REFERENCES_RAD,EmbodiedFlight
from .resident_pilot import ResidentPilot,MOTOR_BODIES


class RecordingEye(PackedEye):
    def reset_record(self):
        self.counts=[]
        self.proposals=[]

    def advance(self,t,light,v):
        super().advance(t,light,v)
        self.counts.append(np.fromiter((len(row[0]) for row in self.last),np.int64,len(self.last)))
        self.proposals.extend((t,j,*q[:-1]) for j,c in enumerate(self.cells) for q in c.last_dark)


class MarkedEye(RecordingEye):
    """Consume only ordered receptor absorptions in the normal pre-release phase."""
    reads_photons=True
    point_density=None
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if (tuple(map(int,self.vision.body_ids[self.positions]))!=self.vision.keys or
                self.white!=self.vision.white or any(c.sites!=self.vision.sites for c in self.cells)):
            raise ValueError('molecular map and photon camera disagree')

    def packet(self,eyes):
        from .continuous_photons import Packet
        p=eyes.photon_packet
        if (not isinstance(p,Packet) or eyes.facet_id!=self.vision.identity or
                p.identity!=self.vision.identity or eyes.facet_rgb is not None):
            raise ValueError('expected the bound optical packet alone')
        return p

    def check(self,tick,drive,light):
        self._time(tick)
        if (light is None or len(light)!=len(drive) or drive[:,self.rows].any() or
                any(row.tick!=tick+i for i,row in enumerate(light))):
            raise ValueError('wrong exposure clock or duplicate point drive')

    def _step_cells(self,t,light,g):
        events=dict(light.events)
        if (len(events)!=len(light.events) or any(type(j) is not int or not 0<=j<len(g) for j in events)):
            raise ValueError('invalid receptor index')
        self.last=tuple(c.advance(self.origin+t,None,tonic=(float(gi),self.reversal),
                        feedback=0. if self.point_density is None else float(self.point_density[j]),
                        observed=events.get(j,())) for j,(c,gi) in enumerate(zip(self.cells,g,strict=True)))


def census(scores,arrays):
    """Pair the two poses on the same proposal process. Never feed regions into the pilot."""
    labels=['cabin','window','instruments','attitude']
    n=len(labels)
    table=[]
    for m,p in zip(scores['minus'],scores['plus'],strict=True):
        start,c,threshold,region,keep,w=m
        t,d,h,other,take,y=p
        if start!=t or not np.array_equal(c,d) or not np.array_equal(threshold,h):
            raise ValueError('unpaired rays')
        key=n*region+other
        def bins(weight):
            z=np.bincount(key,weights=weight,minlength=n*n).reshape(n,n)
            return (z.astype(np.int64) if weight.dtype.kind=='b' else z).tolist()
        table.append(dict(tick=start,proposed=bins(np.ones(len(key),bool)),
            common=bins(keep&take),minus_only=bins(keep&~take),plus_only=bins(take&~keep),
            expected_net_given_rays=bins(y-w),expected_changes_given_rays=bins(abs(y-w))))
        print('RAYS',start,'minus / plus',int(keep.sum()),int(take.sum()),
              'changed',int((keep!=take).sum()),'by source',bins(keep!=take),
              'signed expectation',bins(y-w),flush=True)
    for arm in ('minus','plus'):
        accepted=np.stack([np.bincount(c[keep],minlength=len(arrays['body_ids']))
                           for _,c,_,_,keep,_ in scores[arm]])
        recorded=arrays[arm+'_photons']
        if not np.array_equal(accepted,recorded.reshape(len(accepted),-1,len(arrays['body_ids'])).sum(axis=1)):
            raise AssertionError('missing or extra molecular absorptions')
    return dict(row_minus_column_plus=labels,frames=table,paired_proposals=True,per_body_counts_agree=True)


def run(*,registered=False,continuous=False):
    registered=registered or continuous
    out,root=Path('vertical'),Path('resources')
    out.mkdir(exist_ok=True)
    root.mkdir(exist_ok=True)
    parent=json.loads(Path('parent/intrinsic-full/response.json').read_text())
    key,_,tr=next(traces())
    if key!='on':raise ValueError('reference')
    offset={f:x[0]-REST for f,x in tr.items()}
    a,_,paths,_=published(root)
    spec,labels,lock=chemistry(a,root)
    units,_=assign(a,root,spec,labels,lock,'no_current')
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    if (GRAPH_ID,vision.identity)!=(parent['graph'],parent['vision']):raise ValueError('wrong graph')
    facet_config={}
    if registered:
        from .column_camera import ColumnCamera
        from .lens_positions import lens_centres
        from .eye_geometry import APERTURE_DEG
        assets=lens_centres(axis_field='ucl_rot')
        lens,stats=assets
        print('REGISTERED',stats,flush=True)
        if continuous:
            from .continuous_photons import ContinuousCamera
            vision=ContinuousCamera(root,vision,assets,aperture_deg=APERTURE_DEG,
                                    white=FLUX,sites=MICROVILLI,seed=SEED,score=True)
        else:
            standard=ColumnCamera.from_files(root,aperture_deg=APERTURE_DEG,assets=assets)
            h,w,n=vision.image_shape
            vision=ColumnCamera.from_files(root,aperture_deg=APERTURE_DEG,shape=(2*h,2*w,n),assets=assets)
        facet_config=dict(eye_origin='eye_mass',facet_sensor=vision)
    cells=sorted(map(int,vision.body_ids[vision.registered_mask()]))
    graph=Topology(a,paths,vision,labels,on_path='relay',l2_return_to=cells,relay_offsets_mv=offset,
                   vertical='bilateral' if registered else 'historical')
    base={x:new_cell(SEED if x==parent['aperture'] else [SEED,x]).checkpoint() for x in cells}
    xml=source_body(root)
    eye=(MarkedEye if continuous else RecordingEye)(vision,base,FLUX,resting_mv=LI_V,reversal_mv=E_SYN,share=1.)
    del base
    groups=readings(a,np.array([a.kind[int(x)] for x in a.ids]))
    groups['R']=eye.rows
    if registered:
        from .bilateral_vertical import POLARITY
        family=np.array([a.kind[int(b)] or '' for b in a.ids])
        for k in POLARITY:groups[k]=np.flatnonzero(family==k)
    monitor=np.unique(np.concatenate(tuple(groups.values())))
    circuit=LivePoint(graph,units,monitor,retina=eye)
    try:
        ResidentPilot(circuit,a.ids,vision)
    except ValueError as e:
        if 'molecular optics' not in str(e):raise
    else:raise AssertionError('voltage and molecular optics both accepted')
    pilot=ResidentPilot(circuit,a.ids,None)
    initial=pilot.checkpoint()
    angles=sorted(SPRING_REFERENCES_RAD)
    if len(angles)!=2 or angles[0]!=-angles[1]:raise ValueError('paired pitch conditions')
    result=dict(graph=GRAPH_ID,model=circuit.identity,chemistry=lock,vision=vision.identity,
        nodes=len(a.ids),pairs=len(a.weights),graded_pairs=graph.owned,l2_returns=len(graph.l2_return[1]),
        registered=len(cells),microvilli_per_body=MICROVILLI,dt_ms=DT_MS,white_rate_s=FLUX,
        induction=0,spatial_apl=False,duplicate_projector_rejected=True,
        motor_ids=list(MOTOR_BODIES),spring_reference_rad=0.,angles_deg=angles,
        arms={},effects={},biological_acceptance=False,training=False)
    arrays=dict(body_ids=np.array(cells),monitor_ids=a.ids[monitor],angles_deg=np.array(angles))
    if registered:
        watched=np.unique(np.concatenate([groups[k] for k in (*POLARITY,'R')]))
        arrays.update(record_ids=a.ids[watched],record_types=family[watched].astype(str))
        result.update(lens_match=stats,quadrature_shape=None if continuous else vision.preview.image_shape,
                      fwhm_deg=APERTURE_DEG,optical_unit='registered column, individual origin unresolved',
                      graded_profile=graph.vertical)
    scores={s:[] for s in ('minus','plus')}
    if continuous:
        result.update(optics='continuous Gaussian on sphere, Poisson thinning',proposal_rng='Philox',
                      seed=SEED,rgb_weights=_RGB_COEFFICIENTS,held_exposure=True)
    light_key='expected_given_rays' if continuous else 'rates'
    volts=[]
    clocks=[]
    for angle,name in zip(angles,('minus','plus'),strict=True):
        if volts:pilot.restore(initial)
        eye.reset_record()
        bench=PitchBench(math.radians(angle))
        sim=EmbodiedFlight(bench,body(xml,angle),pilot,(5.,3.),**facet_config)
        coarse=[];collapsed=[];common=[]
        print('CABIN_START',name,angle,sim.neural_ticks,sim.eye_ticks,flush=True)
        pictures=[];rates=[];posture=[];vehicle=[];motor=[]
        def capture(plant,cockpit,eyes):
            pictures.append(np.stack((eyes.left_rgb,eyes.right_rgb)))
            if continuous:
                scores[name].append(vision.last)
                _,c,_,_,_,value=vision.last
                rates.append(np.bincount(c,weights=value,minlength=len(cells)))
            else:
                rates.append(eye.rates(eyes))
            if registered and not continuous:
                from .diagnostic import rotation
                args=(sim.optics,sim.camera_poses(cockpit.observe()),plant.state(),
                      rotation(plant.state().quaternion),sim.target_xy)
                for out_rates,collapse in ((coarse,False),(collapsed,True)):
                    rgb=standard.capture(*args,collapse=collapse)
                    out_rates.append(FLUX*(rgb[eye.positions] @ _RGB_COEFFICIENTS))
                common.append(FLUX*standard.preview.sample_relative(eyes)[eye.positions])
        def observe(row):
            # Contact sensing forces per-tick observation on this physical rig.
            if row.tick:
                if (row.tick!=circuit.tick or pilot._drive.any() or len(pilot.last_trace['spikes'])!=1
                        or (pilot._vision_inputs is not sim.eyes.photon_packet if continuous
                            else not np.array_equal(pilot._vision_inputs,rates[-1]))):
                    raise AssertionError('exposure, clock or non-optical drive')
                motor.append(pilot.last_trace['spikes'][0])
            posture.append((row.tick,row.right_knee_opening_rad,row.stick_rad[1],row.controls.pitch,*pilot.activation))
        observe(sim.cockpit.observe())
        start=perf_counter()
        # The initial frame plus the first image returned after physical motion.
        for _ in range(2*sim.eye_ticks//sim.neural_ticks):
            previous=posture[-1][3]
            craft,last=sim.advance(induction=False,capture=capture,observe_body_step=observe)
            if craft.applied[1]!=previous or last.tick!=circuit.tick:
                raise AssertionError('physical command or clock')
            vehicle.append((craft.tick,craft.applied[1],bench.pitch_rad,bench.velocity))
        wall=perf_counter()-start
        ev,v=circuit.evidence()
        volts.append(v)
        clocks.append(eye.proposals)
        if len(pictures)!=2 or len(v)!=2*sim.eye_ticks:raise AssertionError('missing frame')
        result.update(eye_ticks=sim.eye_ticks,vehicle_ticks=sim.neural_ticks,ticks=circuit.tick)
        data=dict(eyes=np.asarray(pictures),photons=np.asarray(eye.counts),
                  posture=np.asarray(posture),vehicle=np.asarray(vehicle),events=ev,motor=np.asarray(motor))
        data[light_key]=np.asarray(rates)
        if registered:
            data['voltage']=v[:,np.searchsorted(monitor,watched)]
            if not continuous:
                data.update(coarse=np.asarray(coarse),collapsed=np.asarray(collapsed),common=np.asarray(common))
        if not all(np.isfinite(y).all() for y in data.values()):raise ArithmeticError('invalid evidence')
        if not data['photons'].sum():raise AssertionError('dark cockpit')
        arrays.update({name+'_'+k:y for k,y in data.items()})
        item=result['arms'][name]=dict(ticks=circuit.tick,events=len(ev),photons=int(data['photons'].sum()),
            lit=int(np.count_nonzero(data['photons'].sum(axis=0))),spontaneous_proposals=len(eye.proposals),
            motor_spikes_by_cell=data['motor'].sum(axis=0).tolist(),
            peak_activation=np.max(data['posture'][:,4:],axis=0).tolist(),
            max_abs_applied_pitch=float(np.max(np.abs(data['vehicle'][:,1]))),
            stick_start_end_rad=data['posture'][[0,-1],2].tolist(),advance_wall_s=wall)
        print('CABIN_ARM',name,item,flush=True)
    if clocks[0]!=clocks[1]:raise AssertionError('different spontaneous proposal clocks')
    for feature in (light_key,'eyes','photons'):
        x,y=(arrays[arm+'_'+feature] for arm in ('minus','plus'))
        result['changed_'+feature]=int(np.count_nonzero(x!=y))
        if np.array_equal(x,y):raise AssertionError('no optical contrast '+feature)
    print('CABIN_DIFFER',result['changed_'+light_key],result['changed_eyes'],result['changed_photons'])
    if continuous:
        result['census']=census(scores,arrays)
    elif registered:
        def contrast(k):return arrays['plus_'+k]-arrays['minus_'+k]
        result['optical_control']={}
        a0=contrast('rates')
        norm=np.linalg.norm(a0)
        for k in ('coarse','collapsed','common'):
            b0=contrast(k)
            item=result['optical_control'][k]=dict(relative_change=float(np.linalg.norm(a0-b0)/norm),
                    cosine=float(np.sum(a0*b0)/(norm*np.linalg.norm(b0))))
        result['optical_control']['coincident_max_error_per_s']=max(float(np.max(abs(
            arrays[s+'_common']-arrays[s+'_collapsed']))) for s in ('plus','minus'))
        print('OPTICAL_CONTROL',result['optical_control'])
    for label,idx in groups.items():
        cols=np.searchsorted(monitor,idx)
        dv=volts[1][:,cols]-volts[0][:,cols]
        ti,j=np.unravel_index(np.argmax(np.abs(dv)),dv.shape)
        y=np.stack([dv.min(axis=1),dv.max(axis=1),np.linalg.norm(dv,axis=1)],axis=1)
        arrays['delta_'+label]=y
        item=result['effects'][label]=dict(n=len(idx),first=first(y[:,2]),min_mV=float(dv.min()),
            max_mV=float(dv.max()),peak_tick=int(ti) if dv[ti,j] else None,
            peak_id=int(a.ids[idx[j]]) if dv[ti,j] else None)
        if item['first'] is not None or label=='motor':print('CABIN_SIGNAL',label,item)
    result['max_rss_kib']=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    np.savez_compressed(out/'cockpit.npz',**arrays)
    (out/'cockpit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if continuous and not any(x['events'] for x in result['arms'].values()):
        from .vertical_channel import compare
        compare(out,result,a,graph,units,cells,arrays['record_ids'],arrays['record_types'],
                {k:arrays[k+'_voltage'] for k in result['arms']})


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--registered-columns',action='store_true')
    cli.add_argument('--continuous-photons',action='store_true')
    args=cli.parse_args()
    run(registered=args.registered_columns,continuous=args.continuous_photons)
