"""Isolate camera origin and acceptance angle on saved passive poses."""
import json
import math
from pathlib import Path
import numpy as np
from .retinal_vertical import GRAPH_ID,published
from .live_thermal_bench import source_body,body,PitchBench,EmbodiedFlight
from .passive_pitch_contact_check import _SilentPilot
from .flight_vision import FlightVision
from .lens_positions import lens_centres


# Stavenga 2003, Fig. 10d, Drosophila R1-6. Model optics, no voltage fit.
APERTURE_DEG=4.2


def compare(base,current,seconds):
    d=base[1]-base[0]
    q=current[1]-current[0]
    a=float(np.linalg.norm(d))
    b=float(np.linalg.norm(q))
    if not min(a,b):raise ValueError('unresolved pose contrast')
    return dict(contrast_l2=b,norm_ratio=b/a,cosine=float(np.sum(d*q)/(a*b)),
                opposed_fraction_of_old_energy=float((d[d*q<0]**2).sum()/(d*d).sum()),
                change_relative_to_pose=float(np.linalg.norm(d-q)/a),
                first_exposure_poisson_distance_sq=float(seconds*np.sum(
                    (np.sqrt(current[1,0])-np.sqrt(current[0,0]))**2)))


def run():
    root,out=Path('resources'),Path('vertical')
    root.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    old=Path('parent/cockpit-molecular')
    parent=json.loads((old/'cockpit.json').read_text())
    with np.load(old/'cockpit.npz',allow_pickle=False) as z: ref=dict(z)
    if any(np.any(ref[a+'_posture'][:,4:]) for a in ('minus','plus')):
        raise ValueError('silent physical replay requires zero activation')
    a,_,paths,_=published(root)
    xml=source_body(root)
    views=[FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns',
                                   aperture_deg=x) for x in (None,APERTURE_DEG)]
    vision=views[0]
    active=vision.registered_mask()
    take=np.flatnonzero(active)
    take=take[np.argsort(vision.body_ids[take])]
    if (not np.array_equal(vision.body_ids[take],ref['body_ids']) or parent['vision']!=vision.identity
            or parent['graph']!=GRAPH_ID or views[1].identity==vision.identity):
        raise ValueError('different projection, graph or receptor map')
    data=dict(body_ids=ref['body_ids'],angles_deg=ref['angles_deg'])
    samples={k:[] for k in ('body_ray','body_aperture','eye_mass_ray','eye_mass_aperture')}
    results=dict(graph=GRAPH_ID,vision=vision.identity,finite=views[1].identity,
                 fwhm_deg=APERTURE_DEG,arms={},contrasts={},biological_acceptance=False)
    for angle,arm in zip(parent['angles_deg'],('minus','plus'),strict=True):
        info=results['arms'][arm]={}
        old_mount=None
        for origin in ('body','eye_mass'):
            cabin=body(xml,angle)
            sim=EmbodiedFlight(PitchBench(math.radians(angle)),cabin,_SilentPilot(),(5.,3.),eye_origin=origin)
            if old_mount is None:
                old_mount=sim.optics.center
                first=sim.checkpoint()
            else:
                if not np.array_equal(old_mount,sim.optics.center):raise ValueError('panel moved')
                try:sim.restore(first)
                except ValueError as e:
                    if 'eye origin' not in str(e):raise
                else:raise AssertionError('wrong eye snapshot restored')
            d=cabin.render_data()
            geom=np.stack([d.geom(x+'Eye_geom').xpos for x in ('L','R')])
            com=np.stack([d.body(x+'Eye').xipos for x in ('L','R')])
            measured=np.stack([pose.position_mm for pose in sim.camera_poses(cabin.observe())])
            if origin=='eye_mass':
                info['origin_to_xipos_max_abs_mm']=float(np.max(np.abs(measured-com)))
                info['geom_to_xipos_max_abs_mm']=float(np.max(np.abs(geom-com)))
                info['geom_separation_mm']=float(np.linalg.norm(geom[0]-geom[1]))
            info[origin+'_separation_mm']=float(np.linalg.norm(measured[0]-measured[1]))
            pictures=[]
            rates=[[],[]]
            def capture(plant,cockpit,eyes):
                pictures.append(np.stack([eyes.left_rgb,eyes.right_rgb]))
                for i,v in enumerate(views):
                    rates[i].append(v.sample_relative(eyes)[take]*parent['white_rate_s'])
            for t in range(parent['ticks']//sim.neural_ticks):
                craft,last=sim.advance(capture=capture)
                if craft.applied[1]!=ref[arm+'_vehicle'][t,1]:raise ValueError('changed mechanics')
            if origin=='body':
                if (not np.array_equal(pictures,ref[arm+'_eyes']) or
                        not np.array_equal(rates[0],ref[arm+'_rates'])):
                    raise AssertionError('original sensor boundary not reproduced')
            else:data[arm+'_eyes']=np.asarray(pictures)
            for i,k in enumerate(('ray','aperture')):
                samples[origin+'_'+k].append(np.array(rates[i]))
        print('GEOMETRY',arm,info,flush=True)
    seconds=parent['eye_ticks']*parent['dt_ms']/1000
    for k,v in samples.items():
        data[k]=np.asarray(v)
        row=results['contrasts'][k]=compare(np.asarray(samples['body_ray']),data[k],seconds)
        print('CONTRAST',k,row,flush=True)
    results['reproduced_original']=True
    np.savez_compressed(out/'geometry.npz',**data)
    (out/'geometry.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
    from .point_frontier import chemistry
    from .vertical_coverage import projection
    _,labels,_=chemistry(a,root)
    _,results['projection']=projection(a,paths,labels)
    coords,stats=lens_centres()
    used=[a.receptors[int(j)] for j in ref['body_ids']]
    results.update(lens=stats,unique_receptors=sum(k in coords for k in used),
                   unique_columns=len(set(used)&set(coords)),registered_columns=len(set(used)))
    print('MICROCT',stats,results['unique_receptors'],len(used),results['unique_columns'],len(set(used)))
    (out/'geometry.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
