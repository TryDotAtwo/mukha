"""Does an external MaleCNS ray map rescue the VS sign and pitch response?

Read the same held images under the old adaptation convention. Change no
cell, synapse, camera, threshold, time window or motion-dependent gain.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .ct1_vs_transfer import (Receiver, FlightVision, ARMS, VS, GRAPH_ID, DT_MS, REST_MV,
    TOLERANCE, movies, evaluate, score)
from .resident_ort_pilot import AdaptedFlightVision
from .retinal_vertical import pitch_exposures


def require_registered(vision,rec):
    if not (np.array_equal(vision.body_ids,rec.retina) and
            np.array_equal(vision.indices,rec.legacy.indices)):
        raise ValueError('anatomical selection changed')
    if not np.allclose(np.array(rec.opt['camera_rotation'][0]),
                       np.array(rec.opt['camera_rotation'][1])):
        print('SEPARATE_CAMERA_FRAMES',rec.opt['camera_rotation'],flush=True)


def response(rec,vision,scenes,observed,arrays):
    require_registered(vision,rec)
    cases=('cut','local')
    report={}
    waves={}
    for d,drive in movies(vision,rec.opt).items():
        if np.any(drive[:,~vision._known]):
            raise ValueError('an unregistered column received grating drive')
        waves[d]=rec.project(drive,cases=cases)
        for key,item in waves[d].items():
            for label in ('v','events','t5_peak'):
                arrays[d+'_'+key+'_'+label]=item[label]
    n=round(1000/DT_MS)
    for k in cases:
        vs=np.array([waves[d][k]['v']-REST_MV for d in ('up','down')])
        if vs.shape!=(2,2*n) or not np.isfinite(vs).all():
            raise ValueError('two-period clock or non-finite VS')
        electrodes=vs[:,:n].mean(axis=1)
        target=observed['up_down_mv']['0_1000']
        e={d:waves[d][k]['events'] for d in ('up','down')}
        arms={d:waves[d][k]['t5_peak'] for d in ('up','down')}
        r=dict(up_down_mv=electrodes.tolist(),second_period_mv=vs[:,n:].mean(axis=1).tolist(),
               down_minus_up_mv=float(electrodes[1]-electrodes[0]),
               signs=bool(electrodes[0]<-TOLERANCE and electrodes[1]>TOLERANCE),
               vs_mae_mv=float(np.mean(abs(electrodes-target))),
               counts={d:dict(vs=int(np.sum(row[:,1]==VS)),lpi=int(np.sum(row[:,1]!=VS)),
                        first=row[0].tolist() if len(row) else None) for d,row in e.items()},
               second_period_dsi={kind:score(kind,rec.kinds==kind,arms) for kind in ('T5c','T5d')})
        report[k]=r
        print('RAY_GRATING',vision.ray_profile,k,json.dumps(r),flush=True)
    projector=AdaptedFlightVision(vision,scenes[0][0],
                baseline_scope=rec.opt['projector']['baseline_scope'],
                contrast_gain=rec.opt['projector']['contrast_gain'])
    fork=rec.opt['common_exposures']
    retinal={}
    pitch={k:[] for k in cases}
    boundary=[]
    for name,seq in zip(ARMS,scenes,strict=True):
        drive=np.array([projector.project(f)[1] for f in seq])
        if ((name=='zero' and np.any(drive)) or np.any(drive[:fork])
                or np.any(drive[:,~vision._known]) or not np.isfinite(drive).all()):
            raise ValueError('stationary reference, fork or mapping')
        retinal[name]=[int(np.sum(np.any(drive[:,mask]!=0,axis=0))) for mask in vision._masks]
        arrays[name+'_drive']=drive
        if name=='zero':
            # Rest is an exact fixed point for neutral adapted exposure.
            # The same zero trial was verified in the preceding pitch replay.
            for k in cases:
                pitch[k].append(np.full(len(drive)*rec.hold,REST_MV))
            continue
        for k,item in rec.project(drive,cases=cases).items():
            pitch[k].append(item['v'])
            if len(item['events']):
                boundary.append(dict(arm=name,condition=k,first=item['events'][0].tolist()))
            arrays[name+'_'+k+'_thresholds']=item['events']
    report['pitch_thresholds']=boundary
    report['changed_receptors_left_right']=retinal
    print('RAY_RETINA',vision.ray_profile,retinal,'BOUNDARY',boundary,flush=True)
    for k in cases:
        fields={}
        r=evaluate(rec.meta,pitch[k],fields)
        arrays.update({'pitch_'+k+'_'+field:v for field,v in fields.items()})
        report[k]['pitch']=r
        print('RAY_PITCH',vision.ray_profile,k,json.dumps(r),flush=True)
    return report


def run(root,folder,output):
    rec=Receiver(root,folder)
    calibration=json.loads((folder/'vs_calibration.json').read_text())
    previous=json.loads((folder/'vs_transfer.json').read_text())
    if (previous['graph']!=GRAPH_ID or previous['vs']!=VS or calibration['angles_deg']!=[90,270]):
        raise ValueError('incompatible VS reference')
    output.mkdir(exist_ok=True)
    scenes=pitch_exposures(rec.opt,rec.frames)
    profiles={}
    def register(profile):
        return FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile=profile)
    mapped=register('mcns')
    comparison='published_legacy' if mapped._known.all() else 'affine-supported'
    status=dict(graph=GRAPH_ID,vs=VS,reference=calibration['up_down_mv']['0_1000'],
                registration=mapped.metadata()['registration'],vision_identity=mapped.identity,
                camera_rotation=rec.opt['camera_rotation'],comparison=comparison,
                held_ticks=rec.hold,profiles=profiles,induction=False,motor=False)
    print('RAY_MAP',json.dumps({k:v for k,v in status.items() if k!='profiles'}),flush=True)
    for vision in ([mapped] if mapped._known.all() else [mapped,register(comparison)]):
        if not np.array_equal(vision._known,mapped._known):
            raise ValueError('different column support')
        arrays=dict(t5=rec.ids,retina=rec.retina,mapped=vision._known)
        profiles[vision.ray_profile]=response(rec,vision,scenes,calibration,arrays)
        np.savez_compressed(output/(vision.ray_profile+'.npz'),**arrays)
        (output/'rays.json').write_text(json.dumps(status,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('recorded'),Path('vertical'))
