"""Transmit the registered CT1 interventions to VS and a conditional DNp22.

Use the first full period for the patch-clamp comparison and the original
single-camera pitch trials for the motor-direction criterion. Neither a
teacher nor the physical angle is available to the visual circuit.
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from .ct1_vertical_assay import (CT1, LENGTH_UM, FlightVision, DT_MS, GRAPH_ID,
    REST_MV, TOLERANCE, compact_path, ct1_input, get_optical_routes, movies,
    output_fractions, path_trace, published, reference, t5_inputs, trial)
from .joint_vertical import on_paths, on_trial, prepare_on
from .retinal_vertical import ARMS, VS, evaluate, replay, t5_paths
from .tm_phase import ORIGINAL, ARCHIVE_SHA, score, MIN_PEAK_MV
from .vs_evidence import (ANGLES, DT_MS as RECORDING_DT, WINDOWS_MS,
                          calibration_result, read_source)


def reference_observation(output):
    data=calibration_result(*read_source())
    k='baseline_subtracted_population_cell_mean_delta_mv_by_half_open_window_ms'
    means={w:[m[ANGLES.index(a)] for a in [90,270]]
           for w,m in data[k].items() if int(w.split('_')[1])<=1000}
    # Store only the derived two-direction summaries. No source bundles.
    r=dict(doi=data['doi'],reported_flies=data['authors_reported_fly_count'],
           cells=data['cell_count'],ids=data['animal_id_by_cell'],
           angles_deg=[90,270],columns=[data['vertical'][x]['source_column_zero_based']
                                      for x in ('up','down')],
           up_down_mv=means,
           expected=[data['vertical'][x]['cells_with_expected_sign_by_window']['0_1000']
                     for x in ('up','down')])
    print('OBS_VS',json.dumps(r),flush=True)
    (output/'vs_calibration.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    return means


def paired_scores(folder):
    """Disallow a change in which targets respond from driving the result."""
    path,=folder.rglob('ct1_intervention.npz')
    result={}
    with np.load(path,allow_pickle=False) as saved:
        for eye in ('legacy','author_v'):
            conditions={case:{d:saved[f'{eye}_{case}_{d}'] for d in ('up','down')}
                        for case in ('cut','tonic','pooled','local','half')}
            responds={k:np.maximum(v['up'],v['down'])>=MIN_PEAK_MV for k,v in conditions.items()}
            for kind in ('T5c','T5d'):
                mask=saved['kind']==kind
                shared=mask&np.logical_and.reduce(list(responds.values()))
                r={k:score(kind,shared,v) for k,v in conditions.items()}
                r['new_local']=int((mask&~responds['cut']&responds['local']).sum())
                r['lost_local']=int((mask&responds['cut']&~responds['local']).sum())
                result[eye+'_'+kind]=r
                print('COMMON_T5',eye,kind,json.dumps(r),flush=True)
    return result


class Receiver:
    def __init__(self,root,folder):
        path,=folder.rglob('ct1.npz')
        record,=folder.rglob('ct1.json')
        info=json.loads(record.read_text())
        if info['graph']!=GRAPH_ID or info['ct1']!=CT1:
            raise ValueError('unmatched map')
        anat,legacy,self.paths,endpoints=published(root)
        self.opt,self.meta,self.frames,*_=reference(self.paths,endpoints)
        self.legacy=legacy
        self.author=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',author_vertical=True)
        with np.load(path,allow_pickle=False) as data:
            self.ids=data['targets']
            self.tm=data['tm']
            self.contacts=data['contacts']
            self.matrix={'cut':None,
                         'local':data['um'+str(int(LENGTH_UM))],
                         'pooled':self.contacts[:,None]*data['pooled_fraction'][None,:]}
        if (not np.array_equal(self.ids,t5_inputs(anat,endpoints))
                or not np.array_equal(legacy.body_ids,self.author.body_ids)
                or self.opt['projector']['vision_identity']!=legacy.identity):
            raise ValueError('different projector or CT1 addresses')
        self.extended=get_optical_routes(anat,self.paths,self.tm)
        self.sources=np.array(sorted({y for x,y,n in self.extended['lamina_to_tm']}))
        on=on_paths(anat,self.meta)
        self.routes={**on,**t5_paths(anat,endpoints,self.meta)}
        self.kinds=np.array([anat.kind[b] for b in self.ids])
        self.t4=sorted({x for rows in on.values() for x,y,e,n in rows})
        self.retina=legacy.body_ids
        self.hold=self.opt['hold_ticks']

    def project(self,image,*,cases,on=None):
        if on is None:
            h=on_trial(self.meta['pairs_replaced'],self.paths,image,self.hold,self.retina,self.t4)
            on=prepare_on(h,self.t4)
            del h
        h=path_trace(image,self.hold,self.retina,compact_path(self.extended)[:2],self.sources,emit=True)
        e,tonic=output_fractions(h,self.sources,self.ids,self.paths['tm_to_t5'])
        x,cols=ct1_input(h,self.sources,self.tm)
        del h
        output=np.empty_like(e)
        pre={**on,**{b:output[:,i] for i,b in enumerate(self.ids)}}
        result={}
        for key in cases:
            weights=self.matrix[key]
            mat=None if weights is None else weights[:,cols]
            peak,first=trial(e,tonic,(self.contacts,mat),x,float(mat is not None),emit=output)
            events=[]
            v,focal,_=replay(self.meta,self.routes,pre,isolated_events=events)
            result[key]=dict(v=v,events=np.asarray(events,dtype=float).reshape(-1,3),
                             first_ct1=first,focal=focal,t5_peak=peak)
        return result


def grating(receiver,observed,arrays):
    cases=('cut','pooled','local')
    metrics={}
    for name,vision in [('legacy',receiver.legacy),('author_v',receiver.author)]:
        rows={}
        for d,drive in movies(vision,receiver.opt).items():
            images=drive[:len(drive)//2]
            if not (DT_MS==RECORDING_DT and len(images)*receiver.hold*DT_MS==1000.):
                raise ValueError('observation window')
            rows[d]=receiver.project(images,cases=cases)
            for k in cases:
                values=rows[d][k]
                stem=f'{name}_{d}_{k}'
                for key in ('v','events','focal'):
                    arrays[stem+'_'+key]=values[key]
        for k in cases:
            v=[rows[d][k]['v']-REST_MV for d in ('up','down')]
            events=[rows[d][k]['events'] for d in ('up','down')]
            windows={f'{i}_{j}':[float(np.mean(a[round(i/DT_MS):round(j/DT_MS)])) for a in v]
                     for i,j in WINDOWS_MS if j<=1000}
            up,down=windows['0_1000']
            counts=[int(np.sum(e[:,1]==VS)) for e in events]
            r=dict(up_down_mv=windows,
                   down_minus_up_mv=down-up,opposite_signs=bool(up < -TOLERANCE and down>TOLERANCE),
                   first_event=[x[0].tolist() if len(x) else None for x in events],
                   vs_spikes=counts,lpi_spikes=[len(e)-n for n,e in zip(counts,events)],
                   first_ct1=[rows[d][k]['first_ct1'] for d in ('up','down')])
            if observed:
                target=np.array(observed['0_1000'])
                r['residual_mv']=(np.array([up,down])-target).tolist()
                r['mean_absolute_error_mv']=float(np.mean(abs(np.array([up,down])-target)))
            metrics[name+'_'+k]=r
            print('VS_GRATING',name,k,up,down,down-up,r['lpi_spikes'],counts,flush=True)
    return metrics


def pitch(receiver,arrays):
    with urlopen(ORIGINAL,timeout=90) as f:
        z=f.read()
    if sha256(z).hexdigest()!=ARCHIVE_SHA:
        raise ValueError('pitch archive')
    with ZipFile(BytesIO(z)) as src:
        def fetch(name):
            return np.load(BytesIO(src.read(name)),allow_pickle=False)
        with fetch('retina/inputs.npz') as off,fetch('both/on.npz') as on,fetch('both/both.npz') as old:
            if (not np.array_equal(on['cells'],receiver.t4)
                  or not np.array_equal(off['retina'],receiver.retina)
                  or not np.array_equal(off['cells'],receiver.ids)):
                raise ValueError('pitch identity')
            controls=old['both_voltage']
            scenes=off['drive']
            values={k:[] for k in ['cut','pooled','local']}
            bounds=[]
            for i,(name,drive) in enumerate(zip(ARMS,scenes,strict=True)):
                t4=on['t4_'+name]
                pre={x:t4[:,j] for j,x in enumerate(receiver.t4)}
                rows=receiver.project(drive,on=pre,cases=values.keys())
                for key,m in rows.items():
                    values[key].append(m['v'])
                    if len(m['events']):
                        bounds.append(dict(scene=name,condition=key,first=m['events'][0].tolist()))
                    arrays[f'pitch_{name}_{key}_events']=m['events']
                err=abs(rows['cut']['v']-controls[i])
                if not np.isfinite(err).all() or err.max()>TOLERANCE:
                    raise ValueError(('initial pitch mismatch',name,int(err.argmax()),float(err.max())))
                print('PITCH_PARENT',name,float(err.max()),flush=True)
    report={'isolated_threshold_crossings':bounds}
    for key,items in values.items():
        fields={}
        report[key]=evaluate(receiver.meta,items,fields)
        arrays.update({f'pitch_{key}_{k}':v for k,v in fields.items()})
        print('CT1_PITCH',key,json.dumps(report[key]),flush=True)
    return report


def run(root,folder,output):
    output.mkdir(exist_ok=True)
    paired=paired_scores(folder)
    obs=None
    try:
        obs=reference_observation(output)
    except (OSError,ValueError,AssertionError) as exc:
        print('SOURCE_UNAVAILABLE',type(exc).__name__,str(exc)[:280],flush=True)
    rec=Receiver(root,folder)
    arrays={}
    out=dict(graph=GRAPH_ID,vs=VS,ct1=CT1,length_um=LENGTH_UM,dt_ms=DT_MS,pre_motion='gray',
             feedback=False,induction=False,motor=False,common_responders=paired,
             observation_present=obs is not None)
    out['grating']=grating(rec,obs,arrays)
    out['pitch']=pitch(rec,arrays)
    (output/'vs_transfer.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(output/'vs_transfer.npz',**arrays)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('recorded'),Path('vertical'))
