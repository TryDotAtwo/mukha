"""Counterfactual delay-only test of vertical selectivity at T5.

All Tm voltages come from the same retinal simulation. This shifts their
release input in time. It cannot generate the missing negative flash lobe,
or infer an in vivo transmission delay from a somatic response.
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from .lamina_ort import LaminaOrt
from .retinal_vertical import (DELAY_TICKS, DT_MS, REST_MV, DECAY, PARAMETERS, GRAPH_ID, TOLERANCE,
    compact_path, path_trace, published, reference, t5_inputs)
from .tm_sign import DURATIONS, TIME, TYPES, source_rows
from .vertical_direction import (MIN_SELECTIVITY, MIN_PEAK_MV, PREFERRED,
    SPEED_DEG_S, WAVELENGTH_DEG, movies, DIRECTIONS)


ORIGINAL='https://github.com/TryDotAtwo/mukha/releases/download/vertical-vision-20261226/vertical-vision.zip'
ARCHIVE_SHA='e8796857882d50bf4d8bfdcd25878a2c4f4b2ad8ae481ed769eb8188cb832fb3'


def baseline():
    with urlopen(ORIGINAL,timeout=90) as f:
        z=f.read()
    if sha256(z).hexdigest()!=ARCHIVE_SHA:
        raise ValueError('different unshifted control')
    with ZipFile(BytesIO(z)) as src:
        with np.load(BytesIO(src.read('direction/direction.npz')),allow_pickle=False) as f:
            return {k:f[k] for k in ['ids','legacy_up_peak','legacy_down_peak','author_v_up_peak','author_v_down_peak']}


def freeze(parent):
    """Convert relative phase to causal integer holds without changing any gains."""
    omega=2*np.pi*(SPEED_DEG_S/WAVELENGTH_DEG)/1000.
    phase=np.exp(-1j*omega*TIME)
    obs={k:source_rows(k)[0] for k in TYPES}
    details={}
    with np.load(parent,allow_pickle=False) as sim:
        if not np.array_equal(sim['time_ms'],TIME):
            raise ValueError('flash clock')
        for duration in DURATIONS:
            lag={}
            for k in TYPES:
                rec=obs[k][duration][0].mean(0)
                native=sim[k+'_'+str(duration)]
                h=phase@rec
                v=phase@native
                if min(abs(h),abs(v))<=TOLERANCE or not np.isfinite(v+h):
                    raise ValueError('undefined temporal phase')
                lag[k]=float(np.angle(v*np.conj(h))/omega)
            d=np.array(list(lag.values()))
            # Choose a common phase origin at the shortest residual. Refuse
            # half-cycle ambiguity rather than wrapping a family to fit a motion.
            if np.ptp(d)>=np.pi/omega:
                raise ValueError(('ambiguous phase span',lag))
            ticks={k:round((v-d.min())/DT_MS) for k,v in lag.items()}
            details[duration]=dict(apparent_ms=lag,additional_ticks=ticks)
            print('PHASE',duration,json.dumps(details[duration]),flush=True)
    return details


def shifted_t5(waves,source_ids,targets,triples,delays):
    """Read prior source samples at the T5 input, without time advance or wrap."""
    pre,post,n=np.array(triples).T
    owner=LaminaOrt(pre,post,n,dt_ms=DT_MS,delay_ticks=DELAY_TICKS,
                    baseline_pre_mv=REST_MV,release_midpoint_mv=REST_MV,
                    **{**PARAMETERS,'chloride_mv':0.})
    if not np.array_equal(owner.source_indices,source_ids):
        raise ValueError('Tm source order')
    order={b:i for i,b in enumerate(targets)}
    select=np.array([order[b] for b in owner.target_indices],dtype=np.intp)
    tone=owner.baseline_delta_mv(np.full(len(select),REST_MV))
    v=np.full(len(select),REST_MV)
    peak=np.zeros(len(targets))
    index=np.arange(len(source_ids))
    if np.any(delays<0):
        raise ValueError('future input')
    start=len(waves)//2
    for t in range(len(waves)):
        h=REST_MV+DECAY*(v-REST_MV)
        if h.max()>-45. or not np.isfinite(h).all():
            raise ValueError(('out of T5 subthreshold regime',t,owner.target_indices[h.argmax()]))
        if t>=start:
            peak[select]=np.maximum(peak[select],h-REST_MV)
        src=waves[np.maximum(0,t-delays),index]
        # The first sample is at rest and supplies the entire prehistory.
        v=h+(owner.advance(t,src,h)-tone)
    return peak


def score(kind,idx,arms):
    pd=arms[PREFERRED[kind]][idx]
    nd=arms['down' if PREFERRED[kind]=='up' else 'up'][idx]
    dsi=np.divide(pd-nd,pd+nd,out=np.zeros_like(pd),where=(pd+nd)>0)
    active=np.maximum(pd,nd)>=MIN_PEAK_MV
    return dict(responding=int(active.sum()),expected=int(np.sum(active&(dsi>=MIN_SELECTIVITY))),
                reversed=int(np.sum(active&(dsi<=-MIN_SELECTIVITY))),
                median=float(np.median(dsi[active])) if active.any() else None,
                mean_peak_difference_uv=float(np.mean(pd-nd)*1000))

def run(root,source,output):
    parent,=source.rglob('tm_native.npz')
    details=freeze(parent)
    output.mkdir(exist_ok=True)
    out=output/'phases.json'
    out.write_text(json.dumps(details,indent=2,allow_nan=False)+'\n')
    old=baseline()
    anat,vision,paths,endpoints=published(root)
    opt,_,_,_,_=reference(paths,endpoints)
    source_ids=sorted({x for x,_,_ in paths['tm_to_t5']})
    target=t5_inputs(anat,endpoints)
    source_type=[anat.kind[b] for b in source_ids]
    kind=np.array([anat.kind[b] for b in target])
    index={int(x):i for i,x in enumerate(old['ids'])}
    order=[index[b] for b in target]
    cases={'unshifted':{k:0 for k in TYPES}}
    for duration in DURATIONS:
        delay=details[duration]['additional_ticks']
        cases[str(duration)]=delay
    primary=cases['20']
    cases['opposite']={k:max(primary.values())-v for k,v in primary.items()}
    values={k:{} for k in cases}
    arrays={'ids':target,'kind':kind}
    for direction,drive in movies(vision,opt).items():
        h=path_trace(drive,opt['hold_ticks'],vision.body_ids,compact_path(paths)[:2],source_ids,emit=True)
        if np.any(h[0]!=REST_MV):
            raise ValueError('invalid prehistory')
        for key,delay in cases.items():
            ticks=np.array([delay[t] for t in source_type])
            peak=shifted_t5(h,source_ids,target,paths['tm_to_t5'],ticks)
            if key=='unshifted':
                e=abs(peak-old['legacy_'+direction+'_peak'][order])
                print('MATCH_T5',direction,float(e.max()),flush=True)
                if not np.isfinite(e).all() or e.max()>TOLERANCE:
                    raise ValueError(('different unshifted peak',direction,target[int(e.argmax())]))
            arrays[key+'_'+direction]=peak
            values[key][direction]=peak
    report={}
    for key,arms in values.items():
        report[key]={t:score(t,kind==t,arms) for t in ('T5c','T5d')}
        print('SCORE_PHASE',key,json.dumps(report[key]),flush=True)
    result=dict(graph=GRAPH_ID,delay_ticks=cases,peak_results=report,
                scope='causal extra delay before release on existing Tm -> T5 inputs, early stages only')
    (output/'timing.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(output/'peak.npz',**arrays)


if __name__=='__main__':
    with TemporaryDirectory() as folder:
        run(Path(folder),Path('recorded'),Path('vertical'))
