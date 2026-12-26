"""Confront the temporal sign of the actual Tm pathway with flash recordings.

No new holding potential, threshold or synaptic rate is selected from these
observations. The response is referenced to the first photodiode-gated
sample. The records are sweep averages, with no reliable animal grouping.
"""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote
from urllib.request import Request, urlopen
from urllib.error import URLError

import numpy as np

from .retinal_vertical import (DT_MS, GRAPH_ID, REST_MV, TOLERANCE, compact_path, path_trace,
                                published)
from .resident_ort_pilot import AdaptedFlightVision
from .tm2_flash_check import frame
from . import tm_flash_evidence as source


TYPES=('Tm1','Tm2','Tm4','Tm9')
DURATIONS=source.CALIBRATION_DURATIONS_MS
SAMPLE_MS=source.SAMPLE_INTERVAL_S*1000
END=source.OBSERVATION_END_MS
TIME=np.arange(round(END/SAMPLE_MS))*SAMPLE_MS
LATE=(TIME>=200)&(TIME<280)


def source_rows(kind):
    """Only deserialize pinned numerical exports. Never execute source notebooks."""
    rel=source.source_path(kind)
    api=source.PROJECT_API+'/repository/files/'+quote(rel,safe='')
    name=api+'/raw?ref='+source.REVISION
    if kind in source.SOURCES:
        size,digest=source.SOURCES[kind]
    else:
        # The two remaining families use the same author's immutable commit.
        with urlopen(Request(api+'?ref='+source.REVISION,method='HEAD'),timeout=20) as f:
            if f.headers.get('x-gitlab-commit-id')!=source.REVISION:
                raise ValueError('unmatched author revision')
            size=int(f.headers['x-gitlab-size'])
            digest=f.headers['x-gitlab-content-sha256']
    for path in [name,source.REPOSITORY+'/-/raw/'+source.REVISION+'/'+rel]:
        try:
            with urlopen(Request(path,headers={'Accept-Encoding':'identity'}),timeout=50) as f:
                raw=f.read(size+1)
            if len(raw)!=size or source.sha256(raw)!=digest:
                raise ValueError('author file differs')
            break
        except (URLError,TimeoutError,ValueError) as exc:
            print('SOURCE_ERROR',kind,str(exc),flush=True)
    else:
        raise ValueError('public exports unavailable')
    print('SOURCE',kind,size,digest,flush=True)
    stream=io.BytesIO(raw)
    exported=source.NumericUnpickler(stream).load()
    if stream.read(1) or type(exported) is not dict:
        raise ValueError('unexpected numeric export')
    out={}
    for duration in DURATIONS:
        r=source.extract_condition(exported,duration)
        x=np.asarray(r['sweep_averaged_traces_mv'])
        out[duration]=(x-x[:,:1],r['recording_count_reported'])
    return out,digest


def metrics(d):
    if d.ndim!=2 or d.shape[1]!=len(TIME) or not np.isfinite(d).all():
        raise ValueError('unsupported time grid')
    mean=d.mean(0)
    post=d[:,LATE].mean(1)
    early=TIME<source.PEAK_END_MS
    peak=mean[early].argmax()
    return dict(rows=len(d),peak_mv=float(mean[peak]),peak_time_ms=float(TIME[peak]),
                late_mv=float(post.mean()),late_range_mv=[float(post.min()),float(post.max())],
                below_onset=int(np.sum(post < -TOLERANCE)),
                min_mean_mv=float(mean.min()))


def native(anat,vision,paths):
    cells=sorted({x for x,_,_ in paths['tm_to_t5']})
    members=np.array([anat.kind[b] for b in cells])
    if set(members)!=set(TYPES):
        raise ValueError('different Tm membership')
    gray=frame(0,.5)
    eye=AdaptedFlightVision(vision,gray,baseline_scope='uniform 0.5 linear-RGB screen before flash')
    bright=eye.project(gray)[1]
    black=eye.project(frame(0,0.))[1]
    if np.any(bright) or np.any(black>=0):
        raise ValueError('bad adaptation')
    per=round(min(DURATIONS)/DT_MS)
    exposure=np.arange(0,END,min(DURATIONS))
    out={}
    for length in DURATIONS:
        drives=np.where(exposure[:,None]<length,black,bright)
        v=path_trace(drives,per,vision.body_ids,compact_path(paths)[:2],cells)
        # End of tick: the first measured post-onset sample is at 0.2 ms.
        delta=np.vstack((np.zeros_like(v[0]),v[1:-1:2]-REST_MV))
        if delta.min() < -TOLERANCE:
            raise ValueError(('sign proof violated',length,float(delta.min())))
        out[length]={kind:delta[:,members==kind].T for kind in TYPES}
    return out


def run(root,output):
    records={}
    record_sha={}
    errors={}
    for kind in TYPES:
        try:
            records[kind],record_sha[kind]=source_rows(kind)
        except (KeyError,ValueError,TypeError,TimeoutError,URLError) as error:
            errors[kind]=str(error)
            print('SOURCE_MISSING',kind,repr(error),flush=True)
    anat,vision,paths,_=published(root)
    sim=native(anat,vision,paths)
    out={}
    traces={}
    for duration in DURATIONS:
        out[duration]={}
        for kind in TYPES:
            x=sim[duration][kind]
            traces[kind+'_'+str(duration)]=x.mean(0)
            row=dict(simulated=metrics(x))
            if kind in records:
                rec,n=records[kind][duration]
                obs=metrics(rec)
                row.update(somatic=obs,reported_n=n,
                           mean_late_sign_outside_model=obs['late_mv'] < -TOLERANCE)
            out[duration][kind]=row
            print('OBSERVED',duration,kind,json.dumps(row),flush=True)
    report=dict(graph=GRAPH_ID,source=source.REVISION,sha256=record_sha,
                errors=errors,late_window_ms=[200,280],duration_ms=DURATIONS,measurements=out)
    output.mkdir(exist_ok=True)
    (output/'tm_sign.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(output/'tm_native.npz',time_ms=TIME,**traces)
    if not {'Tm1','Tm9'}<=set(records):
        raise RuntimeError('missing primary comparisons')


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('vertical'))
