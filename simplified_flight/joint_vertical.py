"""Evaluate both populations on one physical exposure history.

The focal joint T4d uses archived effective coefficients. All other T4
retain the current Mi9-only projection. Missing currents stay explicit.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np

from .recover_joint import Effective, GLU, ACH, TARGET, fractions, forward
from .retinal_vertical import (ARMS, GRAPH_ID, PARAMETERS, REST_MV, DECAY, TOLERANCE,
    REV, VS, compact_path, evaluate, path_trace, published, reference, replay,
    stimuli, t5_inputs, t5_paths)


# Positive pitch only, printed by recover_joint, Actions job 160697351877.
# Negative pitch was silent. No parameter is selected on yaw or VS.
ARCHIVED = Effective(-59.77366239376515, .033014173273042444, .031177209825768992,
                     -71.21313017800017)


def on_paths(anat,meta):
    existing=meta['pairs_replaced']
    direct={k:existing[k] for k in ('T4d_VS','T4d_point_R_VS')}
    relay=anat.typed(anat.inputs(VS),'LPi34')
    direct['T4c']=[(x,y,e,n) for y,_,_ in relay for x,e,n in anat.typed(anat.inputs(y),'T4c')
                   if anat.side[x]=='R']
    for key in ('L3_Mi9','L1_Mi1_Tm3','Mi9_T4_cohort',GLU,ACH,*list(direct)[:2]):
        for x,y,e,n in existing[key]:
            anat.verify_pair((x,y,n,e))
    return direct


def ordinary(paths,rows,model):
    out=compact_path(paths)[:1]
    for key,rev in [('L3_Mi9',0.),('L1_Mi1_Tm3',PARAMETERS['chloride_mv']),
                    ('Mi9_T4_cohort',model.reversal)]:
        out.append((key,[(x,y,n) for x,y,_,n in rows[key]],rev))
    return out


def prepare(v):
    h=np.empty_like(v)
    h[0]=REST_MV
    h[1:]=REST_MV+DECAY*(v[:-1]-REST_MV)
    return h


def on_trial(rows,paths,drives,hold,retinal,cells,model=ARCHIVED):
    pre=sorted({x for k in (GLU,ACH) for x,y,e,n in rows[k]})
    if TARGET not in cells or set(cells)&set(pre):
        raise ValueError('unrecognized joint assignment')
    wave=path_trace(drives,hold,retinal,ordinary(paths,rows,model),cells+pre)
    src=prepare(wave[:,len(cells):])
    g=fractions(rows,{b:src[:,i] for i,b in enumerate(pre)})
    wave=wave[:,:len(cells)]
    idx=cells.index(TARGET)
    if np.any(wave[:,idx]!=REST_MV):
        raise ValueError('joint double delivery')
    wave[:,idx]=forward(g,model)
    return wave


def prepare_on(wave,cells):
    h=prepare(wave)
    i=cells.index(TARGET)
    h[:,i]=wave[:,i]
    return {b:h[:,j] for j,b in enumerate(cells)}


def validate(rows,paths,yaw,opt,retina,observed,traces,peaks):
    """Independent yaw vs GPU from R1-6. A flat focal response is not validation."""
    col=list(map(int,traces['bodies'])).index(TARGET)
    j=observed.index(TARGET)
    times=[]
    for i,arm in enumerate(ARMS[1:],1):
        wave=on_trial(rows,paths,yaw[i],opt['hold_ticks'],retina,observed)
        actual=wave[:,j]
        expected=np.r_[traces['common_point_voltage'][:,col],traces[arm+'_point_voltage'][:,col]]
        err=abs(expected-actual)
        times.append(dict(scene=arm,max_abs_error_mv=float(err.max()),swing_mv=float(np.ptp(expected))))
        print('JOINT_YAW',times[-1],flush=True)
        if not np.isfinite(err).all() or err.max()>TOLERANCE:
            t=int(np.flatnonzero(~(err<=TOLERANCE))[0])
            raise ValueError(('joint yaw',arm,t,float(expected[t]),float(actual[t])))
        if i==1:
            first=wave
    fork=opt['hold_ticks']*opt['common_exposures']
    diff=abs(first[fork:]-wave[fork:])
    peaks_by_body={int(b):i for i,b in enumerate(peaks['body'])}
    ids=[peaks_by_body[b] for b in observed]
    ref=peaks['peak_abs_mv'][ids]
    error=abs(ref-diff.max(0))
    active=diff>1e-8
    onset=np.where(active.any(0),active.argmax(0)+fork,-1)
    result=dict(observed=len(observed),activated=int(active.any(0).sum()),
                first_tick_differences=int(np.sum(onset!=peaks['first_voltage_tick'][ids])),
                max_peak_error_mv=float(error.max()),joint_yaw=times,
                joint_excited=any(x['swing_mv']>TOLERANCE for x in times))
    print('MATCH_ON',json.dumps(result),flush=True)
    if (not np.isfinite(error).all() or error.max()>TOLERANCE or
            not result['activated'] or result['first_tick_differences']):
        k=int(error.argmax())
        raise ValueError(('T4 contrast',observed[k],ref[k],diff[:,k].max()))
    return result

def run(root,source,output):
    anat,vision,paths,endpoints=published(root)
    opt,meta,frames,traces,peaks=reference(paths,endpoints)
    rows=meta['pairs_replaced']
    yaw,pitch=stimuli(opt,frames,vision)
    hold=opt['hold_ticks']
    retina=vision.body_ids
    on=on_paths(anat,meta)
    off=t5_paths(anat,endpoints,meta)
    cells=sorted({x for values in on.values() for x,y,e,n in values})
    validation=validate(rows,paths,yaw,opt,retina,cells,traces,peaks)
    recorded=list(source.rglob('inputs.npz'))
    if len(recorded)!=1:
        raise ValueError('one OFF time series bundle required')
    data=np.load(recorded[0],allow_pickle=False)
    t5=t5_inputs(anat,endpoints)
    if (not np.array_equal(data['drive'],pitch) or not np.array_equal(data['retina'],retina)
            or not np.array_equal(data['cells'],t5)):
        raise ValueError('retinal history or T5 sources differ')
    routes={**on,**off}
    cases={'both':(), 'on_only':('T5d_VS','T5d','T5c_LPi','T5c'), 'off_only':tuple(on),
           'direct':('T4c','T5c_LPi','T5c'), 'opponent':('T4d_VS','T4d_point_R_VS','T5d_VS','T5d')}
    waves={key:[] for key in cases}
    sizes={k:dict(pairs=len(x),contacts=sum(n for _,_,_,n in x)) for k,x in routes.items()}
    print('ROUTES',json.dumps(sizes),flush=True)
    raw={}
    activity={}
    for scene,drive in zip(ARMS,pitch,strict=True):
        v=on_trial(rows,paths,drive,hold,retina,cells)
        active=np.ptp(v,axis=0)>1e-8
        activity[scene]={k:sum(int(a) for b,a in zip(cells,active) if anat.kind[b]==k)
                         for k in ('T4c','T4d')}
        print('ACTIVE',scene,json.dumps(activity[scene]),flush=True)
        pre=prepare_on(v,cells)
        raw['t4_'+scene]=np.stack([pre[b] for b in cells],axis=1)
        t5data=data['t5_'+scene]
        if t5data.shape!=(len(v),len(t5)) or not np.isfinite(t5data).all():
            raise ValueError('T5 time axis')
        pre.update({b:t5data[:,j] for j,b in enumerate(t5)})
        for key,held in cases.items():
            value,_,_=replay(meta,routes,pre,held)
            waves[key].append(value)
    arrays={}
    metrics={}
    for key,items in waves.items():
        fields={}
        metrics[key]=evaluate(meta,items,fields)
        print('PITCH_BOTH',key,json.dumps(metrics[key]),flush=True)
        arrays.update({key+'_'+k:v for k,v in fields.items()})
    output.mkdir(exist_ok=True)
    verdict=dict(parent=REV,graph=GRAPH_ID,inputs='retina',g_over_c=vars(ARCHIVED),arm_order=ARMS,
                 joint_negative_pitch_validation='silent',yaw=validation,paths=sizes,active=activity,
                 results=metrics,induction=False,motor=False,vs_body=VS,
                 conditional='existing projection and kinetic hypotheses')
    (output/'both.json').write_text(json.dumps(verdict,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(output/'on.npz',cells=cells,**raw)
    np.savez_compressed(output/'both.npz',**arrays)


if __name__=='__main__':
    with TemporaryDirectory() as folder:
        run(Path(folder),Path('recorded'),Path('vertical'))
