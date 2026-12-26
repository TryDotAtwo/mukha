"""Do matched movies drive antagonistic vertical channels?

Identical sets of RGB frames traverse both eyes in opposite orders. One
period before measurement, then one complete period for scoring. No motor,
reinforcement, learned decoder, gain selection or whole-CNS calculation.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .embodied import EyeFrame
from .flight_vision import FlightVision
from .joint_vertical import ARCHIVED, on_paths, on_trial, prepare_on
from .retinal_vertical import (DT_MS, GRAPH_ID, REST_MV, VS, REV, TOLERANCE,
    compact_path, path_trace, published, reference, replay, t5_inputs, t5_paths)
from .resident_ort_pilot import AdaptedFlightVision
from .t5_ct1_local import MIN_SELECTIVITY, MIN_PEAK_MV
from .t5_vs_grating_check import WAVELENGTH_DEG, SPEED_DEG_S

PREFERRED={'T4c':'up','T4d':'down','T5c':'up','T5d':'down'}
DIRECTIONS=('up','down')


def movies(vision,opt):
    """Use the existing projector, clock, gain and grating constants."""
    step=DT_MS*opt['hold_ticks']/1000.
    n=round(WAVELENGTH_DEG/SPEED_DEG_S/step)
    if not np.isclose(step*n*SPEED_DEG_S,WAVELENGTH_DEG):
        raise ValueError('non-integer period')
    gray=np.full(vision.image_shape,.5,dtype=np.float32)
    projector=AdaptedFlightVision(vision,EyeFrame(0,gray,gray),
                baseline_scope='uniform gray before either movie',
                contrast_gain=opt['projector']['contrast_gain'])
    h=vision.image_shape[0]
    latitude=90.-(np.arange(h)+.5)*180./h
    def frame(t):
        y=(.5+.5*np.sin(2*np.pi*(latitude/WAVELENGTH_DEG-t/n))).astype(np.float32)
        return np.broadcast_to(y[:,None,None],vision.image_shape)
    images=np.stack([frame(t) for t in range(n)])
    def drive(ix):
        return np.array([projector.project(EyeFrame(k*opt['hold_ticks'],images[i],images[i]))[1]
                         for k,i in enumerate(ix)])
    up=drive(np.arange(n))
    order=(-np.arange(n))%n
    down=drive(order)
    if (not np.array_equal(down,up[order]) or np.array_equal(up,down)
            or not np.isfinite(up).all() or not np.array_equal(up[0],down[0])):
        raise ValueError('unequal or uninformative exposure')
    return {'up':np.tile(up,(2,1)),'down':np.tile(down,(2,1))}


def responses(anat,vision,paths,endpoints,opt,meta,drive):
    """Keep the ON, OFF and LPi owners of the combined replay unchanged."""
    r=vision.body_ids
    hold=opt['hold_ticks']
    cycle=len(drive)*hold//2
    on=on_paths(anat,meta)
    off=t5_paths(anat,endpoints,meta)
    t4=sorted({x for values in on.values() for x,y,e,n in values})
    t5=t5_inputs(anat,endpoints)
    h=on_trial(meta['pairs_replaced'],paths,drive,hold,r,t4)
    pre=prepare_on(h,t4)
    z=path_trace(drive,hold,r,compact_path(paths),t5,emit=True)
    pre.update({b:z[:,j] for j,b in enumerate(t5)})
    events=[]
    v,lpi,_=replay(meta,{**on,**off},pre,isolated_events=events)
    events=np.array(events,dtype=float).reshape(-1,3)
    ids=t4+t5
    peak=np.array([np.max(pre[b][cycle:]) for b in ids])
    mean=np.array([np.mean(pre[b][cycle:]) for b in ids])
    trough=np.array([np.min(pre[b][cycle:]) for b in ids])
    rest=np.array([ARCHIVED.rest if b==meta['pairs_replaced']['T4d_VS'][0][0] else REST_MV for b in ids])
    return ids,dict(events=events,peak=np.maximum(peak-rest,0),mean=mean-rest,trough=trough-rest,
                    vs=v[cycle:]-REST_MV,lpi=lpi[cycle:]-REST_MV)


def contrast(pd,nd):
    return np.divide(pd-nd,pd+nd,out=np.zeros_like(pd),where=(pd+nd)>0.)


def report(anat,ids,rows):
    result={}
    for kind,pref in PREFERRED.items():
        ix=np.array([anat.kind[b]==kind for b in ids])
        null='up' if pref=='down' else 'down'
        pd=rows[pref]['peak'][ix]
        nd=rows[null]['peak'][ix]
        dsi=contrast(pd,nd)
        evoked=(np.maximum(pd,nd)>=MIN_PEAK_MV)
        matched=(pd>=MIN_PEAK_MV)&(dsi>=MIN_SELECTIVITY)
        reversed_sign=(nd>=MIN_PEAK_MV)&(dsi<=-MIN_SELECTIVITY)
        result[kind]=dict(cells=len(pd),responding=int(evoked.sum()),expected=int(matched.sum()),
                          reversed=int(reversed_sign.sum()),peak_mv=[float(pd.mean()),float(nd.mean())],
                          delta_peak_uv=float(np.mean(pd-nd)*1000),
                          active_median_dsi=float(np.median(dsi[evoked])) if evoked.any() else None)
    a,b=(rows[d]['vs'] for d in DIRECTIONS)
    result['vs']=dict(up_down_mean_uv=[float(x.mean()*1000) for x in (a,b)],
          up_down_range_uv=[[float(x.min()*1000),float(x.max()*1000)] for x in (a,b)],
          opposite_means=bool(b.mean()>TOLERANCE and a.mean() < -TOLERANCE),
          phase_uniform=bool(b.min()>TOLERANCE and a.max() < -TOLERANCE))
    return result

def run(root,output):
    anat,legacy,paths,endpoints=published(root)
    opt,meta,*_=reference(paths,endpoints)
    other=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',author_vertical=True)
    if not np.array_equal(other.body_ids,legacy.body_ids):
        raise ValueError('moved receptor addresses')
    if legacy.identity!=opt['projector']['vision_identity']:
        raise ValueError('different optical reference')
    arrays={}
    results={}
    for name,vision in [('legacy',legacy),('author_v',other)]:
        rows={}
        for d,drive in movies(vision,opt).items():
            print('DIRECTION',name,d,drive.shape,drive.min(),drive.max(),flush=True)
            ids,row=responses(anat,vision,paths,endpoints,opt,meta,drive)
            if 'ids' in arrays and not np.array_equal(ids,arrays['ids']):
                raise ValueError('cell registry changed')
            arrays['ids']=np.array(ids)
            arrays['families']=np.array([anat.kind[b] for b in ids])
            rows[d]=row
            arrays.update({name+'_'+d+'_'+k:x for k,x in row.items()})
        results[name]=report(anat,ids,rows)
        for key,r in results[name].items():
            print('DIRECTION',name,key,json.dumps(r),flush=True)
    output.mkdir(exist_ok=True)
    np.savez_compressed(output/'direction.npz',**arrays)
    out=dict(source=REV,graph=GRAPH_ID,speed_deg_s=SPEED_DEG_S,wavelength_deg=WAVELENGTH_DEG,
             dt_ms=DT_MS,hold=opt['hold_ticks'],adaptation=.5,gain=opt['projector']['contrast_gain'],
             min_selectivity=MIN_SELECTIVITY,min_peak_mv=MIN_PEAK_MV,measurement_period=2,
             expected=PREFERRED,vs=VS,results=results,induction=False)
    (output/'direction.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    with TemporaryDirectory() as folder:
        run(Path(folder),Path('vertical'))
