"""Upper comparison for a current-at-rest preserving passive replacement."""
import json
import math
from pathlib import Path
import sys
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from numba import njit

from .thermal_escape_replay import A,B,C,DELAY,REST,RESET,THRESHOLD,REFRACTORY,DT_MS
from .thermal_access import PPL
from .resident_pilot import MOTOR_BODIES,THROTTLE_EXTENSOR_BODY
from .pitch_crossed import SUSTAINED,GRAPH_ID
from .visual_kc_sources import bind_recordings,source_rows


def ideal_chloride(celsius):
    # Concentrations, mM, in the recorded bath and pipette in eLife 102230.
    external = 103+3+2*1.5+2*4
    internal = 1
    return -(celsius+273.15)*1000*1.380649e-23/1.602176634e-19*math.log(external/internal)


@njit
def compare(inputs):
    # u is an upper bound relative to rest, at the grid used for threshold.
    # It never receives a reset, so it applies only through the first spike.
    u,g,ready,v,current = 0.,0.,0,REST,0.
    ceiling = np.empty(len(inputs))
    recorded = np.empty(len(inputs))
    spikes = np.zeros(len(inputs),np.bool_)
    for t,w in enumerate(inputs):
        u = max(0.,A*u+C*g)
        ceiling[t] = u
        g = B*g+w
        if t>=ready:
            v = REST+A*(v-REST)+C*current
            if v>THRESHOLD:
                spikes[t] = True
                v,current,ready = RESET,0.,t+REFRACTORY
            else:
                current = B*current+w
        recorded[t] = v
    return ceiling,recorded,spikes


def measure(a,ids,rows,events,meta,observed):
    n = meta['end_tick']
    result = []
    ecl = ideal_chloride(meta['thermal_c'])
    for target,row in zip(ids,rows,strict=True):
        inputs = np.zeros(n)
        for b,_,_,w in row:
            if w and b in events:
                t = np.asarray(events[b],dtype=np.int64)+DELAY
                inputs[t[t<n]] += w
        upper,v,spikes = compare(inputs)
        if np.flatnonzero(spikes).tolist()!=events.get(target,[]):
            raise ArithmeticError(('original spike mismatch',target))
        if target in observed and not np.array_equal(observed[target],v):
            raise ArithmeticError(('original voltage mismatch',target))
        reaches = np.flatnonzero(upper>THRESHOLD-REST)
        if spikes.any() and (not reaches.size or reaches[0]>np.flatnonzero(spikes)[0]):
            raise ArithmeticError(('comparison violated',target))
        result.append(dict(body=target,kind=a.kind[target],instance=a.instance[target],
                    baseline_spikes=int(spikes.sum()),min_mv=float(np.min(v)),
                    voltage_samples_matched=n if target in observed else 0,
                    samples_below_ideal_chloride=int((v<ecl).sum()),
                    samples_below_vnc_reversal=int((v < -60.).sum()),
                    maximum_upper_mv_above_rest=float(np.max(upper)),peak_tick=int(upper.argmax()),
                    first_possible_tick=int(reaches[0]) if reaches.size else None))
    return dict(angle=meta['angle_deg'],celsius=meta['thermal_c'],ideal_chloride_mv=ecl,
                samples=n,targets=result)


def run(root,folder):
    (left,right,histories,a,top,unit,labels,kind,superclass,
     excluded,point,external,nonpoint) = bind_recordings(root,folder)
    ids_wanted = set(MOTOR_BODIES) | {THROTTLE_EXTENSOR_BODY} | set(PPL)
    # Inspect all archived monitors and all members of a named class.
    roles = {'DNa02','MBON11','PS059','AOTU019','AOTU025'}
    ids_wanted.update(int(a.ids[j]) for j in np.flatnonzero(np.isin(kind,list(roles))))
    volts = {}
    with ZipFile(folder/'visual-sustained.zip') as z:
        for part in json.loads(z.read('sustained_manifest.json'))['members']:
            key = json.loads(z.read(part+'/live.json'))['name']
            with np.load(BytesIO(z.read(part+'/live.npz')),allow_pickle=False) as f:
                monitor = f['monitor']
                data = f['volts']
                volts[key] = {int(b):v for b,v in zip(monitor,data.T,strict=True)}
                ids_wanted.update(volts[key])
    cells,rows = source_rows(a,top,unit,kind,superclass,sorted(a.lookup[b] for b in ids_wanted),excluded)
    ids = [int(a.ids[j]) for j in cells]
    if not (RESET==REST<THRESHOLD and A>B>0 and C>0):
        raise ValueError('comparison requires the point response at rest')
    poses = [measure(a,ids,rows,h,meta,volts[meta['name']])
             for meta,h in zip((left,right),histories,strict=True)]
    return dict(graph=GRAPH_ID,inputs=SUSTAINED,model=left['model'],dt_ms=DT_MS,rest_mv=REST,
                threshold_mv=THRESHOLD,contacts='unmodified direct point rows only',
                omitted_external_or_graded=sorted(ids_wanted-set(ids)),
                scope='fixed sources and signed current at rest before first spike',
                arithmetic='FP64 evaluation of the real comparison inequality',poses=poses)


if __name__=='__main__':
    root,folder,path = map(Path,sys.argv[1:])
    report = run(root,folder)
    path.write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    for pose in report['poses']:
        cells = pose['targets']
        print(pose['angle'],pose['ideal_chloride_mv'],len(cells),
              sum(x['voltage_samples_matched'] for x in cells),
              sum(x['samples_below_ideal_chloride']>0 for x in cells))
        for x in cells:
            if x['body'] in (*PPL,*MOTOR_BODIES,THROTTLE_EXTENSOR_BODY) or x['kind'] in (
                    'DNa02','MBON11','PS059','AOTU019','AOTU025'):
                print(x['body'],x['kind'],x['baseline_spikes'],round(x['min_mv'],4),
                      x['samples_below_ideal_chloride'],round(x['maximum_upper_mv_above_rest'],4),
                      x['first_possible_tick'])
