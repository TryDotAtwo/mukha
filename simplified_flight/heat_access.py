"""Exact first-switch support of a strict heater on two causal branches.

At each command boundary the heater sees the PRE-step tilt.  Until its
first change the feedback trajectory is identical to the all-on or all-off
branch.  Never use open-loop readings after a change as feedback outcomes.
"""
from io import BytesIO
import json
from math import degrees,pi,radians
from pathlib import Path

import numpy as np

from .learning_gate import _error_rad,GRAPH_SHA256
from .leg_sources import SIGNS
from .pitch_bench import PitchBench
from .signed_heat_pulse import PARENT_S
from .vertical_archives import RESPONSE,read_archive


def support(on,off):
    if len(on)!=len(off) or not len(on) or on[0]!=off[0]:
        raise ValueError('not a common initial observation')
    # Threshold < start initializes ON, >= start initializes OFF.
    # Equality maps to OFF at every boundary.
    return float(np.min(on)),float(np.max(off))


def interval(ab):
    lo,hi=ab
    return dict(lower_rad=lo,upper_rad=hi,lower_deg=degrees(lo),upper_deg=degrees(hi),
                nonempty=bool(max(0.,lo)<min(pi,hi)),width_deg=degrees(max(0.,hi-lo)))


def load():
    runs={}
    for archive in (RESPONSE,SIGNS):
        with read_archive(archive) as z:
            for name in sorted(k for k in z.namelist() if k.endswith('/response.json')):
                meta=json.loads(z.read(name))
                if meta['graph']!=GRAPH_SHA256 or meta['induction'] is not False:
                    raise ValueError('unknown experiment')
                arm,variant=meta['condition'].split('-',1)
                step=round(PitchBench.dt/meta['dt_s'])
                first=round(PARENT_S/PitchBench.dt)
                if first*step!=round(PARENT_S/meta['dt_s']):raise ValueError('bad heater clock')
                keys=sorted((k for k in meta['episodes'] if k!='blind'),key=float)
                with np.load(BytesIO(z.read(name[:-4]+'npz'))) as data:
                    for k in keys:
                        for mode,field in [('visual',k+'_vehicle'),
                                          ('occluded','blind_vehicle' if k==keys[0] else k+'_control_vehicle')]:
                            a=data[field]
                            if (not np.isfinite(a).all() or len(a)*step!=meta['ticks'] or
                                    not np.array_equal(a[:,0],1+np.arange(len(a)))):
                                raise ValueError('incomplete interval')
                            held=np.r_[radians(float(k)),a[:-1,2]]
                            key=variant,mode,k
                            bucket=runs.setdefault(key,{})
                            if arm in bucket:raise ValueError('duplicate observation')
                            bucket[arm]=(held,a,first)
    return runs


def run():
    runs=load()
    result=dict(target_rad=0.,start_s=PARENT_S,step_s=PitchBench.dt,induction=False,
                support='[lower,upper) intersect (0,pi)',cases=[],summary=[])
    bounds={}
    for (variant,mode,tilt),arms in sorted(runs.items()):
        hot,a,start=arms['warm']
        cold,b,other=arms['sham']
        if (start!=other or not np.array_equal(a[:start],b[:start]) or
                not np.array_equal(hot[:start+1],cold[:start+1])):
            raise ValueError('incompatible pre-heater mechanics')
        x,y=[np.array([_error_rad(v,result['target_rad']) for v in values[start:]]) for values in (hot,cold)]
        lower,upper=support(x,y)
        bounds[variant,mode,tilt]=(lower,upper)
        case=dict(variant=variant,view=mode,tilt=tilt,n=len(x),initial_deg=degrees(x[0]),
                  hot_min_index=int(x.argmin()),cold_max_index=int(y.argmax()),
                  hot_deg=np.degrees(x).tolist(),cold_deg=np.degrees(y).tolist(),**interval((lower,upper)))
        result['cases'].append(case)
        print('SUPPORT',variant,mode,tilt,case['initial_deg'],degrees(lower),degrees(upper),
              case['hot_min_index'],case['cold_max_index'])
    for variant in sorted({k[0] for k in bounds}):
        for mode in sorted({k[1] for k in bounds}):
            sub={k:v for k,v in bounds.items() if k[:2]==(variant,mode)}
            if len(sub)<2:raise ValueError('missing opposed start')
            lo=max(x[0] for x in sub.values())
            hi=min(x[1] for x in sub.values())
            joint=interval((lo,hi))
            result['summary'].append(dict(variant=variant,view=mode,**joint))
            print('JOINT',variant,mode,degrees(lo),degrees(hi),joint['nonempty'])
    # The visual effect on the first change is limited to thresholds separating
    # the two running extrema, even if their eventual support is the same.
    for (variant,mode,tilt),arms in sorted(runs.items()):
        if mode!='visual':continue
        other=runs[variant,'occluded',tilt]
        diffs=[]
        for arm,op in [('warm',np.minimum),('sham',np.maximum)]:
            pair=[]
            for branch in (arms,other):
                held,_,s=branch[arm]
                pair.append(op.accumulate([_error_rad(v,0.) for v in held[s:]]))
            if pair[0][0]!=pair[1][0]: raise ValueError('view control already separated at onset')
            diffs.append(abs(pair[0]-pair[1]))
        idx=np.flatnonzero(np.maximum(*diffs))
        res=dict(variant=variant,tilt=tilt,peak_separation_deg=degrees(max(np.maximum(*diffs))),
                 first_different_boundary_s=(s+int(idx[0]))*PitchBench.dt if len(idx) else None)
        print('TIMING',res)
        result.setdefault('timing',[]).append(res)
    p=Path('vertical')
    p.mkdir(exist_ok=True)
    (p/'switch.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run()
