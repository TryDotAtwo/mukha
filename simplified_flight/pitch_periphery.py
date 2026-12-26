"""Which foreleg and sensory signals occur under the actual pitch stimulus?"""
from collections import Counter
import csv
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from .leg_sources import SIGNS
from .learning_gate import GRAPH_SHA256
from .signed_heat_pulse import PPL, PARENT_S
from .vertical_archives import RESPONSE,read_archive


def observations():
    for archive in (RESPONSE,SIGNS):
        with read_archive(archive) as z:
            for name in sorted(k for k in z.namelist() if k.endswith('/response.json')):
                meta=json.loads(z.read(name))
                if meta['graph']!=GRAPH_SHA256 or meta['induction'] is not False:
                    raise ValueError('unknown experiment')
                with np.load(BytesIO(z.read(name[:-4]+'npz'))) as data:
                    yield meta,data


def bilateral():
    with Path('reports/malecns_motor_candidates.csv').open(newline='') as f:
        legs={int(r['bodyId']):[r['somaSide'],r['source_type_label'],r['exitNerve']]
              for r in csv.DictReader(f) if r['somaNeuromere']=='T1' and r['limb_annotation']=='front'}
    # Include the complete anatomical pool and retain body IDs, times and
    # multiplicity. A group total would miss a swap between two neurons.
    roster=set(legs)|set(PPL)
    rows={}
    counts=Counter()
    eligibility=Counter()
    for meta,z in observations():
        dt=meta['dt_s']
        start=round(PARENT_S/dt)
        arm,var=meta['condition'].split('-',1)
        for k in meta['episodes']:
            events=z[k+'_events']
            ev=events[np.isin(events[:,1],list(roster))]
            grouped={b:ev[ev[:,1]==b,0].tolist() for b in roster}
            rows[var,arm,k]=grouped
            counts.update(int(b) for b in ev[:,1])
            eligibility.update(b for b,r in grouped.items() if r)
    report={}
    for b in sorted(roster):
        represented={key:sample[b] for key,sample in rows.items()}
        light=[key for key in rows if key[-1]!='blind']
        states=[(var,arm) for var,arm,k in rows if k=='blind']
        angles=sorted(set(k for _,_,k in light),key=float)
        sight=sum(represented[v,a,k]!=represented[v,a,'blind'] for v,a,k in light)
        tilt=sum(len({tuple(represented[v,a,k]) for k in angles})>1 for v,a in states)
        temp=sum(represented[v,'warm',k]!=represented[v,'sham',k] for v,a,k in rows if a=='warm')
        entry=dict(label=legs.get(b,['PPL101']),active=eligibility[b],count=counts[b],
                   sight=sight,tilt=tilt,temperature=temp,
                   times={'/'.join(key):times for key,times in represented.items()})
        report[b]=entry
        if counts[b]:
            print('DRIVER',b,entry['label'],eligibility[b],counts[b],sight,tilt,temp)
    for v,a,k in sorted(rows):
        if a!='warm':continue
        print('PPL_TIMING',v,k,[[b,*[sum(t>=start for t in rows[v,arm,k][b])
                                      for arm in ('sham','warm')]] for b in PPL])
    print('COVERAGE',len(legs),len(rows),sum(b in counts for b in legs),
          sum(report[b]['tilt']>0 for b in legs))
    return dict(dt_s=dt,n=len(rows),motor=report)


def recordings():
    from scipy.io import loadmat
    m=json.loads(Path('reports/mamiya2018_source.json').read_text())
    with urlopen(m['url'],timeout=60) as f:
        raw=f.read()
    if sha256(raw).hexdigest()!=m['sha256']:raise ValueError('wrong Mamiya archive')
    with ZipFile(BytesIO(raw)) as z:
        for name in z.namelist():
            if not name.startswith('R73D10_') or not name.endswith('.mat'):continue
            data=loadmat(BytesIO(z.read(name)),simplify_cells=True)
            for key,angle in data.items():
                if not key.endswith('_Angle'): continue
                label=key[:-6]
                flies=np.asarray(data[label+'_Fly']).reshape(-1)
                for fly in np.unique(flies):
                    values=np.atleast_2d(angle)[flies==fly]
                    yield dict(source=name,protocol=label,fly=int(fly)),values[np.isfinite(values)]


def body_landmarks():
    from .registered_gaze import source_body,MANIFEST
    from .cockpit import Cockpit
    import mujoco
    with TemporaryDirectory() as tmp:
        xml=source_body(Path(tmp))
        rig=Cockpit(xml,asset_manifest=MANIFEST,right_knee_actuation=True,right_knee_sensing=True,
                    right_knee_passive_centering=True,neck_reference_support=True)
        m=rig.model
        frame=rig.render_data()
        out={}
        for side in 'LR':
            key=side+'F'
            joint=m.joint('joint_'+key+'Tibia_pitch')
            addr=int(joint.qposadr[0])
            q=float(frame.qpos[addr])
            low,high=map(float,joint.range)
            p={}
            for point in ('Femur','Trochanter'):
                def opening(value):
                    frame.qpos[addr]=value
                    mujoco.mj_forward(m,frame)
                    top,knee,toe=[frame.xpos[m.body(key+n).id] for n in (point,'Tibia','Tarsus1')]
                    return math.degrees(math.atan2(np.linalg.norm(np.cross(top-knee,toe-knee)),
                                                   (top-knee)@(toe-knee)))
                # Rotation about one hinge makes cos(opening) a constant
                # plus a single sinusoid. Include its interior extrema.
                def f(t):return math.cos(math.radians(opening(t)))
                phase=math.atan2(f(math.pi/2)-f(-math.pi/2),f(0.)-f(math.pi))
                critical=[phase+j*math.pi for j in range(math.ceil((low-phase)/math.pi),
                                                       math.floor((high-phase)/math.pi)+1)]
                values=[opening(t) for t in [low,*critical,high]]
                p[point]=dict(opening_deg=opening(q),at_bounds=[values[0],values[-1]],
                              extrema_q=critical,span=[min(values),max(values)])
                frame.qpos[addr]=q
            out[side]=dict(q=q,limits=[low,high],landmarks=p)
            print('RANGE',side,q,p)
        return out


def angle():
    domain=body_landmarks()
    lo,hi=math.inf,-math.inf
    n=0
    for meta,z in observations():
        for k in (k for k in z.files if k.endswith('_body')):
            a=np.degrees(z[k][:,3])
            lo,hi=min(lo,float(a.min())),max(hi,float(a.max()))
            n+=1
    print('OBSERVED_OPENING',n,lo,hi)
    rows=[]
    for item,values in recordings():
        low,high=float(values.min()),float(values.max())
        rows.append(dict(**item,bounds=[low,high],observations=int(values.size),
                         in_band=int(np.count_nonzero((lo<=values)&(values<=hi))),
                         brackets=low<=lo and high>=hi))
    if not rows:raise ValueError('no angle records')
    for protocol in sorted({row['protocol'] for row in rows}):
        bucket=[r for r in rows if r['protocol']==protocol]
        print('ANGLEREF',protocol,len(bucket),min(r['bounds'][0] for r in bucket),
              max(r['bounds'][1] for r in bucket),sum(r['brackets'] for r in bucket),
              sum(r['in_band'] for r in bucket))
    return dict(landmarks=domain,range_deg=[lo,hi],histories=n,records=rows)


if __name__=='__main__':
    name=sys.argv[1]
    report={'bilateral':bilateral,'angle':angle}[name]()
    folder=Path('vertical')
    folder.mkdir(exist_ok=True)
    (folder/(name+'.json')).write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
