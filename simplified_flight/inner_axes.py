"""Central-ray geometry for the annotated inner receptors on the physical pitch rig.

Replays the archived muscle histories. Never writes a current to the graph.
"""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import sys
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook
from .ambient_live import body,EmbodiedFlight,PitchBench
from .column_rays import read_map,SOURCE
from .diagnostic import rotation
from .lens_positions import lens_centres,BLOB
from .mirrored_foreleg_replay import RecordedActivation
from .registered_gaze import XML
from .visual_contact_access import checked,SUSTAINED,GRAPH_ID,DT_MS
from .vs_visual_population import Anatomy


def author_columns(a,folder):
    record=json.loads(Path('reports/optic_column_sources.json').read_text())
    source,=[f for f in record['files'] if f['url'].endswith('.xlsx')]
    file=folder/Path(source['url']).name
    if not file.is_file():
        with urlopen(source['url'],timeout=60) as request:
            raw=request.read()
        if sha256(raw).hexdigest()!=source['sha256']:
            raise ValueError('unexpected author workbook')
        file.write_bytes(raw)
    book=load_workbook(checked(file,source['sha256']),read_only=True,data_only=True)
    keys={}
    for name in ('Left OL','Right OL'):
        sheet=book[name]
        rows=sheet.values
        header=next(rows)
        for row in rows:
            d=dict(zip(header,row,strict=True))
            match=re.fullmatch(r'ME_([LR])_col_(\d+)_(\d+)',d['column'])
            side,h1,h2=match.groups()
            key=side,int(h1),int(h2)
            if side!=name[0]:
                raise ValueError('wrong hemisphere')
            for role in ('R7','R8'):
                b=int(d[role])
                if b==-99:   # empty slot in author table
                    continue
                if (b!=d[role] or b in keys or not a.kind[b].startswith(role)
                        or a.side[b] not in (None,side)):
                    raise ValueError(('inconsistent assignment',key,role,b,a.kind.get(b),a.side.get(b)))
                keys[b]=key
    book.close()
    return keys,source


class InnerAxes:
    """Geometry-only observer at the same eye origins used in ContinuousCamera."""
    def __init__(self,a,keys):
        rays=read_map()
        lens,stats=lens_centres(axis_field='ucl_rot')
        self.keys={b:key for b,key in keys.items() if key in rays and key in lens}
        self.ids=np.asarray(sorted(self.keys),np.int64)
        columns=[self.keys[x] for x in self.ids]
        self.left=np.array([s=='L' for s,_,_ in columns])
        self.types=np.array([a.kind[x] for x in self.ids])
        centre=np.mean([stats[s]['centroid_mm'] for s in ('L','R')],axis=0)
        self.axes=np.stack([rays[k] for k in columns])
        self.offset=np.stack([lens[k]-centre for k in columns])
        self.identity=sha256(repr((SOURCE,BLOB,sorted(self.keys.items()),'central-ray-rgb')).encode()).hexdigest()

    def sample(self,optics,poses,craft,transform,target):
        centre=np.mean([p.position_mm for p in poses],axis=0)
        origins=np.empty_like(self.offset)
        directions=np.empty_like(self.axes)
        for mask,pose in zip((self.left,~self.left),poses,strict=True):
            rot=np.asarray(pose.rotation)
            directions[mask]=self.axes[mask]@rot.T
            origins[mask]=centre+self.offset[mask]@rot.T
        return optics.facet_samples(craft,transform,target,origins,directions,regions=True)


def episode(z,path,xml,probe):
    meta=json.loads(z.read(path+'/live.json'))
    angle=meta['angle_deg']
    with np.load(BytesIO(z.read(path+'/live.npz')),allow_pickle=False) as stream:
        muscle=stream['posture'][:,1:3]
        original=stream['eyes']
        vehicle=stream['vehicle']
    rig=EmbodiedFlight(PitchBench(math.radians(angle)),body(xml,angle),
             RecordedActivation(muscle),(5.,3.),eye_origin='eye_mass')
    if (meta['graph']!=GRAPH_ID or meta['dt_ms']!=DT_MS or meta['induction'] or
            len(muscle)!=meta['end_tick']+1 or len(vehicle)*rig.neural_ticks!=len(muscle)-1):
        raise ValueError('unexpected recording contract')
    frames=[]
    regions=[]
    times=[]
    start=None
    def capture(plant,cockpit,eyes):
        nonlocal start
        craft=plant.state()
        poses=rig.camera_poses(cockpit.observe())
        if not np.array_equal(original[len(times)],np.stack([eyes.left_rgb,eyes.right_rgb])):
            raise ArithmeticError(('wrong eye pose or rendering',angle,eyes.tick))
        rgb,r=probe.sample(rig.optics,poses,craft,rotation(craft.quaternion),rig.target_xy)
        if eyes.tick==0:
            start=(rig.optics,poses,craft,rig.target_xy)
        times.append(eyes.tick)
        frames.append(rgb)
        regions.append(r)
    for expect in vehicle:
        craft,_=rig.advance(capture=capture)
        actual=[craft.tick,craft.applied[1],rig.plant.pitch_rad,rig.plant.velocity]
        if not np.array_equal(expect,actual):
            raise ArithmeticError(('wrong vehicle replay',angle,craft.tick))
    if len(times)!=len(original) or not start:
        raise ValueError('missing frames')
    return meta['name'],(np.array(frames),np.array(regions),np.array(times),start,angle)


def channel_contrast(a,b,mask,weight):
    # Assume linear nonnegative channel responses. A constant unit white
    # response fixes only the scale. Extremal signs occur at the vertices.
    delta=b.astype(np.float64)-a.astype(np.float64)
    smaller=delta.min(axis=-1)
    larger=delta.max(axis=-1)
    cases=dict(increased=smaller>0,decreased=larger<0,
               same=(smaller==0)&(larger==0),can_reverse=(smaller<0)&(larger>0),
               can_vanish=(smaller!=larger)&((smaller==0)|(larger==0)))
    if not np.all(np.sum(list(cases.values()),axis=0)==1):
        raise ValueError('not a partition')
    return {k:dict(cells=int((m&mask).sum()),direct_contacts=int(weight[m&mask].sum()))
                    for k,m in cases.items()}

def run(root,folder):
    a=Anatomy(root,root/'status.csv')
    keys,source=author_columns(a,folder)
    probe=InnerAxes(a,keys)
    target={b for b,k in a.kind.items() if k=='aMe12'}
    weights=Counter()
    for b in target:
        for pre,_,n in a.inputs(b):
            weights[pre]+=n
    xml=root/'flymimic/assets/models'/XML
    with ZipFile(checked(folder/'visual-sustained.zip',SUSTAINED[1])) as z:
        manifest=json.loads(z.read('sustained_manifest.json'))
        records=dict(episode(z,path,xml,probe) for path in manifest['members'])
    minus,mreg,times,first,lo=records['minus']
    plus,preg,right_times,second,hi=records['plus']
    if not (lo<0<hi and np.array_equal(times,right_times)):
        raise ValueError('unpaired camera histories')
    cross=[]
    for optics,poses,_,target_xy in (first,second):
        def at(craft):
            return probe.sample(optics,poses,craft,rotation(craft.quaternion),target_xy)
        (left,lr),(right,rr)=map(at,(first[2],second[2]))
        if not np.array_equal(lr,rr):
            raise ArithmeticError('orientation changed static panel geometry')
        cross.append((left,right,lr))
    if not (np.array_equal(cross[0][0],minus[0]) and np.array_equal(cross[1][1],plus[0])):
        raise ArithmeticError('wrong first exposure')
    report=dict(graph=GRAPH_ID,sustained=SUSTAINED,workbook=source['sha256'],rays=SOURCE,
                lens_blob=BLOB,angles=[lo,hi],ticks=times.tolist(),verified_rgb_and_vehicle=True,
                aperture='single central ray',neural_drive=False,subtypes={},pose_control={})
    weight=np.array([weights[int(b)] for b in probe.ids],np.int64)
    different=(minus!=plus).any(axis=2)
    for k in sorted({k for k in a.kind.values() if (k or '').startswith(('R7','R8'))}):
        members={x for x,t in a.kind.items() if t==k}
        mask=probe.types==k
        report['subtypes'][k]=dict(cells=len(members),
            workbook=len(members&keys.keys()),mapped=int(mask.sum()),
            direct_contacts=sum(weights[x] for x in members),
            mapped_direct_contacts=int(weight[mask].sum()),
            changed_any_frame=int((different.any(axis=0)&mask).sum()),
            initial=channel_contrast(minus[0],plus[0],mask,weight))
    for pose,(left,right,region) in zip(('minus','plus'),cross,strict=True):
        row=report['pose_control'][pose]={}
        # Label is used only here in the observer. No control input.
        for name,view in [('whole',np.ones(len(weight),bool)),('window',region==1),
                          ('attitude',region==3),('other',~np.isin(region,[1,3]))]:
            row[name]={kind:channel_contrast(left,right,view&(probe.types==kind),weight)
                       for kind in np.unique(probe.types)}
    np.savez_compressed(folder/'inner.npz',ticks=times,bodies=probe.ids,types=probe.types,
            contacts=weight,minus=minus,plus=plus,minus_regions=mreg,plus_regions=preg,
            same_pose=np.asarray([x[:2] for x in cross]),same_pose_regions=np.asarray([x[2] for x in cross]))
    (folder/'inner.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report,allow_nan=False))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
