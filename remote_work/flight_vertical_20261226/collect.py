"""Assemble generated observations on a remote runner without republishing parents."""
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np


FILES={
    'vertical':['result.json','responses.npz'],
    'retina':['result.json','inputs.npz','response.npz'],
    'both':['both.json','on.npz','both.npz'],
    'direction':['direction.json','direction.npz'],
}
ROOT=Path(__file__).resolve().parent


def count_events(blob,vs):
    def first(a):
        if not len(a):
            return None
        tick,body,v=a[0]
        return dict(tick=int(tick),body=int(body),prepared_mv=float(v))
    out={}
    with np.load(io.BytesIO(blob),allow_pickle=False) as data:
        for k in data.files:
            if not k.endswith('_events'):
                continue
            stem=k.removesuffix('_events')
            events=data[k]
            period=len(data[stem+'_vs'])
            if (events.ndim!=2 or events.shape[1]!=3 or not np.isfinite(events).all()
                    or np.any(events[:,2]<=-45.) or np.any(np.diff(events[:,0])<0)):
                raise ValueError('invalid threshold events')
            v=events[:,1]==vs
            measurement=events[:,0]>=period
            out[stem]=dict(first=first(events),first_vs=first(events[v]),
                    distinct_bodies=len(set(events[:,1])),second_period_vs=int(np.sum(v & measurement)),
                    second_period_lpi=int(np.sum(~v & measurement)))
            print('FIRST_EVENT',stem,json.dumps(out[stem]))
    return out


def main():
    content={'observations.json':(ROOT/'observations.json').read_bytes()}
    meta=json.loads(content['observations.json'])
    for a in meta['artifacts']:
        name=a['name']
        ref='repos/{}/actions/artifacts/{}/zip'.format(os.environ['GITHUB_REPOSITORY'],a['id'])
        blob=subprocess.check_output(['gh','api',ref])
        if 'sha256:'+sha256(blob).hexdigest()!=a['digest']:
            raise ValueError('unexpected artifact '+name)
        with ZipFile(io.BytesIO(blob)) as z:
            for member in FILES[name]:
                matches=[k for k in z.namelist() if k in (member,'vertical/'+member)]
                if len(matches)!=1:
                    raise ValueError((name,member,z.namelist()))
                content[name+'/'+member]=z.read(matches[0])
    if len(content)!=1+sum(map(len,FILES.values())):
        raise ValueError('missing observation')
    events=count_events(content['direction/direction.npz'],meta['vs'])
    content['direction/first.json']=(json.dumps(events,indent=2,allow_nan=False)+'\n').encode()
    # Did the unvalidated special T4d affect the measured pitch?
    with np.load(io.BytesIO(content['both/on.npz']),allow_pickle=False) as on:
        j,=np.flatnonzero(on['cells']==meta['joint_body'])
        excursions={k:float(np.ptp(on['t4_'+k][:,j])) for k in ('zero','positive','negative')}
        print('JOINT_PITCH',json.dumps(excursions))
        content['both/joint_swing_mv.json']=(json.dumps(excursions,indent=2)+'\n').encode()
    target=Path('vertical-vision.zip')
    with ZipFile(target,'w') as z:
        for name,blob in sorted(content.items()):
            z.writestr(ZipInfo(name),blob,compress_type=ZIP_DEFLATED)
    print('ARCHIVE',target.stat().st_size,sha256(target.read_bytes()).hexdigest())


if __name__=='__main__':
    main()
