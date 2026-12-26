"""Package only generated recordings and compare single-scene and contrast clocks."""
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np


FILES = {
    'dnovs2-phase': ('summary.json', 'phases.npz'),
    'timed-relay': ('result.json', 'relay.npz'),
    'event-cascade': ('result.json', 'cascade.npz'),
    'single-scene': ('summary.json', 'events.npz')
}
ROOT = Path(__file__).resolve().parent


def paired(data):
    """Return differences after rotating phases by the common prefix duration."""
    meta = json.loads(data['single-scene/summary.json'])
    old = json.loads(data['dnovs2-phase/summary.json'])
    p, start = meta['period'], meta['onset']
    case = 'p%d_k%g_s%d' % (p,meta['k'],meta['sample_stride_ticks'])
    if meta['parent']!=old['source_revision'] or start!=old['fork'] or case not in old['cases']:
        raise ValueError('inconsistent archive clocks or settings')
    def coordinates(path,key):
        with np.load(io.BytesIO(data[path]),allow_pickle=False) as z:
            return z[key].astype(np.int64)
    a = coordinates('dnovs2-phase/phases.npz',case+'_events')
    b = coordinates('single-scene/events.npz','coordinates')
    span = meta['end']-start
    if span != old['windows_relative']['all'][1]:
        raise ValueError('inconsistent exposure lengths')
    def keys(rows,arm,offset):
        i,_,t = rows[(rows[:,1]==arm)&(rows[:,2]>=offset)].T
        return ((i+offset)%p)*span + (t-offset)
    compare = {}
    for scene in meta['arms']:
        other = 'cut' if scene in ('disconnected','zero','zero_held') else scene
        x = keys(a,old['arm_order'].index(other),0)
        y = keys(b,meta['arms'].index(scene),start)
        if len(np.unique(x))!=len(x) or len(np.unique(y))!=len(y):
            raise ValueError('duplicate event')
        diff = np.setxor1d(x,y)
        compare[scene] = dict(contrast_events=len(x),single_scene_events=len(y),
                              different_coordinates=len(diff),
                              first_difference_tick=int((diff%span).min()+start) if len(diff) else None)
    return dict(phase_rows=p,prefix_ticks=start,compared_ticks=span,by_scene=compare)


def collect():
    data = {'transmission.json': (ROOT/'transmission.json').read_bytes()}
    for a in json.loads(data['transmission.json'])['artifacts']:
        name = a['name']
        if name not in FILES:
            continue
        endpoint = 'repos/{}/actions/artifacts/{}/zip'.format(os.environ['GITHUB_REPOSITORY'],a['id'])
        blob = subprocess.check_output(['gh','api',endpoint])
        if 'sha256:'+sha256(blob).hexdigest()!=a['digest']:
            raise ValueError('wrong archive '+name)
        with ZipFile(io.BytesIO(blob)) as z:
            for key in FILES[name]:
                data[name+'/'+key] = z.read(key)
    if len(data)!=1+sum(map(len,FILES.values())):
        raise ValueError('missing archive')
    check = paired(data)
    print('ALIGNED',json.dumps(check))
    data['aligned.json'] = (json.dumps(check,indent=2)+'\n').encode()
    path = Path('visual-transmission.zip')
    with ZipFile(path,'w') as z:
        for name,blob in sorted(data.items()):
            z.writestr(ZipInfo(name),blob,compress_type=ZIP_DEFLATED)
    print('ARCHIVE',path.stat().st_size,sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':
    collect()
