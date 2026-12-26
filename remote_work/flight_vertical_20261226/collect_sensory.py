"""Assemble generated observations on a remote runner without republishing parents."""
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

FILES={
    'rays':['rays.json','mcns.npz','affine-supported.npz'],
    'capacity':['tm_ceiling.json','tm_ceiling.npz'],
    'gaze':['gaze.json','gaze.png'],
    'anchors':['anchors.json'],
    'thermal_access':['thermal_access.json','critical_units.npz'],
    'tonic':['tonic.json','intervals.npz'],
}
ROOT=Path(__file__).resolve().parent


def main():
    manifest=os.environ.get('MANIFEST','sensory_manifest.json')
    content={manifest:(ROOT/manifest).read_bytes()}
    meta=json.loads(content[manifest])
    selected=meta.get('members',FILES)
    for a in meta['artifacts']:
        name=a['name']
        ref='repos/{}/actions/artifacts/{}/zip'.format(os.environ['GITHUB_REPOSITORY'],a['id'])
        blob=subprocess.check_output(['gh','api',ref])
        if 'sha256:'+sha256(blob).hexdigest()!=a['digest']:
            raise ValueError('unexpected artifact '+name)
        with ZipFile(io.BytesIO(blob)) as z:
            for member in selected[name]:
                matches=[k for k in z.namelist() if k in (member,'vertical/'+member)]
                if len(matches)!=1:
                    raise ValueError((name,member,z.namelist()))
                content[name+'/'+member]=z.read(matches[0])
    if len(content)!=1+sum(map(len,selected.values())):
        raise ValueError('missing observation')
    if 'pitch_figure/response.png' in content:
        Path('response.png').write_bytes(content['pitch_figure/response.png'])
    if 'gaze/gaze.png' in content:
        Path('gaze.png').write_bytes(content['gaze/gaze.png'])
    target=Path(os.environ.get('ZIP_NAME','sensory-access.zip'))
    with ZipFile(target,'w') as z:
        for name,blob in sorted(content.items()):
            z.writestr(ZipInfo(name),blob,compress_type=ZIP_DEFLATED)
    print('ARCHIVE',target.stat().st_size,sha256(target.read_bytes()).hexdigest())


if __name__=='__main__':
    main()
