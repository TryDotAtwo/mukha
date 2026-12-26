"""Assemble generated observations on a remote runner without republishing parents."""
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

FILES={
    'tm_sign':['tm_sign.json','tm_native.npz'],
    'tm_phase':['phases.json','timing.json','peak.npz'],
    'ct1_map':['ct1.json','ct1.npz'],
    'ct1_live':['ct1_intervention.json','ct1_intervention.npz'],
    'vs_transfer':['vs_transfer.json','vs_transfer.npz','vs_calibration.json'],
}
ROOT=Path(__file__).resolve().parent


def main():
    content={'ct1_manifest.json':(ROOT/'ct1_manifest.json').read_bytes()}
    meta=json.loads(content['ct1_manifest.json'])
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
    target=Path('ct1-vertical.zip')
    with ZipFile(target,'w') as z:
        for name,blob in sorted(content.items()):
            z.writestr(ZipInfo(name),blob,compress_type=ZIP_DEFLATED)
    print('ARCHIVE',target.stat().st_size,sha256(target.read_bytes()).hexdigest())


if __name__=='__main__':
    main()
