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
    # Only the historical, source-pinned diagnostic emitted an object
    # column (the full annotation vector had nulls before subsetting).
    if "same-site/susceptibility.npz" in content:
        import numpy as np
        name="same-site/susceptibility.npz"
        # This is our own job's verified archive, not arbitrary numpy input.
        expected="sha256:b0db39f0e493ea1aa15d18e7388b34955dd875b930820a0b37aa2fd7653a7d1d"
        if [a["digest"] for a in meta["artifacts"] if a["name"]=="same-site"]==[expected]:
            with np.load(io.BytesIO(content[name]),allow_pickle=False) as z:
                arrays={k:z[k] for k in z.files if k!="kind"}
            with np.load(io.BytesIO(content[name]),allow_pickle=True) as legacy:
                kind=legacy["kind"]
            if (kind.shape!=arrays["body_id"].shape or
                    not all(type(k) is str and k in ("Mi1","Tm3","L1") for k in kind)):
                raise ValueError("unexpected legacy annotations")
            dst=io.BytesIO()
            np.savez_compressed(dst,kind=kind.astype(str),**arrays)
            content[name]=dst.getvalue()
    target=Path(os.environ.get('ZIP_NAME','sensory-access.zip'))
    with ZipFile(target,'w') as z:
        for name,blob in sorted(content.items()):
            z.writestr(ZipInfo(name),blob,compress_type=ZIP_DEFLATED)
    print('ARCHIVE',target.stat().st_size,sha256(target.read_bytes()).hexdigest())


if __name__=='__main__':
    main()
