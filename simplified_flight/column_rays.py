"""Optional MaleCNS column registration for the physical panoramic eye.

Maps are third-party data, not bundled. See THIRD_PARTY.md for attribution.
Only exact (hemisphere, hex1, hex2) matches may drive a receptor.
"""
import base64
import csv
import json
import hashlib
from io import StringIO
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np


REVISION = '637b743100ed6ffd4c5f078fcec1cb85c1c5e081'
CATALOG = 'artxz/eyemap-archive'
DATA = 'docs/data/eyemap_mcns_f20240701'
SOURCE = f'https://github.com/{CATALOG}/tree/{REVISION}/{DATA}'
BLOBS = {'L': ('left.csv',47525,'84201645102929cf0a955f1af292227f15e5e453'),
         'R': ('right.csv',47338,'4d0e7ac2d001600775f45af1200ae8b49574591f')}


def read_map(folder=None, *, normalized=True):
    """Validate the upstream Git blobs once. No credentials or script execution."""
    rays={}
    for side,(name,size,expected) in BLOBS.items():
        if folder is None:
            url=f'https://raw.githubusercontent.com/{CATALOG}/{REVISION}/{DATA}/{name}'
            try:
                with urlopen(url,timeout=50) as response:
                    raw=response.read(size+1)
            except HTTPError as error:
                if not 500<=error.code<600:
                    raise
                # A temporary failure of raw.githubusercontent.com must not
                # force a second simulation. Fetch the very same Git object.
                address=f'https://api.github.com/repos/{CATALOG}/git/blobs/{expected}'
                with urlopen(address,timeout=50) as response:
                    answer=json.load(response)
                if answer['encoding']!='base64':
                    raise ValueError('unexpected Git blob encoding')
                raw=base64.b64decode(answer['content'])
        else:
            raw=(Path(folder)/name).read_bytes()
        blob=b'blob '+str(size).encode('ascii')+b'\x00'+raw
        if len(raw)!=size or hashlib.sha1(blob,usedforsecurity=False).hexdigest()!=expected:
            raise ValueError('unmatched MaleCNS eye coordinates for '+side)
        rows=csv.DictReader(StringIO(raw.decode('ascii')))
        for row in rows:
            k=(side,int(row['hex1']),int(row['hex2']))
            if k in rays or (k[1]-int(row['q']),k[2]-int(row['p']))!=(18,19):
                raise ValueError(('ambiguous column frame',k))
            xyz=np.array([float(row[i]) for i in ('x','y','z')])
            # The deposited phi and the renderer use opposite azimuth signs.
            # Check all three components including points close to a pole.
            t,p=np.deg2rad([float(row['theta']),-float(row['phi'])])
            reconstructed=np.array([np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)])
            rounding=np.sqrt(3.)*5e-7+2.*np.deg2rad(5e-5)
            if not np.linalg.norm(xyz-reconstructed)<=rounding:
                raise ValueError(('angle, Cartesian or sign mismatch',k))
            rays[k]=xyz/np.linalg.norm(xyz) if normalized else xyz
    return rays


def registration(receptors,folder=None):
    """Angles in the +X forward, +Y left, +Z up reference of CockpitOptics."""
    rays=read_map(folder)
    n=len(receptors)
    angles=np.full((n,2),np.nan)
    known=np.zeros(n,dtype=bool)
    coverage={}
    for side in ('L','R'):
        keys=set()
        missing=set()
        selected=[]
        for i,(_,body,s,h1,h2) in enumerate(receptors):
            if side!=s:
                continue
            k=(s,h1,h2)
            keys.add(k)
            if k not in rays:
                missing.add(k)
                continue
            x,y,z=rays[k]
            angles[i]=np.rad2deg([np.arctan2(y,x),np.arctan2(z,np.hypot(x,y))])
            known[i]=True
            selected.append(i)
        if not selected:
            raise ValueError('no mapped receptors for '+side)
        a=angles[selected]
        coverage[side]=dict(atlas_columns=sum(k[0]==side for k in rays),
                            graph_columns=len(keys),mapped_columns=len(keys-missing),
                            mapped_receptors=len(a),unknown_columns=sorted(missing),
                            longitude_median_deg=float(np.median(a[:,0])),
                            elevation_extent_deg=[float(a[:,1].min()),float(a[:,1].max())])
    known.flags.writeable=False
    return angles,known,dict(url=SOURCE,license='CC BY-SA 4.0',projection='Cartesian unit rays',
                            matched_by=['side','hex1','hex2'],coverage=coverage,
                            unknown='zero input with no affine fallback',
                            camera_frame='+X forward, +Y left, +Z up')
