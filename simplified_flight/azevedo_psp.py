"""Read the six connected central ramp points in Azevedo et al. Fig. 6C."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

PDF='865b626ea0ea5a9ec63783c4a453b88568a85556d71d6ceda21a1f9e1e98c692'
SPEEDS=(-123,-82,-41,41,82,123)
# Geometry belongs to the single author PDF. The three adjacent panels
# are defined by tick marks for -200, 0 and +200 degrees per second.
AXES={'fast':(3859,3861,3863),'intermediate':(3945,3947,3949),'slow':(4058,4060,4062)}
LEGEND={'fast':7,'intermediate':7,'slow':9}


def read(path):
    import pymupdf
    if sha256(path.read_bytes()).hexdigest()!=PDF:
        raise ValueError('not the indexed edition of Fig. 6')
    with pymupdf.open(path) as pdf:
        ds=pdf[13].get_drawings()
    # The endpoints of the printed PSP scale, +10 and -10 mV.
    top,bottom=ds[3747],ds[3743]
    z0,z1=top['rect'].y0,bottom['rect'].y0
    def tick(d):
        return d['rect'].y0,d['width']/2
    def at(x):
        v,r=x
        return v-r,v+r
    def convert(y,above,below):
        return 10.-20.*(y-above)/(below-above)
    if not (z0<ds[3745]['rect'].y0<z1 and top['rect'].height==bottom['rect'].height==0):
        raise ValueError('missing scale')
    traces={}
    for name,(left,centre,right) in AXES.items():
        lo,mid,hi=[ds[i]['rect'].x0 for i in (left,centre,right)]
        if not lo<mid<hi:
            raise ValueError('speed scale')
        group=[]
        for i,d in enumerate(ds):
            edges=d['items']
            if (d['type']!='s' or len(edges)<len(SPEEDS)-1 or
                    any(seg[0]!='l' for seg in edges)):
                continue
            vertices=[edges[0][1]]+[seg[2] for seg in edges]
            # Isolated step markers lie outside the ±200 ticks.
            pts=[v for v in vertices if lo<v.x<hi]
            if len(pts)!=len(SPEEDS):
                continue
            x0=sum(v.x for v in pts)/len(pts)
            speeds=[round(400.*(v.x-x0)/(hi-lo)) for v in pts]
            if tuple(speeds)!=SPEEDS:
                continue
            if any(l[2]!=r[1] for l,r in zip(edges,edges[1:])):
                raise ValueError('disconnected path')
            mv=[]
            for v in pts:
                ys=at((v.y,d['width']/2))
                box=[convert(*z) for z in product(ys,at(tick(top)),at(tick(bottom)))]
                mv.append([min(box),convert(v.y,z0,z1),max(box)])
            group.append(dict(path=i,mv=mv))
        if not group:
            raise ValueError(('no calibrated trace',name))
        traces[name]=group
    return dict(doi='10.7554/eLife.56754',pdf_sha256=PDF,figure='6C',
                nominal_dps=SPEEDS,legend_n=LEGEND,paths=traces,
                interpretation='connected drawing paths, no inferred fly identities',
                units='mV [lower, centre, upper] with half-stroke uncertainty on path and scale')


if __name__=='__main__':
    print(json.dumps(read(Path(sys.argv[1])),allow_nan=False,indent=2))
