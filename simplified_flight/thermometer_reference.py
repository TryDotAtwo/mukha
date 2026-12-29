"""Read plotted AC and LPN physiology in the author PDF, not raw traces."""
from hashlib import file_digest
from pathlib import Path
import json

SOURCE='https://galliolab.neurobiology.northwestern.edu/pdf/Cub2022.pdf'
SHA='91ca3286058d7149d08b7d34d948334056fb48f6130f6da96588d1f5497d274e'


def difference(a,b):
    return [a[0]-b[2],a[1]-b[1],a[2]-b[0]]


def read(path):
    import pymupdf
    with path.open('rb') as stream:
        if file_digest(stream,'sha256').hexdigest()!=SHA:
            raise ValueError('the vector artwork must match the in-press edition')
    with pymupdf.open(path) as doc:
        # Figure 1E, all independent circular paths within the axes.
        # Preserve the points, including overlapping symbols. No inferred fly IDs.
        drawings=doc[2].get_drawings()
        points=[]
        for j in range(568,601):
            p=drawings[j]
            if p['type']!='fs' or [u[0] for u in p['items']]!=['c']*4:
                raise ValueError(('unknown Fig 1E vector marker',j))
            r=p['rect']
            x,y=(r.x0+r.x1)/2,(r.y0+r.y1)/2
            x0=drawings[557]['rect'].x0
            x1=drawings[555]['rect'].x0
            y0=drawings[553]['rect'].y0
            y1=drawings[551]['rect'].y0
            points.append(dict(marker=j,temperature_c=20+10*(x-x0)/(x1-x0),
                               hz=10*(y0-y)/(y0-y1)))
        # Fig 2H, the two red mean polylines. The two panels have
        # different y affine maps. Keep the declared 25,28,30 C step labels.
        d=doc[3].get_drawings()
        def mean_line(line,zero,ten):
            m,u,v=(d[j] for j in (line,zero,ten))
            seg=m['items']
            if [t[0] for t in seg]!=['l','l'] or not m['color'][0]>max(m['color'][1:]):
                raise ValueError('not a red mean line')
            y0,y1=u['rect'].y0,v['rect'].y0
            def band(y):
                # Vary the traced mean and both tick centres over half the
                # respective stroke widths. The same bounds can be used
                # independently for each vertex for a conservative contrast.
                samples=[10*(a-b)/(a-c) for a in (y0-u['width']/2,y0+u['width']/2)
                         for b in (y-m['width']/2,y+m['width']/2)
                         for c in (y1-v['width']/2,y1+v['width']/2)]
                return [min(samples),10*(y0-y)/(y0-y1),max(samples)]
            return {t:band(p.y) for t,p in zip((25,28,30),(seg[0][1],seg[0][2],seg[1][2]),strict=True)}
        intact=mean_line(976,920,919)
        ac_off=mean_line(2062,1998,1997)
        relative={t:difference(difference(intact[t],intact[25]),
                               difference(ac_off[t],ac_off[25])) for t in (28,30)}
    return dict(source=SOURCE,sha256=SHA,parser=pymupdf.VersionBind,
        figure1E=dict(cells=9,animals=6,visible_paths=points),
        figure2H=dict(unit='Hz',columns=['stroke_min','centre','stroke_max'],
            control=dict(cells=6,animals=4,stable=intact),
            ac_kir=dict(cells=6,animals=2,stable=ac_off),
            excess_rise=relative,stroke_range_is_sampling_interval=False,
            animal_assignment_available=False,raw_observations=False))


if __name__=='__main__':
    import sys
    pdf,output=map(Path,sys.argv[1:])
    data=read(pdf)
    output.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(data['figure2H'])
