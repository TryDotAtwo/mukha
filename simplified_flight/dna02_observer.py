"""Enclose the displayed mean firing rate, not individual trials or uncertainty."""
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import sys
import pymupdf

SOURCE = 'https://pmc-oa-opendata.s3.amazonaws.com/PMC12279373.1/PMC12279373.1.pdf'
SHA = 'c0592587aaa56ba89b7cec63bfaffdf3ae544cf7a8672d4057632ab994bf7ac3'


def segments(drawing):
    # The boundary of a filled line is made of lines and cubic turns.
    # Enclose each cubic in its control hull. Every vertical section
    # of a hull is bounded by chords joining pairs of its vertices.
    items = drawing['items']
    for i, (verb, *points) in enumerate(items):
        if verb not in ('l','c') or items[i-1][-1] != points[0]:
            raise ValueError('expected one closed contour')
        for a,b in combinations(points,2):
            if a.x != b.x:
                yield (a,b) if a.x < b.x else (b,a)


def enclose(edges, interval, zero, fifty):
    lo,hi = interval
    knots = sorted({lo,hi} | {p.x for e in edges for p in e if lo<p.x<hi})
    low = high = 0.
    for u,v in zip(knots,knots[1:]):
        part = [(a,b) for a,b in edges if a.x<=u and b.x>=v]
        if not part:
            raise ValueError(('uncovered interval',u,v))
        # Between consecutive x coordinates the active lines are affine.
        # Their pointwise max is convex, min concave. The trapezoids
        # therefore enclose their integrals even when chords cross.
        for x in (u,v):
            y = [a.y+(x-a.x)*(b.y-a.y)/(b.x-a.x) for a,b in part]
            low += min(y)*(v-u)/2
            high += max(y)*(v-u)/2
    rates = [50*(z-y/(hi-lo))/(z-f)
             for z,f,y in product(zero,fifty,(low,high))]
    return [min(rates),max(rates)]


def subtract(a,b):
    return [a[0]-b[1], a[1]-b[0]]


def read(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SHA:
        raise ValueError('only the bound article artwork is supported')
    with pymupdf.open(stream=raw,filetype='pdf') as pdf:
        page = pdf[9]
        d = page.get_drawings()
        palette = {s['text']:s['color'] for block in page.get_text('dict')['blocks']
                   for line in block.get('lines',[]) for s in line['spans']}
    box = d[123]['rect']
    x0,x1 = box.x0,box.x1
    before,stim = (2*x0-x1,x0),(x0,x1)
    zero,fifty = [(r.y0,r.y1) for r in (d[314]['rect'],d[316]['rect'])]
    bands = {}
    for name,index in [('ipsi',132),('contra',126)]:
        rgb = palette[name+' fictive heat']
        channel = tuple(q/255 for q in rgb.to_bytes(3,'big'))
        # This uses the coloured labels only, before looking at amplitudes.
        nearest = min((132,126),key=lambda i:sum((a-b)**2
                       for a,b in zip(channel,d[i]['fill'],strict=True)))
        if index!=nearest:
            raise ValueError('stroke colour assignment')
        hull = list(segments(d[index]))
        baseline,response = [enclose(hull,w,zero,fifty) for w in (before,stim)]
        bands[name] = dict(label_rgb=hex(rgb),fill=d[index]['fill'],
                           before=baseline,during=response,change=subtract(response,baseline))
    return dict(source=SOURCE,sha256=SHA,panel='Fig 5B DNa02, mean firing rate',
                units='Hz',window_ms=500,window_x=[before,stim],ticks_y=[zero,fifty],
                interpretation='geometry of plotted smoothed means only, not SEM or sampling error',
                sides=bands,change_contra_minus_ipsi=subtract(bands['contra']['change'],
                                                           bands['ipsi']['change']))


if __name__ == '__main__':
    result = read(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print(result['sides'],result['change_contra_minus_ipsi'])
