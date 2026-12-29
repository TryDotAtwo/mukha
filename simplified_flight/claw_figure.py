"""Read the labelled vector paths in Mamiya et al. Fig. 5D,E.

This is a transcription of a particular measurement, not a curve finder.
Path indices and tick labels refer only to the identified vector edition.
"""
from hashlib import sha256
import json
from pathlib import Path
from sys import argv

import pymupdf

PDF = '27daa88ae4f718c0fce78ea8076d49988a7fcc23796eea8eb025bf0917483ef1'


def vertices(d):
    p = d['items']
    if any(q[0] != 'l' for q in p):
        raise ValueError('expected line segments')
    return [p[0][1]] + [q[2] for q in p]


def scale(paths, xs, ys, span):
    # x ticks 0, 90, 180. y ticks top to bottom. Use outer span,
    # charge the largest departure at intermediate ticks to the reading.
    x = [paths[i]['rect'].x0 for i in xs]
    y = [paths[i]['rect'].y0 for i in ys]
    w = max(paths[i]['width'] for i in ys)
    h = y[-1] - y[0]
    residual = max(abs(a - (y[0]+h*i/(len(y)-1))) for i, a in enumerate(y))
    return dict(x=x, y=y, tick_width=w, tick_residual=residual,
                height=h, units=span)


def grid(path, axis):
    points = {}
    x0, xm, x1 = axis['x']
    dx = (x1-x0)*5/180
    tol = axis['tick_width']/2 + abs(xm-(x0+x1)/2)
    for x, y in vertices(path):
        i = round((x-x0)/dx)
        # Never infer a missing vertex from the value of the other panel.
        if not 0 <= 5*i <= 180 or abs(x-x0-dx*i) > tol or tol >= dx/2:
            raise ValueError('unresolved horizontal registration')
        points.setdefault(i*5, []).append(y)
    return points


def read_difference(ordinate, axis, allowance):
    # Extremal readings under the stated vertical stroke convention.
    d, h, w = axis['units'], axis['height'], axis['tick_width']
    r = [d*(ordinate+e)/(h+f) for e in (-allowance, allowance) for f in (-w, w)]
    return [min(r), d*ordinate/h, max(r)]


def analyze(path):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != PDF:
        raise ValueError('different PDF edition')
    doc = pymupdf.open(stream=raw, filetype='pdf')
    page = doc[8]
    if 'Figure 5.' not in page.get_text():
        raise ValueError('wrong figure')
    paths = page.get_drawings()
    area = paths[12591]['rect']
    ca = vertices(paths[12595])
    positions = [i for i, (x, _) in enumerate(ca) if area.x0 <= x <= area.x1]
    step = (ca[-1][0] - ca[0][0])/(len(ca)-1)
    angle = vertices(paths[12593])
    next_step = max(((abs(d-b), (a+c)/2) for (a,b),(c,d) in zip(angle,angle[1:])
                     if a >= area.x1), key=lambda z:z[0])[1]
    inset = dict(centers=len(positions), width_frames=area.width/step,
                 lead_to_next_steepest_step_frames=[(next_step-ca[i][0])/step for i in positions])
    e = scale(paths, (12604,12603,12602), (12606,12607,12608,12609), 0.6)
    results = {}
    for name, xs, ys, color, black, curve, sem in (
        ('flex', (19,18,17), (21,22,23), 5285,5286,12611,12601),
        ('extend', (5290,5289,5288), (5293,5294,5295), 12586,12585,12612,12600),
    ):
        d = scale(paths, xs, ys, 1.)
        a, b = (grid(paths[i], d) for i in (color, black))
        g, shade = (grid(paths[i], e) for i in (curve, sem))
        rows = []
        for x in sorted(a.keys() & b.keys() & g.keys()):
            (active,), (opposite,), (hysteresis,) = a[x], b[x], g[x]
            diff = read_difference(opposite-active, d,
                                    (paths[color]['width']+paths[black]['width'])/2)
            h = read_difference(e['y'][1]-hysteresis, e,
                                (paths[curve]['width']+e['tick_width'])/2+e['tick_residual'])
            edges = [(e['y'][1]-q)*e['units']/e['height'] for q in set(shade.get(x, []))]
            shading = [min(edges), max(edges)] if len(edges)==2 else None
            rows.append(dict(degrees=x, D_active_minus_opposite=diff, E=h,
                             E_shade_only=shading,
                             same_compatible=max(diff[0], h[0]) <= min(diff[2], h[2]),
                             opposite_compatible=max(-diff[2], h[0]) <= min(-diff[0], h[2]),
                             resolved_opposite_sign=diff[0]>0>h[2] or diff[2]<0<h[0],
                             resolved_same_sign=(diff[0]>0 and h[0]>0) or
                                                (diff[2]<0 and h[2]<0)))
        summary = dict(vertices=len(rows),
                       missing_common_vertex=sorted((a.keys() & b.keys()) - g.keys()),
                       **{k:sum(r[k] for r in rows) for k in
                          ('same_compatible','opposite_compatible',
                           'resolved_opposite_sign','resolved_same_sign')})
        results[name] = dict(D_axis=d, summary=summary, rows=rows)
    return dict(pdf_sha256=PDF, pymupdf=pymupdf.VersionBind, page=9, E_axis=e, inset=inset,
                reading='[low, central, high] from strokes, separate from E shading',
                scope='vector ordinates only, no SEM substitution or sign correction',
                branches=results)


if __name__ == '__main__':
    result = analyze(argv[1])
    Path(argv[2]).write_text(json.dumps(result, allow_nan=False, indent=2)+'\n')
    print(result['inset'])
    for k, branch in result['branches'].items():
        print(k, branch['summary'])
        for r in branch['rows']:
            if not r['opposite_compatible'] or r['degrees'] in (50,140):
                print(r['degrees'], r['D_active_minus_opposite'][1], r['E'][1])
