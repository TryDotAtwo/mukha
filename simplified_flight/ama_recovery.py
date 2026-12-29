"""Necessary tests for a mixture of independently recovering flash responses.

Figure 5f, Xiao et al. (2023). Published aggregate in the original PDF.
Coordinate selectors below identify the figure, not pass thresholds.
"""
from hashlib import sha256
from itertools import combinations
from math import inf
from pathlib import Path
import json
import sys

PDF='fd64481fc5ee8742d899e13b065efca524fb0c4702f7d8ff70732be3ee0815a3'
LINK='https://pmc-oa-opendata.s3.amazonaws.com/PMC10651484.1/PMC10651484.1.pdf'
PULSE=0.100


def read(path):
    import pymupdf as pdf
    if sha256(path.read_bytes()).hexdigest()!=PDF:
        raise ValueError('wrong edition or file')
    page=pdf.open(path)[6]
    labels={w[4] for w in page.get_text('words') if 130<=w[0]<270 and 270<w[1]<343}
    if not {'f','WT','HO','Flash','Ratio','(Hz)','0','0.5','1.0','2.5','5.0'}<=labels:
        raise ValueError('missing labels')
    panel=[z for z in page.get_drawings() if 234<=z['rect'].x0<=268 and 277<=z['rect'].y0<330]
    frame,=[z for z in panel if len(z['items'])==8]
    lines=[z for z in panel if len(z['items'])>8]
    def items(z):
        if not all(row[0]=='l' for row in z['items']):
            raise ValueError('not vector lines')
        return [(p,q) for _,p,q in z['items']]
    axes=items(frame)
    x0,xm,x1=[p.x for p,_ in axes[1:4]]
    y0,ym,y1=[p.y for p,_ in axes[5:8]]
    dx,dy=x1-x0,y0-y1
    rx=abs(xm-(x0+x1)/2)
    ry=abs(ym-(y0+y1)/2)
    if not (dx>0 and dy>0 and max(rx,ry)<=frame['width']/2 and len(lines)==2):
        raise ValueError('inconsistent tick coordinates')
    out={}
    for curve in lines:
        color=curve['color']
        key='WT' if max(color)==0 else 'HO'
        if key in out:
            raise ValueError('unresolved legend')
        # Every point has both an inter-point segment endpoint and a filled square.
        trace=items(curve)
        shape=[s['rect'] for s in panel if s['fill']==color and s['items'][0][0]=='re']
        # Trend first, then error bars and their horizontal caps.
        means=[q for p,q in trace[:len(shape)]]
        if (not means or not all(trace[i][0]==means[i-1] for i in range(1,len(means)))
                or not all(a.x>b.x for a,b in zip(means,means[1:]))):
            raise ValueError('broken trend')
        rows=out[key]=[]
        for p in means:
            mark,=[z for z in shape if p in z]
            limits=[u.y for a,b in trace if a.x==b.x==p.x and a.y!=b.y for u in (a,b) if u!=p]
            if limits and (len(limits)!=2 or not min(limits)<p.y<max(limits)):
                raise ValueError('unpaired bar')
            hz=5*(p.x-x0)/dx
            ratio=(y0-p.y)/dy
            sem=max(abs(y-p.y) for y in limits)/dy if limits else None
            # Cover plotted marker, tick reference uncertainty (one half
            # stroke) and departure of the middle tick from linearity.
            def span(width,residual,scale):
                return (width/2+frame['width']/2+residual)/(scale-frame['width'])
            rows.append(dict(x_pt=p.x,y_pt=p.y,hz=hz,ratio=ratio,
                sem=sem,x_margin_hz=5*span(mark.width,rx,dx),
                y_margin=span(mark.height,ry,dy)))
    return dict(axes=dict(x=[x0,xm,x1],y=[y0,ym,y1],stroke_pt=frame['width']),curves=out)


def bounds(row,mode):
    f=row['hz']
    e=0. if mode=='centres' else row['x_margin_hz']
    h=0. if mode=='centres' else row['y_margin']
    if mode=='bars_and_plot':
        if row['sem'] is None:
            # No visible bar is not an estimate of zero uncertainty.
            h=inf
        else:
            h+=row['sem']
    if mode=='bars_vertical_only':
        e=0.
        h=h+row['sem'] if row['sem'] is not None else inf
    deficit=1-row['ratio']
    return dict(f=f,lo=max(0.,1/(f+e)-PULSE),hi=1/(f-e)-PULSE if f>e else inf,
                lower=max(0.,deficit-h),upper=min(1.,deficit+h))


def shape(rows,mode):
    """An extremal endpoint test. No detected violation is inconclusive."""
    intervals=[bounds(row,mode) for row in rows]
    invalid=[x['f'] for x in intervals if x['lower']>x['upper']]
    # The signal bounds are necessary independently of other tests.
    keep=[x for x in intervals if x['lower']<=x['upper']]
    fail=[]
    n=len(intervals)
    for a,b in combinations(keep,2):
        if b['lower']>a['upper']:
            fail.append(dict(test='nonincreasing',hz=[a['f'],b['f']],
                     excess=b['lower']-a['upper']))
    def triple(a,b,c,endpoint):
        # g_a < g_b < g_c. By monotonicity D_a >= D_c. Maximize
        # the right side by minimizing theta=(g_b-g_a)/(g_c-g_a).
        if c['lower']>a['upper']:
            return
        theta=0.
        if b['lo']>a['hi'] and c['hi']<inf:
            theta=(b['lo']-a['hi'])/(c['hi']-a['hi'])
        L,R=a['upper'],min(c['upper'],a['upper'])
        for key,val in [('convex',(1-theta)*L+theta*R),
                        ('log_convex',L**(1-theta)*R**theta)]:
            if b['lower']>val:
                fail.append(dict(test=key,hz=[a['f'],b['f'],c['f']],
                          zero_gap_extension=endpoint,middle_deficit_min=b['lower'],
                          upper_from_endpoints=val,excess=b['lower']-val))
    for a,b,c in combinations(keep,3):
        triple(a,b,c,False)
    # Derived consequence, separate from the predeclared measured triples.
    # With no dark interval the maximum allowed deficit is still one.
    for b,c in combinations(keep,2):
        triple(dict(f=None,hi=0.,lo=0.,lower=0.,upper=1.),b,c,True)
    return dict(out_of_range=invalid,all_points=n,
            bars_absent=[x['hz'] for x in rows if x['sem'] is None],violations=fail)


def run(folder):
    data=read(folder/'ama.pdf')
    out=dict(source=LINK,pdf_sha256=PDF,figure='5f',pulse_s=PULSE,
             assumed_ratio='peak50/peak1',pool='AMA',**data)
    out['checks']={k:{mode:shape(r,mode) for mode in
                     ('centres','plot','bars_and_plot','bars_vertical_only')}
                   for k,r in data['curves'].items()}
    (folder/'ama.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
    print(json.dumps(out,allow_nan=False))


if __name__=='__main__':
    run(Path(sys.argv[1]))
