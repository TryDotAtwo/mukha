"""Read the published *vector* means of Gorko Fig. 1h,i, not individual flies."""
from hashlib import sha256
import json
from pathlib import Path
import statistics
import sys
from urllib.request import urlopen

import pymupdf as fitz


URL='https://faculty.washington.edu/tuthill/docs/gorko%202024.pdf'
PIN='20bd67cf19d82e56e2c7eca1a465ac553d7f6c94ecfb4fa4f11d22dc69b2ad7a'
# Order and labels from Fig.1, positive angular velocity is head down.
PANELS={'initial_up':(545,546,547,544,21),'initial_down':(548,549,550,550,11)}
STIM_MS=300.
EARLY_MS=80.  # Extended Data Fig. 4a


def curves(d):
    parts=[]
    for shape,p,q in d['items']:
        if shape!='l' or p.x>=q.x:raise ValueError('expected line series in time order')
        if not parts or p!=parts[-1][-1]:parts.append([p])
        parts[-1].append(q)
    return parts


def integrate(samples,left,right):
    # Clip the printed piecewise linear path, including partial endpoint intervals.
    total=covered=0.
    for (t,v),(u,w) in zip(samples,samples[1:]):
        a,b=max(t,left),min(u,right)
        if a<b:
            total+=(b-a)*(v+((a+b)/2-t)*(w-v)/(u-t))
            covered+=b-a
    return dict(deg=total/1000,coverage_ms=covered)


def panel(ds,key):
    grey,black,vaxis,haxis,n=PANELS[key]
    means,=curves(ds[black])
    trials=curves(ds[grey])
    if len(trials)!=n:raise ValueError('caption and path counts')
    # In panel i both axes share a drawing. Match ticks to the
    # vertical spine, excluding the horizontal time baseline.
    spine,=[u.x for s,u,v in ds[vaxis]['items'] if v.x==u.x and v.y<u.y and u.y-v.y==
            max(a.y-b.y for _,a,b in ds[vaxis]['items'] if a.x==b.x)]
    y_ticks=sorted(u.y for s,u,v in ds[vaxis]['items'] if u.x==spine and v.x>u.x and u.y==v.y)
    # Tick labels on shared ordinate are 200,100,0,-100 degrees/second.
    if len(y_ticks)!=4:raise ValueError('ordinate')
    y0=y_ticks[2]
    px=(y_ticks[3]-y_ticks[0])/300.
    axis=[u.x for s,u,v in ds[haxis]['items'] if u.x==v.x and u.x>spine and v.y<u.y]
    if len(axis)!=3:raise ValueError('abscissa')
    left,on,off=sorted(axis)
    def convert(path):
        return [(STIM_MS*(p.x-on)/(off-on),(y0-p.y)/px) for p in path]
    trace=convert(means)
    errors=[]
    widths=[]
    for j,point in enumerate(means):
        values=[row[j].y for row in trials if j<len(row)]
        errors.append(abs(statistics.fmean(values)-point.y)/px)
        widths.append(len(values))
    # One printed gray path can end early. Check the complete portion
    # against the printed mean and keep the tail unfilled.
    if any(p.x!=means[j].x for row in trials for j,p in enumerate(row)):
        raise ValueError('different time coordinates')
    count=min(map(len,trials))
    pre=integrate(trace,trace[0][0],0)
    out={}
    for duration in [EARLY_MS,STIM_MS]:
        m=integrate(trace,0,duration)
        v=pre['deg']*1000/pre['coverage_ms']
        complete=[integrate(convert(row),0,duration)['deg'] for row in trials
                  if row[-1].x>=on+duration*(off-on)/STIM_MS]
        out[str(int(duration))]=dict(**m,constant_prevelocity_subtracted_deg=m['deg']-v*m['coverage_ms']/1000,
            fully_drawn_trials=len(complete),fully_drawn_mean_deg=statistics.fmean(complete))
    return dict(trials=n,points=len(means),minimum_visible_trials=min(widths),
        grid_start_ms=trace[0][0],grid_end_ms=trace[-1][0],
        axis_y_tick_residual_deg_s=max(abs((y0-y)/px-r) for y,r in zip(y_ticks,(200,100,0,-100))),
        full_visibility_end_ms=trace[count-1][0],full_visibility_error_deg_s=max(errors[:count]),
        visible_mean_disagreement_deg_s=max(errors),pre_mean_deg_s=1000*pre['deg']/pre['coverage_ms'],
        response=out,peak_deg_s=max(v for t,v in trace if t>=0),trough_deg_s=min(v for t,v in trace if t>=0))


def run(src):
    pdf=Path(src).read_bytes() if src else urlopen(URL,timeout=120).read()
    if sha256(pdf).hexdigest()!=PIN:raise ValueError('different PDF, review the layout')
    with fitz.open(stream=pdf,filetype='pdf') as f:
        page=f[1]
        ds=page.get_drawings()
        if 'Positive angular velocity indicates downward head movement' not in ' '.join(page.get_text().split()):
            raise ValueError('direction')
        obs={name:panel(ds,name) for name in PANELS}
    u,d=obs.values()
    contrast={}
    for time in u['response']:
        a,b=u['response'][time],d['response'][time]
        contrast[time]={}
        for field in ('deg','constant_prevelocity_subtracted_deg'):
            x,y=a[field],b[field]
            contrast[time][field]=dict(up_minus_down=x-y,minimax_shared_response_error_deg=abs(x-y)/2,
                                        opposite=x*y<0)
    result=dict(source=URL,sha256=PIN,figure='1h,i',positive='pitch down',
        stimulus='bilateral CvN7 optogenetic',panels=obs,contrast=contrast,
        unit='printed mean trajectory across trials',raw_fly_ids=False,
        interpretation='integral of angular velocity component, not a fitted torque or an Euler displacement')
    print(json.dumps(result,allow_nan=False))


if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else None)
