"""Direct passive knee feedback and signed changes in right flexor voltage.

This is an envelope for a component, never an estimate of synaptic gain.
"""
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
from statistics import fmean

import numpy as np

from .leg_sources import annotation
from .point_frontier import chemistry
from .pitch_response import assign
from .refire_access import motor_roster
from .resident_pilot import RIGHT_KNEE_AFFERENT_BODY
from .thermal_escape_replay import A,B,C,REFRACTORY,DT_MS,DELAY
from .vs_visual_population import Anatomy,GRAPH_ID


def spaced_impulse_supremum(d=REFRACTORY+1):
    """Ideal recurrence with the runtime's binary64 coefficients as rationals.

    A−B>0. The first difference of the impulse changes sign at most once.
    In the lag list of a fixed number of impulses, close any internal gap
    larger than spacing. When the impulse before the gap is on the rising
    side, shift the whole younger prefix toward larger lags by one.
    Otherwise shift the older suffix toward smaller lags by one.
    Either change preserves spacing without reducing the sum. Extend
    the resulting arithmetic progression to all positive lags of that
    residue. The zero lag is ineffective and there is no prehistory limit.
    """
    a,b,c=map(Fraction,(A,B,C))
    if not 0<b<a<1 or c<=0:
        raise ValueError('need a positive unimodal passive kernel')
    # The packed sum has the same two-exponential form. Its forward
    # difference changes from positive to nonpositive at most once.
    if d<=0:
        raise ValueError('positive emission spacing required')
    u=1/(1-a**d)
    v=1/(1-b**d)
    l,r=1,d
    while l<r:
        m=(l+r)//2
        if v*(1-b)*b**m>u*(1-a)*a**m:
            l=m+1
        else:
            r=m
    return c/(a-b)*(a**l*u-b**l*v),l


def ceil64(x):
    y=float(x)
    return math.nextafter(y,math.inf) if y<x else y


def spans(root):
    a=Anatomy(root,root/'status.csv')
    spec,labels,lock=chemistry(a,root)
    units,_=assign(a,root,spec,labels,lock,'no_current')
    assignments=motor_roster(a,'R')
    candidates=sorted(assignments['main']+assignments['accessory'])
    nerves=annotation(root)
    proln={b for b,r in nerves.items() if r['rootSide']=='R'}
    sources={'knee':{RIGHT_KNEE_AFFERENT_BODY},
             'named':{b for b in proln if a.kind[b] in ('SNpp39','SNpp41','SNpp50','SNpp51')},
             'chordotonal':{b for b in proln if nerves[b]['subclass']=='chordotonal organ'},
             'whole_nerve':proln}
    if not sources['knee']<=sources['named'] or not sources['chordotonal']:
        raise ValueError('missing afferent class')
    h,j=spaced_impulse_supremum()
    full=spec['weight_mv_per_contact']
    if np.max(np.abs(units))>full:
        raise ValueError('weight envelope needs revision')
    links={}
    pools={}
    for y in candidates:
        links[y]=[dict(source=x,source_type=a.kind[x],edge=e,contacts=n,
                       signed_mv_per_contact=float(units[a.lookup[x]]))
                  for x,e,n in a.inputs(y) if x in proln]
    for name,ids in sources.items():
        projected={}
        for y in candidates:
            edges=[e for e in links[y] if e['source'] in ids]
            # Simulated delivery multiplies the unit by the edge multiplicity.
            def weight(unit):
                return sum(Fraction(abs(unit(e)*e['contacts'])) for e in edges)
            projected[y]=dict(pairs=len(edges),contacts=sum(e['contacts'] for e in edges),
                span_mv=ceil64(h*weight(lambda e:e['signed_mv_per_contact'])),
                magnitude_only_mv=ceil64(h*weight(lambda e:full)))
        pools[name]=dict(sources=sorted(ids),targets=projected,
            max_by_profile={k:max(v[k] for v in projected.values())
                            for k in ('span_mv','magnitude_only_mv')})
    return dict(graph=GRAPH_ID,pairs=len(a.src),size=len(a.ids),chemistry=lock,
                per_contact_mv=full,unit_profile='no_current',
                dt_ms=DT_MS,spacing=REFRACTORY+1,arrival_delay=DELAY,
                peak_lag_mod_spacing=j,unit_span=ceil64(h),coefficients=[A,B,C],
                roster=assignments,direct_links=links,pools=pools)


def nearest_zero(lo,hi):
    return max(0.,lo,-hi)


def compare(result,observations):
    from .azevedo_psp import PDF
    if observations['pdf_sha256']!=PDF:
        raise ValueError('unexpected source')
    classes={}
    for kind,paths in observations['paths'].items():
        group={}
        for t,speed in enumerate(observations['nominal_dps']):
            points=[p['mv'][t] for p in paths]
            signed_mean=[fmean(z) for z in zip(*points,strict=True)]
            closest=[nearest_zero(lo,hi) for lo,_,hi in points]
            limits={}
            for label,pool in result['pools'].items():
                limits[label]={}
                for profile,bound in pool['max_by_profile'].items():
                    outside=[x>bound for x in closest]
                    n=sum(outside)
                    limits[label][profile]=dict(paths_exceeding=n,
                        all_exceed=all(outside),exceeding_after_one_deletion=[n-max(outside),n-min(outside)],
                        drawn_mean_exceeds=nearest_zero(signed_mean[0],signed_mean[-1])>bound)
            group[speed]=dict(mean_mv=signed_mean,smallest_magnitude_mv=min(closest),comparison=limits)
        classes[kind]=dict(drawn=len(paths),legend=observations['legend_n'][kind],
            distinct_central_vectors=len({tuple(v[1] for v in z['mv']) for z in paths}),by_speed=group)
    return dict(classes=classes,model=result,reference=observations,
        scope='direct linear voltage component, no altered resets, no relay or biological gain inferred',
        full_neural_run=False)


if __name__=='__main__':
    result=spans(Path(sys.argv[1]))
    report=compare(result,json.loads(Path(sys.argv[2]).read_text()))
    Path(sys.argv[3]).write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    print(result['unit_span'],[(k,len(p['sources']),p['max_by_profile']) for k,p in result['pools'].items()])
    for k,v in report['classes'].items():
        print(k,v['drawn'],v['legend'],v['distinct_central_vectors'])
        for speed,m in v['by_speed'].items():
            print(speed,*[round(x,3) for x in m['mean_mv']],round(m['smallest_magnitude_mv'],3),
                  [x['magnitude_only_mv']['paths_exceeding'] for x in m['comparison'].values()])
