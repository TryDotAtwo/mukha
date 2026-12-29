"""One chemical relay from rest. Read the passive component before any target reset."""
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path
import sys

from .passive_recruitment import (A,B,C,REFRACTORY,DELAY,ceil64,spaced_impulse_supremum,
                                  Anatomy,GRAPH_ID,chemistry,assign,motor_roster)
from .thermal_escape_replay import THRESHOLD,REST,RESET


class Recharge:
    """Longest required accumulation is set by the incoming weights, not a time cap."""
    def __init__(self):
        self.d=REFRACTORY+1
        self.cap,self.phase=spaced_impulse_supremum(self.d)
        if REST!=RESET or THRESHOLD<=REST:
            raise ValueError('expected reset to rest below threshold')
        self.gap=Fraction(THRESHOLD)-Fraction(REST)
        self.a,self.b,self.c=map(Fraction,(A,B,C))
        self.v,self.g=Fraction(0),Fraction(1)
        self.best=[Fraction(0)]

    def first(self,w):
        # Independently allow synchronous excitation and no inhibition.
        if w*self.cap<=self.gap:
            return None
        while w*self.best[-1]<=self.gap:
            k=len(self.best)
            self.v,self.g=self.a*self.v+self.c*self.g,self.b*self.g
            self.best.append(max(self.best[-1],self.v+self.best[max(0,k-self.d)]))
        lo,hi=0,len(self.best)-1
        while hi-lo>1:
            mid=(lo+hi)//2
            if w*self.best[mid]>self.gap:
                hi=mid
            else:
                lo=mid
        return hi


@lru_cache(maxsize=None)
def peak(spacing):
    return spaced_impulse_supremum(spacing)[0]


def measure(root,previous):
    a=Anatomy(root,root/'status.csv')
    m=previous['model']
    spec,labels,lock=chemistry(a,root)
    gain,_=assign(a,root,spec,labels,lock,m['unit_profile'])
    motor=motor_roster(a,'R')
    charge=Recharge()
    if (m['graph']!=GRAPH_ID or m['roster']!=motor or m['chemistry']!=lock or
            [A,B,C]!=m['coefficients'] or charge.d!=m['spacing'] or
            charge.phase!=m['peak_lag_mod_spacing'] or ceil64(charge.cap)!=m['unit_span']
            or m['per_contact_mv']!=spec['weight_mv_per_contact'] or DELAY!=m['arrival_delay']):
        raise ValueError('different point model or first envelope')
    targets=motor['main']+motor['accessory']

    def weight(x,n):
        return Fraction(n*float(gain[a.lookup[x]]))

    def link(x,e,n):
        return dict(source=x,kind=a.kind[x],edge=e,contacts=n,weight=float(weight(x,n)))

    # Scan each relevant incoming row once. Keep even zero-weight links.
    names=('knee','named','chordotonal')
    combined=set().union(*(m['pools'][name]['sources'] for name in names))
    endings={y:[(x,e,n) for x,e,n in a.inputs(y) if x!=y] for y in targets}
    via={z:[link(x,e,n) for x,e,n in a.inputs(z) if x in combined]
         for z in set(x for row in endings.values() for x,e,n in row)}
    cases={}
    for name in names:
        direct=m['pools'][name]
        force=set(direct['sources'])
        middle={}
        for z,edges in via.items():
            if z in force:
                continue
            rows=[q for q in edges if q['source'] in force]
            if not rows:
                continue
            w=sum((max(Fraction(e['weight']),0) for e in rows),Fraction(0))
            first=charge.first(w)
            middle[z]=dict(kind=a.kind[z],inputs=rows,
                max_from_rest_mv=ceil64(w*charge.cap),
                earliest_from_afferent_emission=None if first is None else DELAY+first,
                min_spacing=None if first is None else REFRACTORY+first)
        records={}
        for y in targets:
            plus={}
            minus={}
            paths=[]
            for z,e,n in endings[y]:
                if z in force:
                    d=charge.d
                elif z in middle:
                    d=middle[z]['min_spacing']
                else:
                    continue
                w=weight(z,n)
                h=abs(w)*peak(d) if d is not None else Fraction(0)
                paths.append(dict(**link(z,e,n),direct=z in force,max_magnitude_mv=ceil64(h)))
                if h:
                    (plus if w>0 else minus)[z]=h
            v=sum(plus.values(),Fraction(0))
            ref=direct['targets'][str(y)]['span_mv']
            raw=sum((plus.get(x,0)+minus.get(x,0) for x in force),Fraction(0))
            if ceil64(raw)!=ref:
                raise ArithmeticError(('direct component',y))
            required={}
            for kind,source in previous['classes'].items():
                required[kind]={}
                for speed,record in source['by_speed'].items():
                    if int(speed)>=0:continue
                    need=Fraction(record['mean_mv'][0])
                    required[kind][speed]=dict(unexcluded=v>=need,required_relays=[
                        z for z,w in plus.items() if z not in force and v-w<need<=v])
            records[y]=dict(pool='main' if y in motor['main'] else 'accessory',paths=paths,
                         positive_mv=ceil64(v),inhibitory_magnitude_mv=ceil64(sum(minus.values(),Fraction(0))),
                         comparison=required)
        cases[name]=dict(relays=middle,voltage=records)
    return dict(graph=GRAPH_ID,dt_ms=m['dt_ms'],unit_profile=m['unit_profile'],cases=cases,
                first_stimulus='afferent emission at zero allowed',tonic=False,
                scope='linear unreset target, direct and one point relay only',
                recovery_prefix_last=len(charge.best)-1,evoked_response_proved=False)


if __name__=='__main__':
    x=measure(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_text()))
    Path(sys.argv[3]).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
    print('PREFIX',x['recovery_prefix_last'])
    for key,case in x['cases'].items():
        good={z:q for z,q in case['relays'].items() if q['min_spacing']}
        print(key,len(good),'of',len(case['relays']))
        for y,v in case['voltage'].items():
            if v['positive_mv']>0:
                print(y,v['pool'],round(v['positive_mv'],4),round(v['inhibitory_magnitude_mv'],4),
                      [(q['source'],q['kind'],round(q['max_magnitude_mv'],3))
                        for q in v['paths'] if not q['direct'] and q['weight']>0 and q['max_magnitude_mv']])
