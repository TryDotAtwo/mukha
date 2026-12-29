"""Transfer envelope for Aso et al. 2019 equations 1-3. Never drives the pilot.

Time is in seconds. A segment specifies activity, not a light command, spike
count, dopamine concentration, choice model or signed contribution to motion.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys

ASO='https://doi.org/10.7554/eLife.49257'
HIGE='https://pmc.ncbi.nlm.nih.gov/articles/PMC4674068/#F3'
# Reported per-minute constants converted once at the source boundary.
A=(4.3/60,.96/60)
B=(.26/60,.16/60)
TAU=(30.,600.)
BG=(.0027/60,.0016/60)
# Hige Fig 3D mean, SEM. These are reference observables, not fit inputs.
CHARGE_LOSS=.90
SEM=.037
CS=1.
FLASH=.001
COUNT=4
FREQUENCY=2.
SPAN=(COUNT-1)/FREQUENCY+FLASH
ONSET=.2
LAST_END=ONSET+SPAN
# Backward odor begins 0.5 s after the last pulse, measured from its onset.
LAST_TO_ODOR=.5
INTERVAL=25.
READ=(10.,120.,150.)


@dataclass(frozen=True)
class State:
    drive: float=0.
    expressed: float=0.

    def step(self,seconds,rate,target,tau):
        """Solve z'=rate*(target-z), tau*y'=z-y with continuous y."""
        if (not all(math.isfinite(x) for x in (seconds,rate,target,tau)) or
                rate<0 or tau<=0 or seconds<0 or not 0<=target<=1):
            raise ValueError('segment')
        u=1./tau
        a=math.exp(-rate*seconds)
        b=math.exp(-u*seconds)
        # Stable at coincident rates and on both sides. The same source
        # coefficient applies until the next change of the binary inputs.
        delta=abs(rate-u)
        area=seconds if not delta else -math.expm1(-delta*seconds)/delta
        factor=u*max(a,b)*area
        return State(self.drive+(target-self.drive)*(-math.expm1(-rate*seconds)),
                     self.expressed*b-target*math.expm1(-u*seconds)+(self.drive-target)*factor)


def epoch(states,duration,rate,target):
    return tuple(s.step(duration,r,target,t) for s,r,t in zip(states,rate,TAU,strict=True))


def observe(states):
    d,n=states
    return dict(d=d.drive,n=n.drive,D=d.expressed,N=n.expressed,
                dopamine_only=1-d.expressed,nitric_oxide_only=1+n.expressed,
                both=(1-d.expressed)*(1+n.expressed))


def course(kc,dan,write):
    """Both intervals are half-open in seconds. Silence precedes the first cue."""
    windows=[x for x in (kc,dan) if x is not None]
    times=sorted(set(t for interval in windows for t in interval))
    s=(State(),State())
    overlap=0.
    for x,y in zip(times,times[1:]):
        active=lambda w: w is not None and w[0]<=x<w[1]
        if write and active(dan):
            paired=active(kc)
            if paired:
                overlap+=y-x
            s=epoch(s,y-x,A if paired else B,float(paired))
        else:
            s=epoch(s,y-x,(0.,0.),0.)
    return s,times[-1],overlap


def max_loss(active_seconds):
    return -math.expm1(-A[0]*active_seconds)


def compare():
    # A common observation time and a separate fixed lag after the last
    # input. Comparing on a common clock leaves the traces different ages.
    zero=(0.,CS)
    forward=(ONSET,LAST_END)
    reverse_start=-(COUNT-1)/FREQUENCY-LAST_TO_ODOR
    reverse=(reverse_start,reverse_start+SPAN)
    unpaired=(INTERVAL,INTERVAL+SPAN)
    conditions=dict(paired=(zero,forward,True),reverse=(zero,reverse,True),
                    unpaired=(zero,unpaired,True),odor_only=(zero,None,True),
                    teacher_only=(None,forward,True),induction_off=(zero,forward,False),
                    simultaneous_full_odor=(zero,zero,True))
    answers={}
    for label,bg in [('as_listed',BG),('swapped',BG[::-1]),('quiet',(0.,0.))]:
        runs={}
        for name,(kc,dan,write) in conditions.items():
            state,stop,duration=course(kc,dan,write)
            def after(delay):
                return observe(epoch(state,delay,bg,0.))
            # Hige-relative end-of-sequence clock. The DAN-relative clock
            # uses the end of its interval. With no DAN, use CS offset.
            end_us=dan[1] if dan else stop
            clocks=dict(after_protocol={t:after(t) for t in READ},
                        after_us_or_lone_cs={t:after(t+end_us-stop) for t in READ},
                        common={t:after(unpaired[1]+t-stop) for t in READ})
            for clock in clocks.values():
                for v in clock.values():
                    if duration==0 and v['both']!=1:
                        raise ArithmeticError(('spurious effect',name))
                    if duration and not (0<=v['D']<=max_loss(duration) and
                                         0<=v['N']<=-math.expm1(-A[1]*duration)):
                        raise ArithmeticError(('outside envelope',name,v))
            runs[name]=dict(kc=kc,dan=dan,writing=write,overlap_s=duration,
                            at_end=observe(state),clocks=clocks)
        answers[label]=dict(da_no_background_per_s=bg,conditions=runs)
    return answers

def readout(graph,selection):
    import numpy as np
    from .visual_contact_access import checked, PAIRS_SHA, GRAPH_ID
    from .vs_visual_population import Anatomy
    a=Anatomy(graph,graph/'status.csv')
    with np.load(checked(selection,PAIRS_SHA),allow_pickle=False) as f:
        e,x,y,s,n=(f[k] for k in ('edge_ids','pre','post','selected_contacts','total_contacts'))
    if (np.any(e[1:]<=e[:-1]) or np.any(s<=0) or np.any(s>n) or
            not np.array_equal(x,a.src[e]) or not np.array_equal(n,a.weights[e]) or
            not np.array_equal(y,np.searchsorted(a.ptr[1:],e,side='right'))):
        raise ValueError('partition endpoints')
    chosen=dict(zip(e,map(int,s),strict=True))
    groups={}
    for row in np.unique(y):
        b=int(a.ids[row])
        if a.kind[b]!='MBON11':
            raise ValueError('unexpected cell')
        totals={}
        for body,j,count in a.inputs(b):
            kind=a.kind[body] or ''
            if not kind.startswith('KC'):
                continue
            for key in ('all_KC',kind):
                z=totals.setdefault(key,dict(contacts=0,selected=0,inputs=0,max_fraction=0.))
                z['contacts']+=count
                z['inputs']+=1
                z['selected']+=chosen.get(j,0)
                z['max_fraction']=max(z['max_fraction'],chosen.get(j,0)/count)
        for key,v in totals.items():
            f=v['selected']/v['contacts']
            v['equal_per_contact']=f
            v['one_second_mean_loss_bound']=f*max_loss(CS)
            v['one_second_best_single_loss_bound']=v['max_fraction']*max_loss(CS)
        groups[b]=totals
    if sum(g['all_KC']['selected'] for g in groups.values())!=int(s.sum()):
        raise ValueError('non-KC selected as presynaptic source')
    return dict(graph=GRAPH_ID,selection=PAIRS_SHA,targets=groups,selected_pairs=len(e),
                selected_contacts=int(s.sum()))


def run(graph,selection):
    # Since w >= 1-D and D <= 1-exp(-A_D * overlap), the bound holds
    # independently of the background subscript order or probe time.
    overlap={'odor':CS,'charge_window':1.4,'through_last_flash':LAST_END}
    bounds={k:dict(seconds=t,maximum_loss=max_loss(t),
                   required_additional_fractional_loss=1-(1-CHARGE_LOSS)/math.exp(-A[0]*t))
            for k,t in overlap.items()}
    return dict(model=ASO,reference=HIGE,source_mean_loss=CHARGE_LOSS,source_sem=SEM,
                source_cells=5,A_per_s=A,B_per_s=B,expression_s=TAU,
                min_overlap_s_for_drawn_mean=-math.log1p(-CHARGE_LOSS)/A[0],
                envelope=bounds,course=compare(),mask=readout(graph,selection),
                one_second_transfer_reaches_observed_mean=max_loss(CS)>=CHARGE_LOSS,
                empirical_fit=False,actual_kc_dan_overlap_known=False,flight_run=False)


if __name__=='__main__':
    graph,partition,dest=map(Path,sys.argv[1:])
    result=run(graph,partition)
    dest.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print('bounds',result['envelope'],result['min_overlap_s_for_drawn_mean'])
    for key,g in result['mask']['targets'].items():
        print(key,[(k,r['contacts'],r['selected'],r['max_fraction']) for k,r in g.items()])
    for label,row in result['course'].items():
        s=row['conditions']['paired']['clocks']['after_protocol']
        print(label,{t:q['both'] for t,q in s.items()})
