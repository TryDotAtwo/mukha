"""Choose only the execution of the same molecular eye.

One sample is a matched pair on a host, including preparation. Forecast
only the *difference* in wall time beyond its measured length. The CPU
outside the eye is common to both actions. A conditional projection of
retinal cost is not a performance guarantee at later adaptation levels.
"""
from dataclasses import asdict
from fractions import Fraction
import json
import os
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter_ns

import numba
import numpy as np
from .decisions import Decisions
from .threshold_graph import free_bytes
from reference.grouped_vistrans import DT


def available_lanes():
    n=len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 1
    root=Path('/sys/fs/cgroup')
    if (root/'cpu.max').is_file():
        quota,period=(root/'cpu.max').read_text().split()
        if quota!='max':
            n=min(n,(int(quota)+int(period)-1)//int(period))
    return n


def workload(eye):
    return dict(architecture=platform.machine(),lanes=min(available_lanes(),len(eye.cells)),
                python=list(sys.version_info[:2]),numpy=np.__version__,numba=numba.__version__,
                cells=len(eye.cells),sites=eye.vision.sites,white_rate=eye.white,dt_s=DT,
                law='ordered-ssa-strict-l2-v1')


def line(record,mode):
    """Cold wall intercept and marginal eye cost in ns per tick."""
    obs=record['paired']
    run=obs['runs'][mode]
    segment=run['segments'][-1]
    span=obs['end']-obs['start']
    warm=segment['end']-segment['start']
    if (segment['end']!=obs['end'] or not 0<warm<span or
            run['execution']['execution']!=mode or
            run['arrays']['fields']!=obs['host_terminal'] or
            [x['fields'] for x in run['traces']]!=obs['host_traces'] or
            not min(obs['host_terminal'],*obs['host_traces'])>0 or
            not run['wall_ns']>=run['step_ns']>=segment['retina_ns']>0 or
            not run['rss_kib']>0):
        raise ValueError('not a measured, matched execution')
    rate=Fraction(segment['retina_ns'],warm)
    # The entire observed setup imbalance (including staging) is charged
    # to the actual arm. Never credit negative cold time.
    return max(0,run['wall_ns']-span*rate),rate


def choose(records,remaining,first,observation=None):
    """A paid observation must be the first useful reference segment.

    Potential partitions lie only between distinct observed costs. Select
    one conditional on reducing predicted loss. An unsupported length
    or a single empirical outcome buys no extra work.
    A switch charges batch setup in full, even if inputs are already staged.
    """
    if not 0<first<=remaining:
        raise ValueError('invalid remaining session')
    rows=[]
    screens=[]
    for r in records:
        pair=r['paired']
        base,fast=(line(r,m) for m in ('reference','batch'))
        price=lambda z,k: z[0]+z[1]*k
        now=dict(reference=price(base,remaining),batch=price(fast,remaining))
        # No duplicate tick, trace or clock read for this screen.
        first_row=pair['runs']['reference']['segments'][0]
        later=remaining-first
        if later and first_row['end']-first_row['start']==first:
            then=dict(reference=later*base[1],batch=price(fast,later))
            screens.append((first_row['retina_ns'],now['reference']-then['reference'],then))
        rows.append((r['origin'],now,{}))
    cuts={}
    if screens and len(screens)==len(rows):
        times=sorted({a for a,b,c in screens})
        for left,right in zip(times,times[1:]):
            threshold=Fraction(left+right,2)
            test='first_required_segment@'+str(threshold)
            cuts[test]=threshold
            for (_,_,plans),(x,cost,then) in zip(rows,screens,strict=True):
                plans[test]=(x>threshold,cost,then)
    d=Decisions(rows)
    choice=d.choose(preferred='reference')
    test=choice.next_observation
    if observation is not None:
        if test is None or type(observation) is not int or observation<=0:
            raise ValueError('unexpected timing screen')
        choice=d.condition(test,observation>cuts[test]).choose(preferred='reference')
    return choice,cuts.get(test)


def report(decision):
    return {k:str(v) if isinstance(v,Fraction) else v for k,v in asdict(decision).items()}


class EyePlan:
    def __init__(self,eye,folder,ticks,first,reserve,requested):
        start=perf_counter_ns()
        self.records=[]
        self.remaining=ticks
        self.first=first
        self.pending=False
        self.requested=requested
        self.details=dict(requested=requested,decisions=[])
        self.mode=requested
        if requested=='auto':
            key=workload(eye)
            self.details['workload']=key
            # The local file can extend the shipped observations on other
            # machines. Do not use the animal, pose, graph name or outcome.
            paths=[Path(__file__).with_name('eye_timings.json'),Path(folder)/'eye_timings.json']
            rows=[r for p in paths if p.is_file() for r in json.loads(p.read_text())
                  if r['workload']==key]
            available=free_bytes()
            resident=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # Prefer the live resident set to the process high-water mark.
            if Path('/proc/self/statm').is_file():
                resident=int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')//1024
            self.details['free_bytes']=available
            self.details['reserve_bytes']=reserve
            # Memory high-water samples are estimates, not ceilings on future
            # chemical classes. Do not drop the slow/high-memory rows to win.
            if rows and available is not None:
                peak=max(r['paired']['runs']['batch']['rss_kib'] for r in rows)
                if available>=reserve+max(0,peak-resident)*1024:
                    self.records=rows
            self.details['initial_classes']=sum(c.n for c in eye.cells)
            self.details['origins']=[r['origin'] for r in self.records]
            d,cutoff=choose(self.records,ticks,first)
            self.details['decisions'].append(report(d))
            self.pending=d.next_observation is not None
            self.mode='reference' if self.pending else d.action or 'reference'
            if self.pending:
                self.details['threshold_ns']=str(cutoff)
        self.details['selection_ns']=perf_counter_ns()-start

    def observed(self,elapsed):
        if not self.pending:
            return self.mode
        start=perf_counter_ns()
        d,_=choose(self.records,self.remaining,self.first,elapsed)
        self.details['decisions'].append(report(d))
        self.mode=d.action or 'reference'
        self.pending=False
        self.details['selection_ns']+=perf_counter_ns()-start
        return self.mode
