"""High-flux reference, exact labelled sites under common within-tick Vm,ns.

Conditioned on the optical stream a site is independent of every other
site until the next voltage update. Stable sort by site preserves within-site
arrival order and multiplicity. No proportional downsampling of sites.
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit

from .absorbed_photons import Receptor, membrane, tick_input
from .grouped_vistrans import (reaction_terms, DT, EPS, LA, _FIRST_INDEX, _FIRST_DELTA,
                                _SECOND_INDEX, _SECOND_DELTA, _SELECTION_ORDER)

_terms=njit(reaction_terms)


@njit
def _event(x,code):
    i=_FIRST_INDEX[code]
    j=_SECOND_INDEX[code]
    x[i]+=_FIRST_DELTA[code]
    if j:x[j]+=_SECOND_DELTA[code]
    if x[i]<0 or x[i]>65535 or (j and (x[j]<0 or x[j]>65535)):
        raise ArithmeticError('reaction leaves supported integer domain')


@njit
def _sites(population,voltage,ns,offsets,sites,chem):
    k=0
    opened=0
    for i in range(len(population)):
        x=population[i]
        t=0.
        while True:
            incident=k<len(sites) and sites[k]==i
            end=offsets[k] if incident else DT
            if end<t:raise ValueError('inverted subinterval')
            if end>t:
                while True:
                    s,branches=_terms(x,voltage,ns,0.)
                    if s<0 or not math.isfinite(s) or x[5]*5.5353e-4>.5 or x[6]>25 or x[1]+x[2]+x[3]>50:
                        raise ArithmeticError('invalid chemistry')
                    wait=-math.log(1.-chem.random())/(LA+s)
                    if wait>end-t:break
                    t+=wait
                    residue=(1.-chem.random())*s
                    if residue>EPS:
                        for j in range(len(_SELECTION_ORDER)):
                            residue-=branches[j]
                            if residue<=EPS:
                                _event(x,_SELECTION_ORDER[j])
                                break
            if not incident:break
            _event(x,13)
            k+=1
            t=end
        opened+=x[6]
    if k!=len(sites):raise AssertionError('unconsumed optical events')
    return opened


def ordered(events):
    times=np.fromiter((t for t,i in events),float,count=len(events))
    sites=np.fromiter((i for t,i in events),np.int64,count=len(events))
    order=np.argsort(sites,kind='stable')
    return times[order],sites[order]


class Labelled:
    """Expand a histogram at a named boundary, with a new independent chemical RNG.

    This preserves the transition law for exchangeable sites, not the sample
    path of an ongoing histogram solver. It is not a bitwise resume operation.
    """
    def __init__(self,parent,stream):
        source=Receptor.restore(parent)
        self.population=np.repeat(np.asarray(list(source.population),np.int64),
                                  list(source.population.values()),axis=0)
        self.state=source.state
        self.light=source.light
        self.tick=source.tick
        self.chemistry=np.random.Generator(np.random.PCG64(stream))
        self.valid=True

    def advance(self,tick,rate_s,*,tonic=None):
        if not self.valid or tick!=self.tick:raise ValueError('invalid labelled clock')
        self.valid=False
        events=tick_input(self.light,rate_s,len(self.population))
        times,sites=ordered(events)
        opened=_sites(self.population,self.state[0],self.state[-1],times,sites,self.chemistry)
        self.state=membrane(self.state,opened,tonic=tonic)
        self.tick+=1
        self.valid=True
        return events,opened
