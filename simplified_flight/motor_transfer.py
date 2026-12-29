"""Partial identification of a motor command. No inference from flight success.

The saturating hypothesis assumes fixed timing, a gain per motor unit and
one survival per muscle per tick. Excitation precedes actuator integration.
"""
from fractions import Fraction
import math
from dataclasses import dataclass
from .cockpit import DT_S


def interval(value):
    lo,hi=value
    if (any(type(x) not in (float,int) for x in value) or not 0<=lo<=hi<=1):
        raise ValueError('expected ordered normalized bounds')
    return float(lo),float(hi)


def overlap(a,b):
    lo,hi=max(a[0],b[0]),min(a[1],b[1])
    if hi<lo:
        raise ValueError('independent observation contradicts assumed twitch')
    return lo,hi


def outward(lo,hi):
    """Enclose two nonnegative exact fractions using binary64 endpoints."""
    a,b=float(lo),float(hi)
    return interval((math.nextafter(a,0.) if a>lo else a,
                     math.nextafter(b,1.) if b<hi else b))


def survival_bounds(ratio,n):
    """Take the positive nth root in [0,1] with outward rounding."""
    if n==1:
        return ratio
    def root(x):
        if x in (0.,1.):
            return x,x
        a,b=0.,1.
        while True:
            m=(a+b)/2
            if m==a or m==b:
                return a,b
            v=Fraction(m)**n
            if v==x:
                return m,m
            if v<x:
                a=m
            else:
                b=m
    return root(ratio[0])[0],root(ratio[1])[1]


def quotient(numerator,denominator):
    """Enclose q in [0,1] such that numerator=q*denominator, including 0/0."""
    lo,hi=numerator
    a,b=denominator
    if lo>b:
        raise ValueError('rise in the absence of input contradicts candidate')
    return outward(Fraction(lo)/Fraction(b) if b else Fraction(0),
                   min(Fraction(1),Fraction(hi)/Fraction(a)) if a else Fraction(1))


@dataclass(frozen=True)
class Support:
    channels: tuple
    gains: tuple
    survival: tuple
    observations: tuple

    def endpoint(self,which):
        if which not in ('lower','upper','identified'):
            raise ValueError('request a specific conditional endpoint')
        if which=='identified' and any(lo!=hi for lo,hi in self.gains+self.survival):
            raise ValueError('unidentified motor transfer, request conditional bounds or supply data')
        k=int(which=='upper')
        return (which,self.channels,tuple(v[k] for v in self.gains),
                tuple(v[k] for v in self.survival),self.observations)


def constrain(groups,muscles,rows=()):
    """Use a rested isolated pulse followed by a recorded silent interval.

    Accept intervals for excitation corrected independently for timing,
    sensor dynamics, passive load and activation. No raw displacement,
    unscaled EMG, force at a remote probe, or achieved angle is eligible.
    Projection onto individual parameters loses correlations so the
    returned box can enclose additional, jointly infeasible outcomes.
    """
    pairs=tuple((b,k) for k,group in enumerate(groups) for b in group)
    channels=dict(pairs)
    if not channels or len(pairs)!=len(channels) or len(groups)!=len(muscles):
        raise ValueError('invalid muscle ownership')
    gains={b:(0.,1.) for b in channels}
    tails={}
    decay=[(0.,1.) if g else (0.,0.) for g in groups]
    sources=[]
    for row in rows:
        b=row['body_id']
        if type(b) is not int or b not in channels or muscles[channels[b]]!=row['muscle']:
            raise ValueError('unmatched cell, side or effector')
        n=len(row['events'])-1
        if (n<1 or row['observable']!='normalized_excitation' or row['dt_s']!=DT_S
                or row['initial_excitation']!=0 or row['events']!=[1]+[0]*n
                or not all(isinstance(row[k],str) and row[k].strip() for k in
                   ('preparation','source','load','instrument','identity_evidence'))):
            raise ValueError('unmatched twitch experiment')
        sources.append((b,row['preparation'],row['load'],row['source'],row['instrument'],
                        row['identity_evidence']))
        gains[b]=overlap(gains[b],interval(row['at_event']))
        tail=row['next_tick'] if n==1 and 'tail' not in row else row['tail']
        tails[b,n]=overlap(tails.get((b,n),(0.,1.)),interval(tail))
    if len({(s[1],s[2]) for s in sources})>1:
        raise ValueError('separate unmatched preparations and loads')
    for (b,n),tail in tails.items():
        k=channels[b]
        decay[k]=overlap(decay[k],survival_bounds(quotient(tail,gains[b]),n))
    for (b,n),tail in tails.items():
        decay_power=outward(*(Fraction(v)**n for v in decay[channels[b]]))
        gains[b]=overlap(gains[b],quotient(tail,decay_power))
    return Support(pairs,tuple(gains.values()),tuple(decay),tuple(sources))


def excitation(levels, emitted, channels, gains, survival):
    """One clock per muscle and one update per emitted unit, in body order."""
    values=[v*d for v,d in zip(levels,survival,strict=True)]
    for b in emitted:
        k=channels.get(int(b))
        if k is not None:
            values[k]+=(1.-values[k])*gains[int(b)]
    return tuple(values)
