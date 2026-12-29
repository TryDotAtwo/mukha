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


def _root_below(a,b):
    """Compare nonnegative rational powers without a floating-point tolerance."""
    x,n=a
    y,m=b
    g=math.gcd(n,m)
    return x**(m//g)<y**(n//g)


def _root_bounds(r):
    """Outward binary64 enclosure of a rational positive-integer root."""
    x,n=r
    if x==0 or x==1 or n==1:
        return outward(x,x)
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


def survival_bounds(ratio,n):
    """Enclose both endpoints of the positive nth root in [0,1]."""
    if type(n) is not int or n<=0:
        raise ValueError('positive integer lag required')
    lo,hi=interval(ratio)
    return _root_bounds((Fraction(lo),n))[0],_root_bounds((Fraction(hi),n))[1]


def common_decay(channels, observed, count):
    """Eliminate one gain per cell, retaining shared muscle survival.

    For lag i the interval is L_i <= g*d**i <= H_i. For any j>i
    both L_j <= H_i*d**(j-i) and L_i*d**(j-i) <= H_j must hold.
    For d>0 these are every pairwise intersection of gain intervals,
    hence sufficient too. At d=0 all positive lags must allow zero.
    """
    bounds=[[(Fraction(0),1),(Fraction(1),1)] for _ in range(count)]
    for b,series in observed.items():
        k=channels[b]
        samples=sorted(series.items())
        for index,(j,(later_lo,later_hi)) in enumerate(samples):
            for i,(earlier_lo,earlier_hi) in samples[:index]:
                if later_lo>earlier_hi:
                    raise ValueError('rise in the absence of input contradicts candidate')
                if later_lo:
                    left=Fraction(later_lo)/Fraction(earlier_hi),j-i
                    if _root_below(bounds[k][0],left):
                        bounds[k][0]=left
                if earlier_lo>later_hi:
                    right=Fraction(later_hi)/Fraction(earlier_lo),j-i
                    if _root_below(right,bounds[k][1]):
                        bounds[k][1]=right
        if _root_below(bounds[k][1],bounds[k][0]):
            raise ValueError('no common survival for all measured tails on this muscle')
    # With no assigned source there is no evidence for *any* decay.
    return [(_root_bounds(x)[0],_root_bounds(y)[1]) for x,y in bounds]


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

    @property
    def missing(self):
        used={k for _,k in self.channels}
        return tuple(k for k in range(len(self.survival)) if k not in used)

    def endpoint(self,which):
        if which not in ('lower','upper','identified'):
            raise ValueError('request a specific conditional endpoint')
        missing=self.missing
        if which=='identified' and missing:
            raise ValueError(f'unidentified motor transfer, no assigned source at {missing}')
        if which=='identified' and any(lo!=hi for lo,hi in self.gains+self.survival):
            raise ValueError('unidentified motor transfer, request conditional bounds or supply data')
        k=int(which=='upper')
        return (which,self.channels,tuple(v[k] for v in self.gains),
                # A disconnected actuator at rest stays at zero. Keep its
                # historical no-op binding in both diagnostic endpoints.
                tuple(v[k] if i not in missing else 0. for i,v in enumerate(self.survival)),
                self.observations)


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
    observed={b:{0:bound} for b,bound in gains.items()}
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
        observed[b][0]=overlap(observed[b][0],interval(row['at_event']))
        tail=row['next_tick'] if n==1 and 'tail' not in row else row['tail']
        observed[b][n]=overlap(observed[b].get(n,(0.,1.)),interval(tail))
    if len({(s[1],s[2]) for s in sources})>1:
        raise ValueError('separate unmatched preparations and loads')
    decay=common_decay(channels,observed,len(muscles))
    for b,series in observed.items():
        gains[b]=series[0]
        for n,tail in series.items():
            if not n:
                continue
            power=outward(*(Fraction(v)**n for v in decay[channels[b]]))
            gains[b]=overlap(gains[b],quotient(tail,power))
    return Support(pairs,tuple(gains.values()),tuple(decay),tuple(sources))


def excitation(levels, emitted, channels, gains, survival):
    """One clock per muscle and one update per emitted unit, in body order."""
    values=[v*d for v,d in zip(levels,survival,strict=True)]
    for b in emitted:
        k=channels.get(int(b))
        if k is not None:
            values[k]+=(1.-values[k])*gains[int(b)]
    return tuple(values)
