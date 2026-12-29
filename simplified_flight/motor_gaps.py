"""When can two fixed spike histories exchange their excitation ordering?

No flight scores or fitted twitches. Certify a single crossover when
the sign structure of the gap polynomials permits it. Abstain otherwise.
"""
from collections import Counter,defaultdict
import math


def gaps(ticks):
    if list(ticks)!=sorted(set(ticks)) or any(type(t) is not int or t<0 for t in ticks):
        raise ValueError('non-binary or unsorted event train')
    return Counter((ticks[j]-ticks[i],j-i-1)
                   for j in range(len(ticks)) for i in range(j))


def changes(signs):
    return sum(a!=b for a,b in zip(signs,signs[1:]))


def at_dyadic(terms,x):
    """Exact sign at an IEEE binary value. Divide out the common d power."""
    a,b=x.as_integer_ratio()
    n=max(terms)
    start=min(terms)
    return sum(c*pow(a,i-start)*pow(b,n-i) for i,c in terms.items())


def bracket(terms):
    # Assumes positive near zero, negative immediately below 1, unique root.
    lo,hi=0.,1.
    while True:
        m=(lo+hi)/2
        if m==lo or m==hi:
            return lo,hi
        v=at_dyadic(terms,m)
        if v==0:
            return m,m
        if v>0:
            lo=m
        else:
            hi=m


def separation(fast,slow):
    """Optimal integer sample for constant additive normalized-readout error."""
    if not 0<fast<slow<1:
        return None
    a,b=math.log(fast),math.log(slow)
    t=math.log(a/b)/(b-a)
    k=max((math.floor(t),math.ceil(t)),key=lambda j:slow**j-fast**j)
    return dict(delay_ticks=k,fast_ratio=fast**k,slow_ratio=slow**k,
                separation=slow**k-fast**k)


def certificate(minus,plus,dt):
    """Sign of integrated raw plus-minus excitation through complete decay.

    K = sum_C C(gap,skipped) d^gap q^skipped with q=1-g.
    The leading g**2/(1-d) is positive for a nonzero gain.
    """
    if len(minus)!=len(plus):
        return dict(certified=False,reason='different event counts, first-order terms remain')
    terms=gaps(minus)
    terms.subtract(gaps(plus))
    terms={k:v for k,v in terms.items() if v}
    if not terms:
        return dict(certified=True,order='equal')
    by_gap=defaultdict(dict)
    by_power=defaultdict(dict)
    for (h,j),c in terms.items():
        by_gap[h][j]=c
        by_power[j][h]=c
    inconclusive=dict(certified=False,reason='no uniform one-crossing certificate')
    if 0 not in by_power:
        return inconclusive
    # Normalize sign using the first nonzero term of the q=0 polynomial.
    side=1 if by_power[0][min(by_power[0])]>0 else -1
    signs=[]
    for h in sorted(by_gap):
        s={1 if c*side>0 else -1 for c in by_gap[h].values()}
        if len(s)!=1:
            return inconclusive
        signs.append(s.pop())
    if signs[0]!=1 or changes(signs)!=2:
        return inconclusive
    # For each power of q, prefix sums are coefficients after dividing
    # its polynomial by (1-d). Nonpositive prefixes at j>0 force
    # monotonicity in q. Also certify the simple root at d=1 for all q.
    for j,poly in by_power.items():
        acc=0
        for h,c in sorted(poly.items()):
            acc+=side*c
            if j and acc>0:
                return inconclusive
        slope=side*sum(h*c for h,c in poly.items())
        if acc or slope<0 or (j==0 and slope==0):
            return inconclusive
    full={h:side*sum(v.values()) for h,v in by_gap.items()}
    first={h:side*c for h,c in by_power[0].items()}
    # q=0 deletes terms, so cannot increase the two sign changes. The
    # simple boundary root plus opposite endpoint signs prove uniqueness.
    fast=bracket(full)
    slow=bracket(first)
    if fast[0]<=0 or slow[1]>=1:
        return inconclusive
    # At q=1 this is the limiting sign as gain tends to zero.
    return dict(certified=True,sign_fast=side,sign_slow=-side,
                polynomial=[[h,j,c] for (h,j),c in sorted(terms.items())],
                survival_fast=fast,survival_slow=slow,
                crossover_tau_s=[-dt/math.log(fast[0]),-dt/math.log(slow[1])],
                optional_single_tail=separation(fast[1],slow[0]),
                scope='normalized excitation, fixed events, zero future spikes, full tail before actuator clamp')
