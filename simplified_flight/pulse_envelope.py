"""Sharp relaxation of repeated spiking input to the ordinary point recurrence.

The presynaptic trains are unrestricted except for spacing. This bounds
first recruitment from rest, not responses to unmodeled baseline currents.
"""
from fractions import Fraction
from functools import lru_cache

from .thermal_escape_replay import A,B,C,RESET,REST,THRESHOLD,REFRACTORY

a, b, c = map(Fraction, (A,B,C))
GAP = Fraction(THRESHOLD)-Fraction(REST)
MIN_ISI = REFRACTORY+1
if not 0 < b < a < 1 or not (c>0 and RESET==REST and GAP>0 and REFRACTORY>0):
    raise ValueError('unsupported point model')


@lru_cache(None)
def periodic(spacing):
    """Supremum over trains for a unit trace jump. Age zero gives no voltage."""
    if type(spacing) is not int or spacing < 1:
        raise ValueError('integer tick spacing required')
    ua, ub = 1/(1-a**spacing), 1/(1-b**spacing)
    return max((c*(a**d*ua-b**d*ub)/(a-b), d) for d in range(1, spacing+1))


def excitation(inputs):
    """An iterable of (jump in mV, minimum spacing) per independent source."""
    by_gap = {}
    for jump, s in inputs:
        value = Fraction(jump)
        if value > 0 and s is not None:
            by_gap[s] = by_gap.get(s, 0)+value
    return by_gap


def supremum(groups):
    return sum((v*periodic(s)[0] for s,v in groups.items()), Fraction())


def minimum_age(groups):
    """Exact first possible crossing, allowing independent phases per source.

    For maximum age d, the best nonnegative train either lacks event d,
    or contains it and optimizes the remaining ages 1..d-spacing.
    """
    if supremum(groups) <= GAP:
        return None
    age, ka, kb = 0, Fraction(1), Fraction(1)
    prefixes = {s:[Fraction()] for s in groups}
    while True:
        age += 1
        ka, kb = ka*a, kb*b
        k = c*(ka-kb)/(a-b)
        total = Fraction()
        for s, v in groups.items():
            p = prefixes[s]
            p.append(max(p[-1], k+p[max(0,age-s)]))
            total += v*p[-1]
        if total > GAP:
            return age


def bound(inputs):
    groups = excitation(inputs)
    peak = supremum(groups)
    age = minimum_age(groups)
    return dict(supremum_mv=float(peak), first_possible_age_ticks=age,
                threshold_excluded=age is None,
                output_min_isi_ticks=None if age is None else REFRACTORY+age)
