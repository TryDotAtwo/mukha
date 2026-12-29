"""Individual saline controls for gamma-KC to MBON11 pulse responses.

Only adjacent conditions on one gray segment are paired. The matching
test gives the multiplicative model the best possible cross-panel IDs.
"""
from hashlib import file_digest
from itertools import product
import json
from math import exp, log1p
from pathlib import Path
from statistics import mean
import sys

from .yamada_pulses import DIGEST, SOURCE, DOI


def endpoints(f, *values):
    bounds = [((v-r), (v+r)) for v, r in values]
    candidates = [f(*x) for x in product(*bounds)]
    return dict(value=f(*(v for v, _ in values)), lo=min(candidates), hi=max(candidates))


def panel(d, n, amp, aaxis, ratio, paxis):
    def pairs(k):
        w = d[k]['width']/2
        items = d[k]['items']
        if len(items) != n or w <= 0:
            raise ValueError(('count or line width', k))
        for kind, a, b in items:
            if kind != 'l' or a.x >= b.x:
                raise ValueError(('not a paired line', k))
            yield (a.y, w), (b.y, w)

    bottom = d[aaxis]['rect'].y1, d[aaxis]['width']/2
    zero = d[paxis]['rect'].y1, d[paxis]['width']/2
    one = d[paxis]['rect'].y0, d[paxis]['width']/2
    # First-amplitude scale cancels, even for the different ordinate in 1C.
    def relative(y1, y2, origin):
        return (y2-origin)/(y1-origin)

    def read_ppr(y, base, top):
        return (base-y)/(base-top)

    def ppr(y):
        return endpoints(read_ppr, y, zero, one)

    q = [endpoints(relative, before, after, bottom) for before, after in pairs(amp)]
    p = [dict(before=ppr(a), after=ppr(b),
              deficit_ratio=endpoints(relative, a, b, one)) for a, b in pairs(ratio)]
    # Compare mean heights against the independently drawn bars.
    for path, line in [(amp, aaxis), (ratio, paxis)]:
        for side in (0, 1):
            bar = d[path-3+2*side]
            if abs(mean(ab[side][0] for ab in pairs(path))-bar['rect'].y0) > bar['width']/2:
                raise ValueError(('paired mean outside bar outline', path, side, line))
    return dict(first_ratios=q, ppr=p)


def extract(path):
    import pymupdf
    with path.open('rb') as fp:
        if file_digest(fp, 'sha256').hexdigest() != DIGEST:
            raise ValueError('the drawing indices require the pinned PDF')
    with pymupdf.open(path) as pdf:
        d = pdf[40].get_drawings()
    data = {'B': panel(d, 6, 8, 19, 26, 37), 'C': panel(d, 6, 49, 60, 67, 78),
            'D': panel(d, 5, 90, 101, 108, 119)}
    return dict(doi=DOI, source=SOURCE, source_sha256=DIGEST, figure=1, panels=data,
                pre='1.5 mM Ca, 4 mM Mg',
                interventions=dict(B='0.7 mM Ca, 5.5 mM Mg', C='5 mM Ca, 0.5 mM Mg',
                                   D='10 uM mecamylamine'),
                range='half line and tick stroke widths, shared origin within ratio',
                cell_ids_across_panels=False, parser=pymupdf.VersionBind)


def match(dist, maximum):
    """Maximum cardinality on interval gaps <= maximum, allowing every bijection."""
    owner = {}

    def assign(i, seen):
        for j, gap in enumerate(dist[i]):
            if gap > maximum or j in seen:
                continue
            seen.add(j)
            if j not in owner or assign(owner[j], seen):
                owner[j] = i
                return True
        return False

    for i in range(len(dist)):
        assign(i, set())
    return len(owner)


def compare(first, deficits):
    if len(first) != len(deficits):
        raise ValueError('different preparations')
    dist = [[max(0., a['lo']-b['hi'], b['lo']-a['hi']) for b in deficits] for a in first]
    candidates = sorted({g for row in dist for g in row})
    n = len(first)
    least = next(g for g in candidates if match(dist, g) == n)
    return dict(cells=n, matching_upper_count=match(dist, 0.),
                minimum_worst_gap_lower_bound=least, exact_common_factor_excluded=least > 0,
                distance_matrix=dist)


def analyze(raw):
    from .pulse_recovery_bound import GAP, GROUPS, constants

    if raw['source_sha256'] != DIGEST or raw['figure'] != 1:
        raise ValueError('different experiment')
    cfg = constants()
    u = max(float(g[4]) for g in GROUPS)
    p = cfg['baseline_ppr_min']
    current = min(1-float(g[4])*exp(-GAP/float(g[3])) for g in GROUPS)
    details = {}
    for key, row in raw['panels'].items():
        first = row['first_ratios']
        ppr = row['ppr']
        base = [x['before'] for x in ppr]
        after = [x['after'] for x in ppr]
        if not all(0 < x['lo'] <= x['hi'] < 1 for x in base):
            raise ValueError('unresolved baseline deficit')
        report = dict(cells=len(base),
                      mean_ppr_before=mean(x['value'] for x in base),
                      mean_ppr_after=mean(x['value'] for x in after),
                      max_baseline_ppr_upper=max(x['hi'] for x in base),
                      mean_individual_first_ratio=mean(x['value'] for x in first),
                      first_decreased=sum(x['hi'] < 1 for x in first),
                      first_increased=sum(x['lo'] > 1 for x in first),
                      ppr_decreased=sum(a['hi'] < b['lo'] for a,b in zip(after, base)),
                      ppr_increased=sum(a['lo'] > b['hi'] for a,b in zip(after, base)),
                      incompatible_with_current_pool=sum(x['hi'] < p for x in base),
                      incompatible_at_any_T_matched_first=sum(x['hi'] < 1-u for x in base),
                      necessary_max_T_s_per_baseline=[-GAP/log1p(-x['hi']) for x in base],
                      necessary_max_U_per_baseline_matched_first=[1-x['hi'] for x in base])
        if key in ('B','C'):
            report['ionic_scale_test'] = compare(first, [x['deficit_ratio'] for x in ppr])
        details[key] = report
    return dict(panels=details, runtime_max_u=u, runtime_max_pool_s=cfg['resource_s'],
                pulse_gap_s=GAP, min_ppr_even_full_depletion=p,
                min_ppr_matched_first=current, min_ppr_any_T_matched_first=1-u,
                claim='necessary conditions on plotted cells with fixed linear observer, one spike per pulse',
                estimates_from_plotted_segments=True, individual_trial_variance=None)


if __name__ == '__main__':
    mode, src, dst = sys.argv[1:]
    if mode == 'read':
        out = extract(Path(src))
    elif mode == 'test':
        out = analyze(json.loads(Path(src).read_text()))
        for k, v in out['panels'].items():
            print(k, {a:b for a,b in v.items() if a != 'ionic_scale_test'})
            if 'ionic_scale_test' in v:
                print({a:b for a,b in v['ionic_scale_test'].items() if a != 'distance_matrix'})
    else:
        raise ValueError('expected read or test')
    Path(dst).write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')
