"""Necessary conditions directly on raw overlaid KC-evoked EPSCs.

Measure the pre-second trough, half-height and a baseline-corrected
bound at times separated by the stimulus interval. No pulse subtraction.
"""
from hashlib import file_digest
from pathlib import Path
import json
import math
import sys
from .yamada_pulses import DIGEST, DOI, SOURCE

BAR_MS = 300.    # Fig. 1 caption
PULSE_MS = 400.


def analyze_trace(curve, bar):
    import numpy as np
    from scipy.signal import find_peaks

    lines = curve['items']
    if any(i[0] != 'l' for i in lines) or any(a[2] != b[1] for a,b in zip(lines, lines[1:])):
        raise ValueError('disconnected path')
    x, y = np.array([list(lines[0][1])] + [list(a[2]) for a in lines]).T
    if not np.all(np.diff(x) > 0):
        raise ValueError('ambiguous time direction')
    # The first and second inward current peaks point down on the page.
    radius = curve['width']/2
    width = bar['rect'].width
    wlo, whi = width-bar['width'], width+bar['width']
    if not 0 < wlo <= width or bar['items'][0][1].y != bar['items'][0][2].y:
        raise ValueError('scale')
    def ms(dx):
        return float(BAR_MS*dx/width)

    def time_range(left, right):
        return [float(BAR_MS*max(0., left-2*radius)/whi),
                float(BAR_MS*(right+2*radius)/wlo)]

    peaks, props = find_peaks(y, prominence=0.)
    a, b = sorted(peaks[np.argsort(-props['prominences'])[:2]])
    valley = a+np.argmin(y[a:b+1])
    if not a < valley < b:
        raise ValueError('two peaks not resolved')
    # Include every plotted baseline sample in the initial interval under
    # the horizontal scale allowance. Include vertices at the far edge.
    dlo, d, dhi = (v*PULSE_MS/BAR_MS for v in (wlo, width, whi))
    end = np.searchsorted(x, x[0]+dhi+2*radius)
    if end >= a:
        raise ValueError('baseline intersects peak')
    baseline = y[:end+1]
    lo, hi = float(baseline.min()-radius), float(baseline.max()+radius)
    mid = float(np.median(y[x <= x[0]+d]))
    if y[a]-radius <= hi:
        raise ValueError('first peak unresolved')

    # All possible near-maximal locations. Include the two end vertices
    # of any segment crossing the stroke-compatibility level.
    def possible_peak(i, j, k):
        possible = np.nonzero(y[i:j+1] >= y[k]-2*radius)[0] + i
        return max(i, possible[0]-1), min(j, possible[-1]+1)
    a0, a1 = possible_peak(0, valley, a)
    b0, b1 = possible_peak(valley, len(x)-1, b)
    interval = time_range(x[b0]-x[a1], x[b1]-x[a0])

    # For the first half-decay, give the curve the latest possible first
    # peak and earliest possible crossing. A censored trace gives a lower
    # bound up to the trough. If an earlier near-maximal peak could already
    # precede a crossing, this lower bound must drop to zero.
    latest_level = (y[a]+radius+hi)/2
    crossings = np.nonzero(y[a0:valley+1]-radius <= latest_level)[0]
    early = max(a0, a0+crossings[0]-1) if len(crossings) else valley
    half_lower_ms = time_range(x[early]-x[a1], x[early]-x[a1])[0]
    hit = np.nonzero(y[a:valley+1] <= (y[a]+mid)/2)[0]
    half_ms = None
    if len(hit):
        i = a+hit[0]
        f = ((y[a]+mid)/2-y[i-1])/(y[i]-y[i-1])
        half_ms = ms(x[i-1]+f*(x[i]-x[i-1])-x[a])

    # The smallest value in the trough is a lower envelope for the
    # intervening displayed response, including any other inputs.
    first_min = float(y[a]-radius-hi)
    first_max = float(y[a]+radius-lo)
    trough = dict(value=float((y[valley]-mid)/(y[a]-mid)),
                  lo=float((y[valley]-radius-hi)/first_max),
                  hi=float((y[valley]+radius-lo)/first_min))
    # At the selected point on the first peak, compare the response one
    # physical interval later. Only the second point needs to move over
    # the clock range. Use bordering vertices for a conservative maximum.
    start, stop = x[a]+dlo-2*radius, x[a]+dhi+2*radius
    i = np.searchsorted(x, start)-1
    j = np.searchsorted(x, stop)
    if i <= a or j >= len(x):
        raise ValueError('match outside trace')
    aligned_upper = float((y[i:j+1].max()+radius-lo)/first_min)
    return dict(peak_separation_ms=ms(x[b]-x[a]), separation_range_ms=interval,
                contains_stimulus_interval=interval[0] <= PULSE_MS <= interval[1],
                first_half_tail_ms=half_ms, half_tail_lower_ms=half_lower_ms,
                raw_trough_fraction=trough, first_to_trough_ms=ms(x[valley]-x[a]),
                raw_second_peak_over_first=float((y[b]-mid)/(y[a]-mid)),
                raw_at_delta_over_first=float((np.interp(x[a]+d, x, y)-mid)/(y[a]-mid)),
                raw_at_delta_over_first_upper=aligned_upper,
                first_amplitude_range_plot_points=[first_min, first_max],
                baseline_span_plot_points=hi-lo, curve_radius_plot_points=radius,
                time_bar_range_plot_points=[wlo, whi])


def read(file):
    import pymupdf
    with file.open('rb') as f:
        if file_digest(f, 'sha256').hexdigest() != DIGEST:
            raise ValueError('layout requires the pinned preprint')
    with pymupdf.open(file) as pdf:
        d = pdf[40].get_drawings()
    rows = {}
    for panel, idx in [('B',38), ('C',79), ('D',120)]:
        for j, label in enumerate(('baseline','change')):
            color = d[idx+j]['color']
            if (j == 0 and any(color)) or (j == 1 and not color[0] > max(color[1:])):
                raise ValueError('unrecognized ordering')
            rows[panel+'_'+label] = analyze_trace(d[idx+j], d[idx+2])
    return dict(panel='1B-D', source=SOURCE, doi=DOI, sha256=DIGEST, parser=pymupdf.VersionBind,
                gap_ms=PULSE_MS, scale_ms=BAR_MS, displayed_examples=rows,
                curves='representative raw examples, no individual trial variance')


def compare(data):
    from .pulse_recovery_bound import constants
    from .thermal_escape_replay import TAU_S_MS
    cfg = constants()
    if data['sha256'] != DIGEST or data['gap_ms'] != 1000*cfg['pair_gap_s']:
        raise ValueError('different input or time gap')
    p = cfg['baseline_ppr_min']
    half = TAU_S_MS*math.log(2)
    out = dict(runtime_current_half_ms=half, min_release_ratio=p, results={})
    for k, r in data['displayed_examples'].items():
        baseline = k.endswith('_baseline')
        # Post-intervention chemistry has no corresponding runtime.
        margin = p-r['raw_at_delta_over_first_upper'] if baseline else None
        out['results'][k] = dict(half_decay_margin_ms=r['half_tail_lower_ms']-half,
                                 fixed_nonnegative_filter_violation_margin=margin)
    return out


if __name__ == '__main__':
    mode, src, dst = sys.argv[1:]
    if mode == 'read':
        result = read(Path(src))
        for key, v in result['displayed_examples'].items():
            print(key, {k:v[k] for k in ('peak_separation_ms','separation_range_ms',
                  'first_half_tail_ms','half_tail_lower_ms','raw_trough_fraction',
                  'raw_at_delta_over_first','raw_at_delta_over_first_upper')})
    elif mode == 'test':
        result = compare(json.loads(Path(src).read_text()))
        print(result)
    else:
        raise ValueError('read or test')
    Path(dst).write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
