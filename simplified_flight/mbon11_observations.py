"""Reproduce the two external MBON11 contrasts without downloading raw traces.

Run on a remote worker with openpyxl. Optionally pass an existing folder
containing the two pinned author workbooks. Outputs only summaries.
"""
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from itertools import permutations
import json
import math
from pathlib import Path
import statistics as st
import sys
from urllib.request import urlopen

import openpyxl


SOURCES = {
    'puff': ('PMC13624267.1/41467_2026_76608_MOESM4_ESM.xlsx',
             'ba730b0dd46cb0e44dadef284076f7c85f52ead2d3c94086f5a294df328b0d38'),
    'conditioning': ('PMC13870268.1/41467_2026_79886_MOESM3_ESM.xlsx',
                     '36cf44eec911a54a9b00e6d90cbd47d8058f72d28d198dda15594183e989dabe')
}


def workbook(key, directory):
    name, digest = SOURCES[key]
    if directory is None:
        with urlopen('https://pmc-oa-opendata.s3.amazonaws.com/' + name) as response:
            b = response.read()
    else:
        b = (Path(directory) / Path(name).name).read_bytes()
    if sha256(b).hexdigest() != digest:
        raise ValueError('changed source ' + name)
    return openpyxl.load_workbook(BytesIO(b), read_only=True, data_only=True)


def number(z):
    if type(z) not in (int, float) or not math.isfinite(z):
        raise ValueError('expected numeric source observation')
    return Fraction(str(z))


def span(values):
    return [float(min(values)), float(max(values))]


def sem(values):
    return st.stdev(values) / math.sqrt(len(values))


def clamp(sheet, unit):
    # Two complete matrices. Do not infer pairing from an unlabelled row.
    rows = list(sheet.values)
    def block(label):
        h = next(i+1 for i, r in enumerate(rows) if str(r[1]).lower() == label)
        grid = [v for v in rows[h][1:] if v is not None]
        matrix = []
        for r in rows[h+1:]:
            if all(z is None for z in r):
                break
            matrix.append([number(v) for v in r[1:len(grid)+1]])
        return grid, matrix
    current, before = block('pre da')
    injected, after = block('post da')
    if current != injected or not current or len(before) != len(after):
        raise ValueError('incomplete within-current comparison')
    pre = list(map(st.mean, before))
    post = list(map(st.mean, after))
    changes = [st.mean(b)-st.mean(a)
               for a, b in zip(zip(*before), zip(*after), strict=True)]
    difference = st.mean(post)-st.mean(pre)
    if difference != st.mean(changes):
        raise ValueError('inconsistent current grid')
    # Five flies in this source. Ranges below explore possible row identities,
    # not permutations of a null, independent evidence or resampled animals.
    all_deltas = [[y-x for x, y in zip(pre, p, strict=True)] for p in permutations(post)]
    return dict(unit=unit, n_flies=len(before), currents_pA=current,
                post_minus_pre_per_current=list(map(float, changes)),
                mean_pre=float(st.mean(pre)), mean_post=float(st.mean(post)),
                mean_delta=float(difference),
                delta_paired_sem_range=span([sem(ds) for ds in all_deltas]),
                flies_in_mean_direction_range=span([sum(d*difference>0 for d in ds)
                                                   for ds in all_deltas]),
                every_current_in_mean_direction=all(d*difference>0 for d in changes))


def conditioning(book):
    cells = {}
    report = {}
    for name, paired, us in (('1g','MCH',True),('1h','OCT',True),
                             ('S2a','MCH',False),('S2b','OCT',False)):
        rows = list(book[name].values)
        if paired+' CS+' not in rows[0][1] or ('mock' in rows[0][1]) == us:
            raise ValueError('training metadata differ')
        for col, genotype in ((1,'Control'),(3,'KC>rab3KD')):
            if rows[1][col] != genotype:
                raise ValueError('condition does not match header')
            columns = dict(zip(rows[2][col:col+2], (col, col+1), strict=True))
            if set(columns) != {'MCH','OCT'}:
                raise ValueError('odour headers missing')
            cs = columns[paired]
            other = columns['OCT' if paired=='MCH' else 'MCH']
            pairs = [(number(r[other]), number(r[cs])) for r in rows[3:]
                     if r[other] is not None or r[cs] is not None]
            ds = [unpaired-reinforced for unpaired, reinforced in pairs]
            cells[paired, genotype, us] = ds
            report[name+'/'+genotype] = dict(assigned_CS_plus=paired, shock=us,
                n_flies=len(ds), mean_CS_minus=float(st.mean(x for x,_ in pairs)),
                mean_CS_plus=float(st.mean(y for _,y in pairs)),
                contrast=float(st.mean(ds)), sem=sem(ds), positive=sum(d>0 for d in ds))

    def estimate(weights):
        effect = sum(w*st.mean(cells[k]) for k,w in weights.items())
        # Influence of deleting one fly across all relevant strata.
        changes = [effect + w*(st.mean(cells[k])-d)/(len(cells[k])-1)
                   for k,w in weights.items() for d in cells[k]]
        return dict(mean=float(effect), leave_one_fly_range=span(changes))

    effects = {}
    for odors in (('MCH',), ('OCT',), ('MCH','OCT')):
        terms = {}
        for g in ('Control','KC>rab3KD'):
            terms[g] = {(odor,g,shock):Fraction(1 if shock else -1, len(odors))
                        for odor in odors for shock in (False,True)}
        terms['interaction'] = {k:w if g=='Control' else -w
                                for g,t in terms.items() for k,w in t.items()}
        effects['+'.join(odors)] = {k:estimate(v) for k,v in terms.items()}
    return dict(unit='reported GCaMP6m peak, arbitrary units', strata=report,
                trained_minus_mock=effects,
                both_control_assignments_positive=all(effects[k]['Control']['mean']>0
                                                     for k in ('OCT','MCH')),
                both_interactions_positive=all(effects[k]['interaction']['mean']>0
                                               for k in ('OCT','MCH')))


def main(directory=None):
    b = workbook('puff', directory)
    try:
        puff = {name: clamp(b[s], unit) for name, s, unit in (
            ('firing', 'Fig7l', 'Hz'), ('latency', 'Figs8i', 's (inferred from scale, plotted in ms)'),
            ('afterhyperpolarization', 'Figs8j', 'mV'))}
    finally:
        b.close()
    b = workbook('conditioning', directory)
    try:
        odors = conditioning(b)
    finally:
        b.close()
    return dict(sources=SOURCES, puff=puff, conditioning=odors,
                profile_prediction_identical_clamp_no_KC=dict(firing_delta_Hz=0),
                inferred_per_spike_DA=None, inferred_per_contact_gain=None,
                accepted_flight_learning=False)


if __name__ == '__main__':
    print(json.dumps(main(*sys.argv[1:]), ensure_ascii=False, indent=2, allow_nan=False))
