"""Test the two selected Mi15-to-MeTu pairs against the accepted R8 panel run."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from .lamina_ort import LaminaOrt


GRAPH = '9713c7799f7dbf8432d0fe3db4272930ad479a44cc51c5a926832f5efcb0ebad'
RESIDENT = 'f383fe1b64002129b1e96b784847c455f47896d16ec6de53f726bbafb6841ed7'
SOURCES = (231360, 192346)
RELAYS = (126639, 122042)
TARGETS = (71867, 67136)
PAIRS = ((12886358, 126639, 71867, 18), (12372748, 122042, 67136, 27))
DT, TAU, DELAY, REST, THRESHOLD = .1, 20., 18, -52., -45.
HOLD_TICKS = 10000


def read_json(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def confirm_pairs(anatomy):
    observed = {
        (edge['csr_index'], edge['pre'], edge['post'], edge['contacts'])
        for pair in anatomy['pairs'] for path in pair['paths'] for edge in path['edges']
        if edge['pre'] in RELAYS and edge['post'] in TARGETS
    }
    if anatomy['graph_sha256'] != GRAPH or observed != set(PAIRS):
        raise ValueError('the selected pairs differ from the accepted graph paths')


def replay(drive, first_profile, second_profile, cut=None):
    indices = np.arange(2)
    first = LaminaOrt(indices, indices, [17, 32], dt_ms=DT, delay_ticks=DELAY,
                      baseline_pre_mv=REST, release_midpoint_mv=REST, **first_profile)
    second = LaminaOrt(indices, indices, [pair[-1] for pair in PAIRS], dt_ms=DT,
                       delay_ticks=DELAY, baseline_pre_mv=REST, release_midpoint_mv=REST,
                       **second_profile)
    a = math.exp(-DT / TAU)
    r8 = np.full(2, REST)
    mi15 = r8.copy()
    metu = r8.copy()
    tonic_first = first.baseline_delta_mv(mi15)
    tonic_second = second.baseline_delta_mv(metu)
    voltage = np.empty((HOLD_TICKS, 6))
    for tick in range(HOLD_TICKS):
        r8 = REST + a * (r8 - REST) + drive
        mi15 = REST + a * (mi15 - REST)
        metu = REST + a * (metu - REST)
        # Both graded sources are sampled before either route applies the tick's current.
        relay_delta = first.advance(tick, r8, mi15) - tonic_first
        target_delta = second.advance(tick, mi15, metu) - tonic_second
        if cut is not None:
            target_delta[cut] = 0.
        mi15 += relay_delta
        metu += target_delta
        voltage[tick] = [*r8, *mi15, *metu]
    return voltage


def target_bounds(first_bounds, profile):
    """Bound any positive per-contact coupling for this release law, at quiet rest."""
    rise = profile['rise_mv']
    reversal = profile['chloride_mv']
    a = math.exp(-DT / TAU)
    result = []
    for (edge, source, target, contacts) in PAIRS:
        upper = first_bounds[source]
        release = .5 + .5 * math.tanh(.5 * (upper - REST) / rise)
        g = contacts * profile['max_rate_per_contact_ms']
        h = -math.expm1(-DT * release * g)
        h0 = -math.expm1(-DT * .5 * g)
        nominal = (reversal - REST) * (h - h0) / (1 - (1 - h) * a)
        # Concavity of 1-exp(-x) gives h0 >= (.5/release)*h. The
        # denominator is at least h for all positive conductance scales.
        any_gain = (reversal - REST) * (1 - .5 / release)
        result.append(dict(edge=edge, mi15=source, metu=target, contacts=contacts,
                           mi15_upper_mv=upper, release_upper=release,
                           nominal_upper_mv=REST + nominal, any_gain_upper_mv=REST + any_gain,
                           remaining_threshold_margin_mv=THRESHOLD - REST - any_gain))
    return result


def run(inputs, output):
    resident, resident_sha = read_json(inputs / 'result.json')
    quiet, quiet_sha = read_json(inputs / 'quiet.json')
    anatomy, anatomy_sha = read_json(inputs / 'anatomy.json')
    trace = inputs / 'traces.npz'
    if (resident_sha != RESIDENT or resident['graph_sha256'] != GRAPH or
            not resident['engineering_pass'] or sha256(trace.read_bytes()).hexdigest() != resident['trace_sha256'] or
            quiet['resident_result_sha256'] != RESIDENT or not quiet['first_spike_excluded'] or
            quiet['threshold_mv'] != THRESHOLD):
        raise ValueError('the accepted panel traces and quiet bound do not match')
    confirm_pairs(anatomy)
    graph_order = [resident['projector']['body_ids'].index(body) for body in SOURCES]
    monitor = [resident['monitor_body_ids_in_order'].index(body) for body in (*SOURCES, *RELAYS, *TARGETS)]
    first_profile = resident['graded']
    second_profile = dict(first_profile)
    drives = {condition: np.asarray(resident['exposures'][condition]['drive_in_graph_order_mv_per_tick'])[graph_order]
              for condition in ('positive', 'negative', 'neutral')}
    conditions = {condition: replay(drive, first_profile, second_profile) for condition, drive in drives.items()}
    for i in range(2):
        conditions[f'cut_{i}'] = replay(drives['positive'], first_profile, second_profile, cut=i)
    n = resident['ticks_per_arm']
    with np.load(trace, allow_pickle=False) as data:
        for name in drives:
            expected = data[name + '_point_voltage'][:n, monitor]
            np.testing.assert_allclose(conditions[name][:n, :4], expected[:, :4], rtol=0., atol=1e-12)
            if (np.any(data[name + '_spikes'][:, monitor[2:4]]) or
                    not np.array_equal(expected[:, 4:], data['neutral_point_voltage'][:n, monitor[4:]])):
                raise AssertionError('the spike-only baseline transmitted a contrast')
    base = conditions['neutral']
    positive = conditions['positive']
    active = positive[:, 4:] - base[:, 4:]
    first = [int(np.flatnonzero(col != 0.)[0]) for col in active.T]
    if first != [2 * DELAY + 1] * 2:
        raise AssertionError(f'unexpected within-tick transmission order: {first}')
    for i in range(2):
        cut = conditions[f'cut_{i}']
        if (not np.array_equal(cut[:, :4], positive[:, :4]) or
                not np.array_equal(cut[:, 4 + i], base[:, 4 + i]) or
                not np.array_equal(cut[:, 5 - i], positive[:, 5 - i])):
            raise AssertionError('cut affected a different route')
    expected_sign = np.array([1, -1])
    if not (np.all(active[-1] * expected_sign > 0) and
            np.all((conditions['negative'][-1, 4:] - base[-1, 4:]) * expected_sign < 0)):
        raise AssertionError('the replay lost opponent polarity')
    bounds = target_bounds({item['mi15']: item['mi15_upper_mv'] for item in quiet['bounds']}, second_profile)
    for name, voltage in conditions.items():
        if np.any(voltage >= THRESHOLD) or (name in drives and
                np.any(voltage[:, 4:] > [item['nominal_upper_mv'] for item in bounds])):
            raise AssertionError(f'quiet-state replay contradicts its bound: {name}')
    report = {
        'scope': 'feed-forward conditional graded replay; no other input or active neural background',
        'input_sha256': {'resident': resident_sha, 'trace': resident['trace_sha256'],
                         'quiet': quiet_sha, 'anatomy': anatomy_sha},
        'graph_sha256': GRAPH, 'point_only_transmits': False, 'individual_pair_cut_exact': True,
        'first_causal_tick_zero_based': first, 'tick_ms': DT, 'first_stage_match_ticks': n,
        'hypothesis': second_profile, 'held_exposure_ms': HOLD_TICKS * DT,
        'target_delta_mv': {name: {'tick_49': (voltage[49, 4:] - base[49, 4:]).tolist(),
                                   'held': (voltage[-1, 4:] - base[-1, 4:]).tolist()}
                            for name, voltage in conditions.items()},
        'quiet_bounds': bounds, 'threshold_mv': THRESHOLD,
        'no_first_spike_for_any_positive_gain_at_second_hop': max(
            item['any_gain_upper_mv'] for item in bounds) < THRESHOLD,
    }
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    run(args.inputs, args.output)
