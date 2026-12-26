"""Reconstruct and split the graded Tm input of two recorded native T5 cells."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from .native_ct1_replay import (PARENT_SHA, RATE_PER_CONTACT, REST, TAU_M, TAU_S, TM_RELEASE_TAU,
                                TM_RISE, delay_signal, filtered_deviation, pinned)
from .t5_ct1_local import INPUT_SHA, PREFERRED, T5, metrics
from .t5_vs_opponency import RECEPTOR_TAU_MS


FAMILIES = ('Tm1', 'Tm2', 'Tm4', 'Tm9')
ARMS = ('up', 'down', 'still')
MV_TOLERANCE = 2e-10


def point_before_release(voltage, synapse, dt):
    leak, decay = np.exp(-dt / TAU_M), np.exp(-dt / TAU_S)
    coupling = (leak - decay) * TAU_S / (TAU_M - TAU_S)
    previous_v = np.concatenate((np.full_like(voltage[:1], REST), voltage[:-1]))
    previous_s = np.concatenate((np.zeros_like(synapse[:1]), synapse[:-1]))
    return REST + leak * (previous_v - REST) + coupling * previous_s


def family_conductance(source_mv, weights, dt, delay):
    release_delta = .5 * np.tanh(.5 * (source_mv - REST) / TM_RISE)
    release = filtered_deviation(release_delta, dt, TM_RELEASE_TAU)
    routed = (release @ weights) * RATE_PER_CONTACT
    return filtered_deviation(delay_signal(routed, delay), dt, RECEPTOR_TAU_MS)


def at_voltage(before, conductance, tonic, dt):
    saturation = -np.expm1(-dt * conductance)
    return before - before * saturation + REST * -np.expm1(-dt * tonic)


def replay(synapse, conductance, tonic, dt):
    leak, decay = np.exp(-dt / TAU_M), np.exp(-dt / TAU_S)
    coupling = (leak - decay) * TAU_S / (TAU_M - TAU_S)
    voltage, current = REST, 0.
    history = np.empty_like(conductance)
    saturation = -np.expm1(-dt * conductance)
    tonic_term = REST * -np.expm1(-dt * tonic)
    for tick, fraction in enumerate(saturation):
        before = REST + leak * (voltage - REST) + coupling * current
        voltage = before - before * fraction + tonic_term
        history[tick] = voltage
        current = synapse[tick]
    return history


def summarize_harmonic(conductance, basis):
    components = basis @ conductance
    total = float(abs(components.sum()))
    sum_of_magnitudes = float(np.abs(components).sum())
    return {
        'family_mean_rate_per_ms': dict(zip(FAMILIES, conductance.mean(axis=0).tolist())),
        'family_f1_real_imag_per_ms': {family: [float(value.real), float(value.imag)]
                                      for family, value in zip(FAMILIES, components, strict=True)},
        'net_f1_rate_per_ms': total,
        'net_f1_fraction_of_sum_of_magnitudes': total / sum_of_magnitudes if sum_of_magnitudes else None,
    }


def run(parent_dir, anatomy_path):
    parent = json.loads(pinned(parent_dir / 'result.json', PARENT_SHA))
    anatomy = json.loads(pinned(anatomy_path, INPUT_SHA))
    if (parent['engineering_pass'] is not True or parent['graph_sha256'] != anatomy['graph_sha256']
            or parent['anatomy_sha256'] != INPUT_SHA or parent['induction'] != 0):
        raise ValueError('expected matching native OFF parent, graph and anatomy')
    dt, n = parent['dt_ms'], parent['window_ticks']
    if not np.isclose(n * dt, 1000., rtol=0., atol=1e-10):
        raise ValueError('a 1-Hz estimate requires the original full second')
    delay, remainder = divmod(parent['earliest_causal_t5_tick'] - parent['exposure_ticks'] - 2, 3)
    if delay <= 0 or remainder:
        raise ValueError('unexpected parent routing phase')
    basis = (2. / n) * np.exp(-2j * np.pi * np.arange(n) / n)
    monitor = {body: i for i, body in enumerate(parent['monitor_order'])}
    totals, traces = {}, {}
    with np.load(BytesIO(pinned(parent_dir / 'traces.npz', parent['traces_sha256'])), allow_pickle=False) as saved:
        for target in T5:
            rows = [(source, count) for source, post, count in parent['t5_route'] if post == int(target)]
            if not rows or any(count <= 0 for _, count in rows) or len(dict(rows)) != len(rows):
                raise ValueError(f'invalid source coverage for T5 {target}')
            tm = [monitor[source] for source, _ in rows]
            column = monitor[int(target)]
            weight = np.array([[contacts if anatomy['sources'][str(source)]['family'] == family else 0
                                for family in FAMILIES] for source, contacts in rows])
            np.testing.assert_array_equal(weight.sum(axis=1), [count for _, count in rows])
            tonic = float(weight.sum() * .5 * RATE_PER_CONTACT)
            controls = {name: {} for name in ('intact', *FAMILIES)}
            by_arm = {}
            for arm in ARMS:
                if np.any(saved[f'{arm}_spikes'][:, [*tm, column]]):
                    raise ValueError('recorded reset requires a different reconstruction')
                v, s = (saved[f'{arm}_{field}'] for field in ('point_voltage', 'point_synapse'))
                pre_tm = point_before_release(v[:, tm], s[:, tm], dt)
                f = family_conductance(pre_tm, weight, dt, delay)
                g = tonic + f.sum(axis=1)
                before = point_before_release(v[:, column], s[:, column], dt)
                step_error = float(np.abs(at_voltage(before, g, tonic, dt) - v[:, column]).max())
                intact = replay(s[:, column], g, tonic, dt)
                replay_error = float(np.abs(intact - v[:, column]).max())
                if max(step_error, replay_error) > MV_TOLERANCE:
                    raise ValueError(f'T5 {target} {arm} errors: {step_error:.4g}, {replay_error:.4g} mV')
                controls['intact'][arm] = intact
                for index, family in enumerate(FAMILIES):
                    # Keep tonic release on that family and all other arriving conductance unchanged.
                    controls[family][arm] = replay(s[:, column], g - f[:, index], tonic, dt)
                by_arm[arm] = {**summarize_harmonic(f, basis), 'single_step_error_mv': step_error,
                               'replay_error_mv': replay_error}
                traces[f'{target}_{arm}_family_rate_delta'] = f
            contrast = {label: metrics({arm: arms[arm] - arms['still'] for arm in ('up', 'down')},
                                       PREFERRED[target], dt_ms=dt) for label, arms in controls.items()}
            if np.any(traces[f'{target}_still_family_rate_delta']):
                raise ValueError(f'T5 {target} has a nonstationary still control')
            totals[target] = {'source_pairs': len(rows), 'contacts_by_family': dict(zip(FAMILIES,
                              weight.sum(axis=0).tolist())), 'by_stimulus': by_arm, 'held_family': contrast}
    return {'scope': 'archived two-T5 native OFF observations; Tm histories and ordinary point inputs frozen',
            'graph_sha256': parent['graph_sha256'], 'parent_result_sha256': PARENT_SHA,
            'parent_trace_sha256': parent['traces_sha256'], 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
            'dt_ms': dt, 'delay_ticks': delay, 'families': FAMILIES, 'targets': totals,
            'physiology_accepted': False}, traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'anatomy', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    result, traces = run(args.parent, args.anatomy)
    args.output.mkdir()
    archive = args.output / 'conductance.npz'
    np.savez_compressed(archive, **traces)
    result['conductance_trace_sha256'] = sha256(archive.read_bytes()).hexdigest()
    (args.output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf8')
    for body, target in result['targets'].items():
        print(body, {arm: row['net_f1_fraction_of_sum_of_magnitudes']
                     for arm, row in target['by_stimulus'].items()},
              {label: values['pd_nd_peak_index'] for label, values in target['held_family'].items()})


if __name__ == '__main__':
    main()
