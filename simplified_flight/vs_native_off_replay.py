"""Drive a joint LPi/VS membrane from saved full-MaleCNS OFF population voltages."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .lamina_ort import LaminaOrt
from .t5_vs_opponency import (ACH_REVERSAL_MV, DELAY_TICKS, DT_MS, GLUCL_REVERSAL_MV,
                             GRAPH_ID, MEMBRANE_TAU_MS, RELEASE_RISE_MV,
                             RELEASE_TAU_MS, RECEPTOR_TAU_MS, REST_MV)
from .vs_visual_population import Anatomy, VS


PARENT_SHA = 'fc7694e1437519055c998ae76e461edf111f62d980b5cf746a0a9e6c14f46128'
LEAK = 1. / MEMBRANE_TAU_MS
TONIC_OVER_LEAK = .25
THRESHOLD_MV = 1e-8
READOUT = slice(round(200 / DT_MS), round(1000 / DT_MS))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def population(anatomy):
    direct = [(cell, VS, n) for cell, _, n in anatomy.typed(anatomy.inputs(VS), 'T5d')]
    inhibitory = [(cell, VS, n) for cell, _, n in anatomy.typed(anatomy.inputs(VS), 'LPi34')]
    relay = [(cell, lpi, n) for lpi, _, _ in inhibitory
             for cell, _, n in anatomy.typed(anatomy.inputs(lpi), 'T5c')]
    return {'T5d_to_VS': direct, 'T5c_to_LPi': relay, 'LPi34_to_VS': inhibitory}


def owner(rows, reversal):
    pre, post, contacts = np.asarray(rows, dtype=np.int64).T
    mean_contacts = contacts.sum() / len(np.unique(post))
    rate = (2. * TONIC_OVER_LEAK * LEAK) / mean_contacts
    return LaminaOrt(pre, post, contacts, dt_ms=DT_MS, delay_ticks=DELAY_TICKS,
                     release_tau_ms=RELEASE_TAU_MS, receptor_tau_ms=RECEPTOR_TAU_MS,
                     rise_mv=RELEASE_RISE_MV, release_midpoint_mv=REST_MV,
                     baseline_pre_mv=REST_MV, chloride_mv=reversal,
                     max_rate_per_contact_ms=rate)


def membrane(delta, *routes):
    # The constant holding current establishes the declared common resting potential.
    # Work in voltage relative to rest, with this holding current subtracted analytically.
    conductance = LEAK + sum(g for g, _, _ in routes)
    drive = sum((g - tonic) * (reversal - REST_MV) for g, tonic, reversal in routes)
    transition = -np.expm1(-DT_MS * conductance)
    return delta + transition * (drive / conductance - delta)


def replay(paths, body_ids, voltage, *, hold_lpi):
    exc, rel, inh = (owner(paths[key], reversal) for key, reversal in (
        ('T5d_to_VS', ACH_REVERSAL_MV), ('T5c_to_LPi', ACH_REVERSAL_MV),
        ('LPi34_to_VS', GLUCL_REVERSAL_MV)))
    if not np.array_equal(rel.target_indices, inh.source_indices):
        raise ValueError('opponent relays differ between route boundaries')
    observed = {int(body): i for i, body in enumerate(body_ids)}
    baseline = np.full((len(voltage), 1), REST_MV)
    padded = np.hstack((voltage, baseline))
    columns = lambda source: [observed.get(int(body), len(body_ids)) for body in source]
    direct_samples, relay_samples = (padded[:, columns(route.source_indices)] for route in (exc, rel))
    tonic_exc, tonic_rel, tonic_inh = (route.baseline_conductance_rate_per_ms for route in (exc, rel, inh))
    vs, lpi = np.zeros(1), np.zeros(len(tonic_rel))
    result = np.empty((len(voltage), 3))
    for tick, (direct, relay) in enumerate(zip(direct_samples, relay_samples)):
        g_exc, g_rel, g_inh = (route.conductance_rate_per_ms for route in (exc, rel, inh))
        vs = membrane(vs, (g_exc, tonic_exc, ACH_REVERSAL_MV), (g_inh, tonic_inh, GLUCL_REVERSAL_MV))
        lpi = membrane(lpi, (g_rel, tonic_rel, ACH_REVERSAL_MV))
        result[tick] = vs[0], (g_exc - tonic_exc)[0], (g_inh - tonic_inh)[0]
        exc.advance(tick, direct, REST_MV + vs)
        rel.advance(tick, relay, REST_MV + lpi)
        inh.advance(tick, np.full_like(lpi, REST_MV) if hold_lpi else REST_MV + lpi, REST_MV + vs)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'receptor-table', 'parent', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    parent = args.parent / 'result.json'
    parent_sha = digest(parent)
    record = json.loads(parent.read_bytes())
    if (parent_sha != PARENT_SHA or record['graph_sha256'] != GRAPH_ID or record['dt_ms'] != DT_MS
            or record['author_vertical'] is not True or record['engineering_pass'] is not True):
        raise ValueError(f'expected the pinned native population archive, got {parent_sha}')
    paths = population(Anatomy(args.graph_dir, args.receptor_table))
    original_paths, source = (args.parent / name for name in ('paths.json', 'traces.npz'))
    if digest(original_paths) != record['paths_sha256'] or digest(source) != record['traces_sha256']:
        raise ValueError('native population data differs from receipt')
    expected = json.loads(original_paths.read_bytes())
    if any(sorted(paths[key]) != sorted(map(tuple, expected[key])) for key in ('T5d_to_VS', 'T5c_to_LPi')):
        raise ValueError('recorded T5 contact mapping differs from current CSR')
    with np.load(source, allow_pickle=False) as samples:
        ids, still = samples['bodies'], samples['still']
        if (ids.shape != (986,) or len(np.unique(ids)) != len(ids) or still.shape != (10000, len(ids))
                or not np.all(still == REST_MV)):
            raise ValueError('invalid native population baseline')
        traces = {'still': replay(paths, ids, still, hold_lpi=False)}
        for arm in ('up', 'down'):
            voltage = samples[arm]
            if voltage.shape != still.shape or not np.isfinite(voltage).all():
                raise ValueError(f'invalid native voltage for {arm}')
            traces[arm] = replay(paths, ids, voltage, hold_lpi=False)
            traces[arm + '_held'] = replay(paths, ids, voltage, hold_lpi=True)

    phase_ok = not np.any(traces['still'])
    summary = {}
    for arm in ('up', 'down'):
        dynamic, held = traces[arm], traces[arm + '_held']
        phase_ok &= np.array_equal(dynamic[:, 1], held[:, 1]) and not np.any(held[:, 2])
        phase_ok &= not np.any(dynamic[:record['first_possible_effect_tick'] + DELAY_TICKS + 1])
        vp, hp = dynamic[READOUT, 0], held[READOUT, 0]
        summary[arm] = {'mean_vs_mv': float(vp.mean()), 'mean_lpi_held_mv': float(hp.mean()),
                        'lpi_mean_effect_mv': float((vp - hp).mean()),
                        'vs_peak_min_max_mv': [float(dynamic[:, 0].min()), float(dynamic[:, 0].max())]}
    if not phase_ok or not all(abs(result['lpi_mean_effect_mv']) > THRESHOLD_MV for result in summary.values()):
        raise RuntimeError('no distinguishing delivery with the declared phase/control')
    directions = (summary['down']['mean_vs_mv'] > THRESHOLD_MV
                  and summary['up']['mean_vs_mv'] < -THRESHOLD_MV
                  and summary['up']['lpi_mean_effect_mv'] < -THRESHOLD_MV)
    payload = {'graph_sha256': GRAPH_ID, 'parent_result_sha256': parent_sha,
               'parent_trace_sha256': record['traces_sha256'], 'program_sha256': digest(Path(__file__)),
               'scope': 'saved native right OFF input, local joint membrane with held tonic and no network feedback',
               'dt_ms': DT_MS, 'mean_window_ms': [200, 1000], 'tonic_over_leak_per_route': TONIC_OVER_LEAK,
               'contacts': {key: [len(rows), sum(n for _, _, n in rows)] for key, rows in paths.items()},
               'columns': ['delta_VS_mV', 'delta_ACh_rate_per_ms', 'delta_GluCl_rate_per_ms'],
               'results': summary, 'delivery_check_pass': bool(phase_ok),
               'expected_direction_check_pass': bool(directions), 'physiology_accepted': False}
    args.output.mkdir()
    trace_path = args.output / 'traces.npz'
    np.savez_compressed(trace_path, **traces)
    payload['traces_sha256'] = digest(trace_path)
    result = json.dumps(payload, indent=2, allow_nan=False) + '\n'
    (args.output / 'result.json').write_text(result, encoding='utf8')
    print(result)


if __name__ == '__main__':
    main()
