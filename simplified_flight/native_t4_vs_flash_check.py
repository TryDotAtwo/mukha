"""Trace the physical flash through the verified T4d to its MaleCNS VS target."""

import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from .native_l3_l4_cut_check import observe
from .native_t4_joint_check import Anatomy, GRAPH_ID, TARGET, GradedProjection, digest, exact, make_circuit
from .native_t4_l1_flash_check import END, FLOOR, MOTOR_BODIES, PARAMETERS, resolve
from .t5_vs_opponency import ACH_REVERSAL_MV


VS = 10112
BRANCH = 'T4d_VS'
CONTACTS = 29
EDGE = 174242
L1_PARENT = '601a246c26e226c8d8e4da7be1eb71fe62901ae8b8c4414a4155482fc062c49a'
TOLERANCE = 2e-10


def parent(args, groups):
    result, traces = (args.l1_parent / filename for filename in ('result.json', 'traces.npz'))
    if digest(result) != L1_PARENT:
        raise ValueError('unexpected L1 visual parent')
    report = json.loads(result.read_bytes())
    if digest(traces) != report['traces_sha256'] or groups != report['body_ids']:
        raise ValueError('unexpected L1 parent trace or observation layout')
    with np.load(traces, allow_pickle=False) as old:
        old_waves = {name: old[name] for name in old.files}
    t4 = int(np.flatnonzero(old_waves['bodies'] == TARGET)[0])
    gray = old_waves['gray_point_voltage'][:, t4]
    if not exact(gray, np.broadcast_to(gray[0], gray.shape)):
        raise ValueError('T4d requires a stationary receptor baseline')
    return old_waves, t4, gray[0].item()


def compare(ref, route, tonic, actual, held, old, t4, vs, polarity):
    samples = actual['point_voltage'][:, t4]
    if actual['spikes'][:, (t4, vs)].any():
        raise ValueError('T4 or VS spiked during the declared subthreshold comparison')
    start = route.checkpoint()
    v, s = ref.rest, 0.
    expected = np.empty(END)
    for tick, sample in enumerate(samples):
        v = ref.rest + ref.a * (v - ref.rest) + ref.c * s
        v += route.advance(tick, [sample], [v])[0] - tonic[0]
        s = actual['point_synapse'][tick, vs]
        expected[tick] = v
    route.restore(start)
    vs_change = actual['point_voltage'][:, vs] - held['point_voltage'][:, vs]
    old_gray = old['gray_point_voltage'][0, t4]
    source_change = samples - old_gray
    first_source = np.flatnonzero(source_change != 0.)
    nonzero = np.flatnonzero(np.abs(vs_change) > FLOOR)
    first = int(nonzero[0]) if len(nonzero) else None
    peak = float(np.max(np.abs(vs_change)))
    slope = .25 / PARAMETERS['rise_mv']
    g_bound = CONTACTS * PARAMETERS['max_rate_per_contact_ms'] * slope * np.max(np.abs(source_change))
    bound = float((ACH_REVERSAL_MV - ref.rest) * ref.dt * g_bound / (1. - ref.a))
    error = float(np.max(np.abs(expected - actual['point_voltage'][:, vs])))
    sign = 1. if polarity == 'light' else -1.
    unchanged = [i for i in range(len(old['bodies'])) if i != vs]
    parent_fields = all(exact(values[:, unchanged], old[f'{polarity}_intact_{field}'][:, unchanged])
                        for field, values in actual.items())
    held_fields = all(exact(values, old[f'{polarity}_intact_{field}']) for field, values in held.items())
    passed = (first is not None and len(first_source) > 0 and first >= first_source[0] + ref.delay
              and np.max(sign * vs_change) > FLOOR and float(np.min(sign * vs_change)) >= -FLOOR
              and error <= TOLERANCE and peak <= bound + TOLERANCE and parent_fields and held_fields)
    return {'pass': bool(passed), 'first_exact_presynaptic_tick': int(first_source[0]) if len(first_source) else None,
            'first_VS_tick_above_floor': first, 'peak_abs_VS_mv': peak,
            'peak_signed_VS_mv': float(sign * np.max(sign * vs_change)), 'peak_bound_VS_mv': bound,
            'cpu_replay_max_error_mv': error, 'held_matches_parent': held_fields,
            'all_other_monitored_nodes_match_parent': parent_fields}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges', 'l2-edges',
                 'cuda-toolkit-bin', 'parent', 'flash-parent', 'sources', 'previous', 'l1-parent', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if not args.preflight and args.output.exists():
        raise FileExistsError(args.output)
    projector, paths, routes, config, groups, eyes, _, _, _ = resolve(args)
    study, t4, baseline = parent(args, groups)
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    anatomy.verify_pair((TARGET, VS, CONTACTS, EDGE))
    anatomy.inputs.cache_clear()
    vs = int(np.flatnonzero(study['bodies'] == VS)[0])
    routes = (*routes, GradedProjection(BRANCH, ((TARGET, VS, CONTACTS),), ACH_REVERSAL_MV,
                                       baseline_pre_mv=baseline, release_midpoint_mv=baseline))
    toolkit = None if args.preflight else args.cuda_toolkit_bin
    report = {'schema': 'mukha.t4d-to-VS-physical-flash.v1', 'graph_sha256': GRAPH_ID,
              'retinal_parent_sha256': L1_PARENT, 'pre_post_contacts_csr': (TARGET, VS, CONTACTS, EDGE),
              'baseline_pre_mv': baseline, 'release_midpoint_mv': baseline,
              'reversal_mv': ACH_REVERSAL_MV, 'engineering_kinetics': {
                  name: value for name, value in PARAMETERS.items() if name != 'chloride_mv'},
              'ticks': END, 'floor_mv': FLOOR, 'physiology_accepted': False}
    if toolkit is not None:
        import torch

        report['gpu'] = torch.cuda.get_device_name()
        if 'RTX 3070' not in report['gpu']:
            raise RuntimeError('expected local RTX 3070')
    with closing(make_circuit(args, paths, projector, routes, toolkit, joint_t4=config)) as circuit:
        ref = circuit.reference
        assert ref.point_voltage[ref.joint_membrane.target] == baseline
        pilot = circuit.make_pilot(monitor_bodies=sum(groups.values(), []))
        if args.preflight:
            gray = observe(pilot, eyes[0], 0, 1)
            assert gray['point_voltage'][0, t4] == baseline and gray['point_voltage'][0, vs] == ref.rest
            print(json.dumps(report, allow_nan=False))
            return
        snapshot = pilot.checkpoint()
        waves = {}
        for label, image in zip(('gray', 'light', 'dark'), eyes):
            for held in (False, True):
                pilot.restore(snapshot)
                circuit.hold_candidate_release_at_rest(BRANCH, held)
                waves[label + ('_held' if held else '')] = observe(pilot, image, 0, END)
        report['gray_matches_parent'] = all(exact(wave[field], study[f'gray_{field}'])
                                            for arm, wave in waves.items() if arm.startswith('gray')
                                            for field in wave)
        report['comparisons'] = {
            p: compare(ref, circuit._candidates[BRANCH], circuit._candidate_tonic[BRANCH],
                       waves[p], waves[p + '_held'], study, t4, vs, p)
            for p in ('light', 'dark')
        }
        report['motor_spikes'] = {name: int(wave['spikes'][:, :len(MOTOR_BODIES)].sum())
                                  for name, wave in waves.items()}
    report['delivery_assay_pass'] = report['gray_matches_parent'] and all(
        arm['pass'] for arm in report['comparisons'].values())
    report['source_sha256'] = {name: digest(Path(__file__).with_name(name))
                               for name in (Path(__file__).name, 'resident_ort_pilot.py')}
    args.output.mkdir()
    filename = args.output / 'traces.npz'
    np.savez_compressed(filename, bodies=study['bodies'],
                        **{f'{arm}_{field}': values for arm, wave in waves.items() for field, values in wave.items()})
    report['traces_sha256'] = digest(filename)
    (args.output / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report['delivery_assay_pass']:
        raise RuntimeError('T4d→VS causal assay failed; see result.json')


if __name__ == '__main__':
    main()
