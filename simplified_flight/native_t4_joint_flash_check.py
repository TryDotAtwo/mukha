"""Locate missing optical responses upstream of the resident joint T4d receiver."""

import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from .native_l2_flash_check import FLASH_TICKS, MOTOR_BODIES, frame, screen
from .native_l3_l4_cut_check import observe
from .native_t4_joint_check import ACH, GLU, Anatomy, GRAPH_ID, TARGET, digest, exact, make_circuit, setup


END = 900
FLOOR = 1e-8
PARENT_HASH = '4197502f0e8cba63662d288f0dea93654b787b43d9b1564682eef67653346748'


def witnesses(args, projector, eyes, paths, families):
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    indices, strengths = projector.project(eyes)
    illuminated = set(map(int, anatomy.ids[indices[np.abs(strengths) > 1e-12]]))
    l1 = {pre for name in ('Mi1', 'Tm3') for relay, _, _ in families[name]
          for pre, _, _ in anatomy.typed(anatomy.inputs(relay), 'L1')}
    l3 = {pre for relay, _, _ in families['Mi9'] for pre, _, _ in anatomy.typed(anatomy.inputs(relay), 'L3')}
    attended_l1 = sorted(post for post in l1 if any(pre in illuminated for pre, _, _ in anatomy.inputs(post)))
    attended_l3 = sorted({post for pre, post, _ in paths['retina_to_l3'] if pre in illuminated and post in l3})
    anatomy.inputs.cache_clear()
    if not attended_l1 or not attended_l3:
        raise ValueError('previous camera flash does not reach the target L1 and L3 branches')
    return {'L1': attended_l1, 'L3': attended_l3} | {
        name: sorted(pre for pre, _, _ in pairs) for name, pairs in families.items()
    } | {'T4d': [TARGET], 'VS': [10112]}


def contrasts(wave, baseline, group, offset):
    values = wave['point_voltage'][:, offset:offset + len(group)]
    change = values - baseline['point_voltage'][:, offset:offset + len(group)]
    rows = np.flatnonzero(np.any(np.abs(change) > FLOOR, axis=1))
    return {'first_tick': int(rows[0]) if len(rows) else None, 'peak_abs_mv': float(np.abs(change).max()),
            'min_mv': float(change.min()), 'max_mv': float(change.max()),
            'spikes': int(wave['spikes'][:, offset:offset + len(group)].sum()),
            'responded_body_ids': [body for body, respond in zip(group, (np.abs(change) > FLOOR).any(axis=0))
                                   if respond]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges', 'l2-edges',
                 'cuda-toolkit-bin', 'parent', 'flash-parent', 'sources', 'phase-parent', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if not args.preflight and args.output.exists():
        raise FileExistsError(args.output)
    if digest(args.phase_parent / 'result.json') != PARENT_HASH:
        raise ValueError('different joint phase parent')
    projector, paths, routes, config, _, inputs = setup(args)
    light, dark, gray = screen(projector._vision, 1.), screen(projector._vision, 0.), frame(0, .5)
    groups = witnesses(args, projector, light, paths, inputs['inputs_pre_csr_contacts'])
    report = {'schema': 'mukha.native-joint-t4-flash.v1', 'graph_sha256': GRAPH_ID, 'parent_sha256': PARENT_HASH,
              'monitor_bodies': groups, 'projector': projector.metadata(), 'ticks': END, 'flash_ticks': FLASH_TICKS,
              'floor_mv': FLOOR, 'physiology_accepted': False}
    if args.preflight:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    import torch

    report['gpu'] = torch.cuda.get_device_name()
    if 'RTX 3070' not in report['gpu']:
        raise RuntimeError('expected the local RTX 3070')
    with closing(make_circuit(args, paths, projector, routes, args.cuda_toolkit_bin, joint_t4=config)) as circuit:
        pilot = circuit.make_pilot(monitor_bodies=sum(groups.values(), []))
        initial = pilot.checkpoint()
        waves = {}
        for name, eyes, hold in (('gray', gray, None), ('light', light, None), ('dark', dark, None),
                                 ('light_glu_held', light, GLU), ('light_ach_held', light, ACH)):
            pilot.restore(initial)
            if hold:
                circuit.hold_candidate_release_at_rest(hold, True)
            waves[name] = observe(pilot, eyes, 0, END)
    comparisons = {'light': 'gray', 'dark': 'gray', 'light_glu_held': 'light', 'light_ach_held': 'light'}
    metrics = {arm: {} for arm in comparisons}
    offset = len(MOTOR_BODIES)
    for cell, group in groups.items():
        for arm, other in comparisons.items():
            metrics[arm][cell] = contrasts(waves[arm], waves[other], group, offset)
        offset += len(group)
    report['contrasts'] = metrics
    gray_voltage = waves['gray']['point_voltage']
    report['gray_voltage_constant_bytewise'] = exact(gray_voltage, np.broadcast_to(gray_voltage[0], gray_voltage.shape))
    report['lit_controls_pass'] = all(metrics['light'][cell]['responded_body_ids'] for cell in ('L1', 'L3'))
    report['light_passes_through_both_routes'] = all(metrics[arm]['T4d']['responded_body_ids']
                                                    for arm in ('light_glu_held', 'light_ach_held'))
    report['source_sha256'] = digest(Path(__file__))
    args.output.mkdir()
    traces = args.output / 'traces.npz'
    np.savez_compressed(traces, bodies=np.array(MOTOR_BODIES + tuple(sum(groups.values(), []))),
                        **{f'{arm}_{name}': x for arm, wave in waves.items() for name, x in wave.items()})
    report['traces_sha256'] = digest(traces)
    (args.output / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report['lit_controls_pass']:
        raise RuntimeError('illumination control failed; see result.json')


if __name__ == '__main__':
    main()
