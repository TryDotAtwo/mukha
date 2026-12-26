"""Trace graded L1 input into Mi1, Tm3 and T4d under a retinal flash."""

import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from .native_l2_flash_check import FLASH_TICKS, MOTOR_BODIES, frame, screen
from .native_l3_l4_cut_check import observe
from .native_t4_joint_check import ACH, GLU, Anatomy, GRAPH_ID, GradedProjection, digest, exact, make_circuit, setup
from .native_t4_joint_flash_check import END, FLOOR, contrasts, witnesses
from .resident_lamina_ort_check import PARAMETERS


L1 = 'L1_Mi1_Tm3_inhibitory'
PARENT_HASH = 'b0b2d26b5096db93517de55a62d22864606f4c312cdc01d4efc7aa6185f11820'
SPLIT = 180


def resolve(args):
    parent_file = args.previous / 'result.json'
    traces = args.previous / 'traces.npz'
    if digest(parent_file) != PARENT_HASH:
        raise ValueError('unexpected flash parent')
    parent = json.loads(parent_file.read_bytes())
    if digest(traces) != parent['traces_sha256']:
        raise ValueError('unexpected parent traces')
    projector, paths, routes, config, _, inputs = setup(args)
    light, dark, gray = screen(projector._vision, 1.), screen(projector._vision, 0.), frame(0, .5)
    groups = witnesses(args, projector, light, paths, inputs['inputs_pre_csr_contacts'])
    if groups != parent['monitor_bodies'] or projector.metadata() != parent['projector']:
        raise ValueError('observer or frames differ from parent')
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    links = {family: [(pre, post, edge, count) for post in groups[family]
                      for pre, edge, count in anatomy.typed(anatomy.inputs(post), 'L1')]
             for family in ('Mi1', 'Tm3')}
    anatomy.inputs.cache_clear()
    lit_relays = {family: sorted({post for pre, post, _, _ in edges if pre in groups['L1']})
                  for family, edges in links.items()}
    if not all(lit_relays.values()):
        raise ValueError('illuminated L1 witnesses are absent for one relay class')
    pairs = [(pre, post, count) for edges in links.values() for pre, post, _, count in edges]
    routes = (*routes, GradedProjection(L1, tuple(pairs), PARAMETERS['chloride_mv']))
    return projector, paths, routes, config, groups, (gray, light, dark), traces, links, lit_relays


def series(pilot, circuit, eyes, snapshot):
    name_by_gate = {'light_l1_held': L1, 'light_mi9_held': GLU, 'light_ach_held': ACH}
    gray, light, dark = eyes
    arms = (('gray', gray), ('light_intact', light), ('dark_intact', dark),
            ('light_l1_held', light), ('light_mi9_held', light), ('light_ach_held', light), ('dark_l1_held', dark))
    waves, replay = {}, {}
    for name, image in arms:
        pilot.restore(snapshot)
        gate = L1 if name == 'dark_l1_held' else name_by_gate.get(name)
        if gate is not None:
            circuit.hold_candidate_release_at_rest(gate, True)
        if name == 'light_intact':
            prefix = observe(pilot, image, 0, SPLIT)
            saved = pilot.checkpoint()
            tail = observe(pilot, image, SPLIT, END)
            waves[name] = {field: np.concatenate((result, tail[field])) for field, result in prefix.items()}
            pilot.restore(saved)
            repeat = observe(pilot, image, SPLIT, SPLIT + 40)
            replay['bytewise'] = all(exact(array, tail[field][:len(array)]) for field, array in repeat.items())
            delay = circuit.reference.delay
            delay_indices = np.arange(SPLIT - delay, SPLIT) % (delay + 1)
            initial = {item.name: item.route for item in snapshot.circuit.candidates}
            replay['pending_records'] = {
                item.name: int(np.count_nonzero(item.route.history[delay_indices]
                                                != initial[item.name].history[delay_indices]))
                for item in saved.circuit.candidates if item.name in (L1, GLU, ACH)}
        else:
            waves[name] = observe(pilot, image, 0, END)
    return waves, replay


def analyze(groups, waves, parent_trace, delay, lit_relays):
    pairs = {'light_l1': ('light_intact', 'light_l1_held'), 'dark_l1': ('dark_intact', 'dark_l1_held'),
             'light_mi9': ('light_intact', 'light_mi9_held'), 'light_ach': ('light_intact', 'light_ach_held')}
    metrics = {name: {} for name in pairs}
    offset = len(MOTOR_BODIES)
    for family, group in groups.items():
        for key, (arm, no) in pairs.items():
            metrics[key][family] = contrasts(waves[arm], waves[no], group, offset)
        offset += len(group)
    with np.load(parent_trace, allow_pickle=False) as old:
        same_parent = {mode: all(exact(waves[arm][k], old[f'{mode}_{k}']) for k in waves[arm])
                       for mode, arm in (('gray', 'gray'), ('light', 'light_l1_held'), ('dark', 'dark_l1_held'))}
    relay_checks = {}
    for family in ('Mi1', 'Tm3'):
        on, off = (metrics[f'{polarity}_l1'][family] for polarity in ('light', 'dark'))
        relay_checks[family] = (
            on['max_mv'] > FLOOR and off['min_mv'] < -FLOOR
            and set(lit_relays[family]).issubset(on['responded_body_ids'])
            and set(lit_relays[family]).issubset(off['responded_body_ids'])
            and on['first_tick'] >= 2 * delay and off['first_tick'] >= 2 * delay)
    ach = metrics['light_ach']['T4d']
    t4 = metrics['light_l1']['T4d']
    checks = {
        'matching_parent_when_held': same_parent, 'relay_checks': relay_checks,
        'L1_measured_unchanged': all(metrics[contrast]['L1']['peak_abs_mv'] == 0. for contrast in pairs),
        'ACh_hold_preserves_relays': all(metrics['light_ach'][family]['peak_abs_mv'] == 0.
                                         for family in ('Mi1', 'Tm3')),
        'glutamate_route_still_active': metrics['light_mi9']['T4d']['peak_abs_mv'] > FLOOR,
        'L1_and_ACh_both_reach_T4': (ach['max_mv'] > FLOOR and t4['max_mv'] > FLOOR
                                    and min(ach['first_tick'], t4['first_tick']) >= 3 * delay + 1),
        'ACh_hold_returns_T4_to_Glu_only': exact(waves['light_ach_held']['point_voltage'][:, -2],
                                                  waves['light_l1_held']['point_voltage'][:, -2]),
    }
    motor_spikes = {name: int(arm['spikes'][:, :len(MOTOR_BODIES)].sum()) for name, arm in waves.items()}
    return metrics, checks, motor_spikes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges', 'l2-edges',
                 'cuda-toolkit-bin', 'parent', 'flash-parent', 'sources', 'previous', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if not args.preflight and args.output.exists():
        raise FileExistsError(args.output)
    projector, paths, routes, config, groups, eyes, old, links, lit_relays = resolve(args)
    toolkit = None if args.preflight else args.cuda_toolkit_bin
    report = {'schema': 'mukha.native-t4-l1-flash.v1', 'graph_sha256': GRAPH_ID, 'parent_sha256': PARENT_HASH,
              'projector': projector.metadata(), 'fluorescence_used': False, 'ticks': END, 'flash_ticks': FLASH_TICKS,
              'split_tick': SPLIT, 'floor_mv': FLOOR, 'body_ids': groups, 'lit_relays': lit_relays,
              'replaced_pre_post_csr_contacts': links, 'hypothetical_parameters': PARAMETERS,
              'physiology_accepted': False}
    if toolkit is not None:
        import torch

        report['gpu'] = torch.cuda.get_device_name()
        if 'RTX 3070' not in report['gpu']:
            raise RuntimeError('expected the local RTX 3070')
    with closing(make_circuit(args, paths, projector, routes, toolkit, joint_t4=config)) as circuit:
        pilot = circuit.make_pilot(monitor_bodies=sum(groups.values(), []))
        if args.preflight:
            test = observe(pilot, eyes[1], 0, 1)
            print(json.dumps({'first_tick_shape': list(test['point_voltage'].shape), 'lit_relays': lit_relays,
                              'pair_counts': {name: len(edges) for name, edges in links.items()}}, allow_nan=False))
            return
        waves, replay = series(pilot, circuit, eyes, pilot.checkpoint())
        metrics, checks, motor_spikes = analyze(groups, waves, old, circuit.reference.delay, lit_relays)
    report.update(contrasts=metrics, checks=checks, replay=replay, motor_spikes=motor_spikes,
                  source_sha256=digest(Path(__file__)))
    passed = (all(checks['matching_parent_when_held'].values()) and all(checks['relay_checks'].values())
              and all(value for value in checks.values() if type(value) is bool)
              and replay['bytewise'] and all(replay['pending_records'].values()))
    report['delivery_assay_pass'] = passed
    args.output.mkdir()
    trace_file = args.output / 'traces.npz'
    np.savez_compressed(trace_file, bodies=np.array(MOTOR_BODIES + tuple(sum(groups.values(), []))),
                        **{f'{arm}_{name}': x for arm, wave in waves.items() for name, x in wave.items()})
    report['traces_sha256'] = digest(trace_file)
    (args.output / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps({'result': str(args.output), 'checks': checks, 'replay': replay, 'pass': passed}, allow_nan=False))
    if not passed:
        raise RuntimeError('L1→Mi1/Tm3 causal assay failed; see result.json')


if __name__ == '__main__':
    main()
