"""Test native retinal delivery through the L3, Mi9, T4 chemical path."""

import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from .lamina_lai_release_control import exact
from .native_l2_flash_check import (
    DT_MS, FLOOR_MV, FLASH_TICKS, PARENT_SHA, AdaptedFlightVision, Anatomy,
    FlightVision, MOTOR_BODIES, ResidentOrtCircuit, digest, frame, screen,
)
from .native_l2_feedback_sources import FLASH_RESULT
from .native_l3_l4_cut_check import observe
from .resident_lamina_ort_check import PARAMETERS
from .resident_ort_pilot import GradedProjection
from .t5_ct1_slice import GRAPH_ID


FORWARD = 'L3_to_Mi9'
OUTPUT = 'Mi9_to_T4'
RECORD_TICKS = 800
SPLIT = 120
FAMILIES = ('Mi9', 'Mi1', 'Tm3', 'Mi4', 'C3', 'CT1')
IV_SOURCE_SHA = 'cddcea17bf03bbd04bee8ad3955464dcdb65a8d6fae89e5acb66fe064e904dda'


def resolve(args):
    flash = args.flash_parent / 'result.json'
    parent = args.parent / 'result.json'
    paths_file = args.parent / 'paths.json'
    if digest(flash) != FLASH_RESULT or digest(parent) != PARENT_SHA:
        raise ValueError('different flash or native visual parent')
    flash_report = json.loads(flash.read_bytes())
    if digest(paths_file) != flash_report['paths_sha256']:
        raise ValueError('different native path table')
    paths = json.loads(paths_file.read_bytes())
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / 'body_ids.npy', author_vertical=True)
    gray = frame(0, .5)
    projector = AdaptedFlightVision(vision, gray, baseline_scope='uniform gray, 70 by 40 degree frontal flash')
    if projector.metadata() != flash_report['projector']:
        raise ValueError('different retinal projection')
    optical = {'gray': gray, 'light': screen(vision, 1.), 'dark': screen(vision, 0.)}
    ids, drive = projector.project(optical['light'])
    lit_retina = set(map(int, anatomy.ids[ids[np.abs(drive) > 1e-12]]))
    illuminated_l3 = {post for pre, post, _ in paths['retina_to_l3'] if pre in lit_retina}

    t4 = sorted(body for body, kind in anatomy.kind.items()
                if kind in ('T4c', 'T4d') and anatomy.side[body] == 'R')
    t4_inputs = {name: [(pre, post, edge, n) for post in t4
                        for pre, edge, n in anatomy.typed(anatomy.inputs(post), name)]
                 for name in FAMILIES}
    mi9 = sorted({pre for pre, _, _, _ in t4_inputs['Mi9']})
    inputs = [(pre, post, edge, n) for post in mi9
              for pre, edge, n in anatomy.typed(anatomy.inputs(post), 'L3')]
    reached_mi9 = {post for pre, post, _, _ in inputs if pre in illuminated_l3}
    downstream = [row for row in t4_inputs['Mi9'] if row[0] in reached_mi9]
    reach_t4 = sorted({post for _, post, _, _ in downstream})
    upstream = [row for row in inputs if row[1] in reached_mi9]
    sampled_l3 = sorted({pre for pre, _, _, _ in upstream if pre in illuminated_l3})
    if not sampled_l3 or not reached_mi9 or not reach_t4 or not set(reach_t4) <= set(t4):
        raise ValueError('no connected L3 to Mi9 to T4 retinal population')
    monitor = {'L3': sampled_l3, 'Mi9': sorted(reached_mi9), 'T4': reach_t4}
    summary = {}
    for name, pairs in t4_inputs.items():
        summary[name] = {'pairs': len(pairs), 'contacts': sum(row[3] for row in pairs),
                         'sources': len({row[0] for row in pairs}), 'targets': len({row[1] for row in pairs})}
    anatomy.inputs.cache_clear()

    iv = json.loads(args.t4_iv.read_bytes())
    if iv['fig2f_source_sha256'] != IV_SOURCE_SHA:
        raise ValueError('different T4 glutamate current measurement')
    reversal = float(iv['summary']['GFP']['somatic_reversal_mv_median'])
    routes = tuple(GradedProjection(name, tuple((a, b, count) for a, b, _, count in pairs), potential)
                   for name, pairs, potential in ((FORWARD, upstream, 0.), (OUTPUT, downstream, reversal)))
    return projector, optical, paths, monitor, routes, upstream, downstream, summary


def make_circuit(args, paths, projector, routes, toolkit, *, joint_t4=None):
    from male_cns_artificial_profile_20261122 import load_graph

    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    return ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                              projector=projector, cuda_toolkit_bin=toolkit,
                              additional_ort_projections=paths['retina_to_l3'],
                              tm2_projections=paths['lamina_to_tm'], t5_projections=paths['tm_to_t5'],
                              candidate_projections=routes, joint_t4=joint_t4)


def pulse_arms(circuit, optics, monitors, graded):
    pilot = circuit.make_pilot(monitor_bodies=sum(monitors.values(), []))
    initial = pilot.checkpoint()
    arms = {'gray': observe(pilot, optics['gray'], 0, RECORD_TICKS)}
    checks = {}
    conditions = ('intact', 'input_held', 'output_held') if graded else ('ordinary',)
    for polarity in ('dark', 'light'):
        for variant in conditions:
            pilot.restore(initial)
            if graded:
                circuit.hold_candidate_release_at_rest(FORWARD, variant == 'input_held')
                circuit.hold_candidate_release_at_rest(OUTPUT, variant == 'output_held')
            arm = f'{polarity}_{variant}'
            if graded and arm == 'light_intact':
                head = observe(pilot, optics[polarity], 0, SPLIT)
                checkpoint = pilot.checkpoint()
                tail = observe(pilot, optics[polarity], SPLIT, RECORD_TICKS)
                arms[arm] = {key: np.concatenate((trace, tail[key])) for key, trace in head.items()}
                delay = circuit.reference.delay
                queued = np.arange(SPLIT - delay, SPLIT) % len(checkpoint.circuit.candidates[0].route.history)
                counts = [int(np.count_nonzero(now.route.history[queued] != old.route.history[queued]))
                          for now, old in zip(checkpoint.circuit.candidates, initial.circuit.candidates)]
                circuit.hold_candidate_release_at_rest(OUTPUT, True)
                pilot.restore(checkpoint)
                replay = observe(pilot, optics[polarity], SPLIT, SPLIT + 40)
                checks['pending_release_records'] = dict(zip((FORWARD, OUTPUT), counts))
                checks['restore_with_pending_release'] = all(counts) and all(
                    exact(values, tail[key][:40]) for key, values in replay.items())
            else:
                arms[arm] = observe(pilot, optics[polarity], 0, RECORD_TICKS)
            print(f'Completed {arm}', flush=True)
    return arms, checks


def first_contrast(trace):
    changed = np.any(np.abs(trace) > FLOOR_MV, axis=1)
    return int(np.flatnonzero(changed)[0]) if changed.any() else None


def analyze(ordinary, graded, monitors, delay):
    start, groups = len(MOTOR_BODIES), {}
    for name, bodies in monitors.items():
        groups[name] = slice(start, start + len(bodies))
        start += len(bodies)
    stock_gray, candidate_gray = (waves['gray']['point_voltage'] for waves in (ordinary, graded))
    results = {}
    for polarity, sign in (('dark', 1), ('light', -1)):
        stock = ordinary[f'{polarity}_ordinary']['point_voltage']
        active, input_held, output_held = (
            graded[f'{polarity}_{name}']['point_voltage'] for name in ('intact', 'input_held', 'output_held'))
        mi9 = active[:, groups['Mi9']] - input_held[:, groups['Mi9']]
        t4 = active[:, groups['T4']] - output_held[:, groups['T4']]
        t4_input_cut = active[:, groups['T4']] - input_held[:, groups['T4']]
        first_mi9, first_t4 = first_contrast(mi9), first_contrast(t4)
        stock_delta = {name: stock[:, idx] - stock_gray[:, idx] for name, idx in groups.items()}
        results[polarity] = {
            'stock_max_abs_mv': {name: float(np.abs(trace).max()) for name, trace in stock_delta.items()},
            'stock_spike_counts': {name: int(ordinary[f'{polarity}_ordinary']['spikes'][:, idx].sum())
                                   for name, idx in groups.items()},
            'candidate_spike_counts': {name: int(graded[f'{polarity}_intact']['spikes'][:, idx].sum())
                                       for name, idx in groups.items()},
            'first_input_clamp_contrast_tick': first_mi9, 'first_output_clamp_contrast_tick': first_t4,
            'mi9_mean_peak_expected_direction_mv': float((sign * mi9.mean(axis=1)).max()),
            't4_mean_peak_expected_direction_mv': float((-sign * t4.mean(axis=1)).max()),
            't4_input_cut_mean_peak_expected_direction_mv': float((-sign * t4_input_cut.mean(axis=1)).max()),
            'mi9_recruited': int(np.any(np.abs(mi9) > FLOOR_MV, axis=0).sum()),
            't4_recruited': int(np.any(np.abs(t4) > FLOOR_MV, axis=0).sum()),
            'unchanged_l3_with_each_clamp': all(exact(active[:, groups['L3']], control[:, groups['L3']])
                                                for control in (input_held, output_held)),
            'unchanged_mi9_with_output_clamp': exact(active[:, groups['Mi9']], output_held[:, groups['Mi9']]),
            'no_early_contrast': exact(active[:2*delay + 1, groups['Mi9']], input_held[:2*delay + 1, groups['Mi9']])
                                 and exact(active[:3*delay + 2, groups['T4']], output_held[:3*delay + 2, groups['T4']]),
        }
    gray = exact(stock_gray, candidate_gray)
    passed = gray and all(
        row['first_input_clamp_contrast_tick'] is not None and row['first_output_clamp_contrast_tick'] is not None
        and row['mi9_mean_peak_expected_direction_mv'] > FLOOR_MV
        and row['t4_mean_peak_expected_direction_mv'] > FLOOR_MV
        and row['t4_input_cut_mean_peak_expected_direction_mv'] > FLOOR_MV
        and row['unchanged_l3_with_each_clamp'] and row['unchanged_mi9_with_output_clamp'] and row['no_early_contrast']
        for row in results.values())
    return {'polarity': results, 'gray_stock_candidate_equal': gray, 'causal_path_checks_pass': passed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges',
                 'l2-edges', 'cuda-toolkit-bin', 'parent', 'flash-parent', 't4-iv', 'output'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if args.output.exists() and not args.preflight:
        raise FileExistsError(args.output)
    projector, optics, paths, monitors, routes, upstream, downstream, summary = resolve(args)
    report = {'schema': 'mukha.native-t4-retinal-disinhibition.v1', 'graph_sha256': GRAPH_ID,
              'program_sha256': digest(Path(__file__)), 'flash_parent_sha256': FLASH_RESULT,
              't4_iv_sha256': digest(args.t4_iv), 'dt_ms': DT_MS, 'flash_ticks': FLASH_TICKS,
              'record_ticks': RECORD_TICKS, 'split_tick': SPLIT, 'monitor_bodies': monitors,
              'right_t4_cd_input_census': summary, 'candidate_edges_pre_post_csr_count': {
                  FORWARD: upstream, OUTPUT: downstream}, 't4_reversal_mv': routes[1].reversal_mv,
              'engineering_kinetics': PARAMETERS,
              'physiological_acceptance': False}
    if args.preflight:
        with closing(make_circuit(args, paths, projector, routes, None)) as circuit:
            assert circuit.reference.dt == DT_MS
            print(json.dumps({'body_counts': {key: len(value) for key, value in monitors.items()},
                              'pairs': [len(upstream), len(downstream)], 'delay': circuit.reference.delay,
                              't4_cd_census': summary}, allow_nan=False))
        return
    import torch

    report['gpu'] = torch.cuda.get_device_name()
    if 'RTX 3070' not in report['gpu']:
        raise RuntimeError('the native comparison requires the local RTX 3070')
    args.output.mkdir(exist_ok=False)
    with closing(make_circuit(args, paths, projector, (), args.cuda_toolkit_bin)) as stock:
        ordinary, _ = pulse_arms(stock, optics, monitors, False)
    with closing(make_circuit(args, paths, projector, routes, args.cuda_toolkit_bin)) as candidate:
        delay = candidate.reference.delay
        assert candidate.reference.dt == DT_MS
        graded, checks = pulse_arms(candidate, optics, monitors, True)
    report.update(analyze(ordinary, graded, monitors, delay))
    report.update(checks)
    saved = args.output / 'traces.npz'
    np.savez_compressed(saved, bodies=np.array(MOTOR_BODIES + tuple(sum(monitors.values(), []))),
                        **{f'{scope}_{arm}_{field}': values for scope, waves in (('stock', ordinary), ('graded', graded))
                           for arm, fields in waves.items() for field, values in fields.items()})
    report['traces_sha256'] = digest(saved)
    (args.output / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    if not (report['causal_path_checks_pass'] and report['restore_with_pending_release']):
        raise RuntimeError('native T4 causal or restore check failed; see result.json')


if __name__ == '__main__':
    main()
