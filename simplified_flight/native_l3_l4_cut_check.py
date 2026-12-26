"""Check graded L3→L4 delivery on the full MaleCNS with direct L2 input cut."""

import argparse
import json
from pathlib import Path

import numpy as np

from .lamina_lai_release_control import collect, exact
from .native_l2_feedback_sources import FLASH_RESULT
from .native_l2_flash_check import (
    AdaptedFlightVision, Anatomy, DT_MS, FLASH_TICKS, FLOOR_MV, FlightVision,
    MOTOR_BODIES, PARENT_SHA, ResidentOrtCircuit, digest, frame, screen,
)


AUDIT_SHA = '3399cf38740e3dd61176e3d77ba4155ee597274578af316eabedca8a4de65920'
END = 800
SPLIT = 40
RESTORE_TICKS = 40
ARMS = ('gray', 'dark', 'light')


def resolve(args):
    population_result = args.parent / 'result.json'
    population_paths = args.parent / 'paths.json'
    flash_result = args.flash_parent / 'result.json'
    flash_trace = args.flash_parent / 'traces.npz'
    if (digest(args.audit) != AUDIT_SHA or digest(population_result) != PARENT_SHA
            or digest(flash_result) != FLASH_RESULT):
        raise ValueError('a pinned comparison input changed')
    flash = json.loads(flash_result.read_bytes())
    if digest(population_paths) != flash['paths_sha256'] or digest(flash_trace) != flash['traces_sha256']:
        raise ValueError('different archived routes or flash waveforms')
    paths = json.loads(population_paths.read_bytes())
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / 'body_ids.npy', author_vertical=True)
    gray, dark, light = frame(0, .5), screen(vision, 0.), screen(vision, 1.)
    projector = AdaptedFlightVision(vision, gray, baseline_scope='uniform gray, 70 by 40 degree frontal flash')
    if projector.metadata() != flash['projector']:
        raise ValueError('different projector')
    driven = set(vision.body_ids[projector.project(light)[1] > 0.].tolist())
    l3 = {post for pre, post, _ in paths['retina_to_l3'] if pre in driven}
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    if flash['graph_sha256'] != args.graph_id:
        raise ValueError('different full graph')
    l4_cohort = json.loads(args.audit.read_bytes())['l4_body_ids']
    l3_edges = [(pre, post, edge, count) for post in l4_cohort for pre, edge, count in anatomy.inputs(post)
                if pre in l3]
    sources = sorted({row[0] for row in l3_edges})
    targets = sorted({row[1] for row in l3_edges})
    if (len(sources), len(targets), len(l3_edges), sum(row[3] for row in l3_edges)) != (104, 102, 120, 181):
        raise ValueError('different L3→L4 census')
    if any(anatomy.kind[pre] != 'L3' or anatomy.kind[post] != 'L4' for pre, post, _, _ in l3_edges):
        raise ValueError('different relay classes')
    l2_cut = [(pre, post, edge, count) for post in targets for pre, edge, count in anatomy.inputs(post)
              if anatomy.kind[pre] == 'L2']
    anatomy.inputs.cache_clear()
    early_targets = {post for _, post, _ in paths['lamina_to_tm']}
    late_targets = {post for _, post, _ in paths['tm_to_t5']}
    if early_targets & late_targets or (early_targets | late_targets) & set(targets):
        raise ValueError('an existing graded owner shares the candidate target')
    with np.load(flash_trace, allow_pickle=False) as archive:
        previous = {name: archive[name][:END].copy() for name in ARMS}
        anchors = archive['bodies'].tolist()
    return projector, (gray, dark, light), paths, (sources, targets), l3_edges, l2_cut, anchors, previous


def observe(pilot, eyes, start, stop):
    if stop <= FLASH_TICKS:
        return collect(pilot, eyes, start, stop)
    gray = frame(FLASH_TICKS, .5)
    if start >= FLASH_TICKS:
        return collect(pilot, gray, start, stop)
    before = collect(pilot, eyes, start, FLASH_TICKS)
    after = collect(pilot, gray, FLASH_TICKS, stop)
    return {key: np.concatenate((before[key], after[key])) for key in before}


def variation(delta, floor):
    changed = np.flatnonzero(np.any(np.abs(delta) > floor, axis=1))
    return {'bodies': int(np.count_nonzero(np.max(np.abs(delta), axis=0) > floor)),
            'first_tick_zero_based': int(changed[0]) if changed.size else None,
            'max_abs_mv': float(np.abs(delta).max())}


def study(circuit, eyes, anchors, sources, targets, reference):
    pilot = circuit.make_pilot(monitor_bodies=anchors + sources + targets)
    initial = pilot.checkpoint()
    start = len(MOTOR_BODIES)
    anchor_end = start + len(anchors)
    l3_len = len(sources)
    archives, output, checkpoints, restored = {}, {}, {}, {}
    for name, exposure in zip(ARMS, eyes):
        for mode in (('held',) if name == 'gray' else ('dynamic', 'held')):
            arm = f'{name}_{mode}'
            pilot.restore(initial)
            circuit.hold_tm2_release_at_rest(mode == 'held')
            head = observe(pilot, exposure, 0, SPLIT)
            if arm == 'dark_dynamic':
                split = pilot.checkpoint()
            tail = observe(pilot, exposure, SPLIT, END)
            trace = {key: np.concatenate((head[key], tail[key])) for key in head}
            archives[arm] = exact(trace['point_voltage'][:, start:anchor_end], reference[name])
            output[arm] = {key: value[:, anchor_end:].copy() for key, value in trace.items()}
            checkpoints[arm] = pilot.checkpoint().circuit.tm2
            if arm == 'dark_dynamic':
                circuit.hold_tm2_release_at_rest(True)
                pilot.restore(split)
                restart = observe(pilot, exposure, SPLIT, SPLIT + RESTORE_TICKS)
                restored = {key: exact(value[:, anchor_end:], output[arm][key][SPLIT:SPLIT + RESTORE_TICKS])
                            for key, value in restart.items()}
                restored['archived_anchors'] = exact(restart['point_voltage'][:, start:anchor_end],
                                                     reference[name][SPLIT:SPLIT + RESTORE_TICKS])
            print('Completed', arm, flush=True)
    queued = (np.arange(SPLIT - circuit.reference.delay, SPLIT) % len(split.circuit.tm2.history))
    pending = int(np.count_nonzero(split.circuit.tm2.history[queued] != initial.circuit.tm2.history[queued]))
    gray = output['gray_held']['point_voltage']
    checks = {'archived_upstream_voltages_bitwise': all(archives.values()),
              'gray_steady': exact(gray, np.broadcast_to(gray[0], gray.shape)),
              'restart_with_pending_l3_release': pending > 0 and all(restored.values())}
    response = {}
    delay = circuit.reference.delay
    for name, sign in (('dark', 1.), ('light', -1.)):
        full = output[f'{name}_dynamic']['point_voltage']
        held = output[f'{name}_held']['point_voltage']
        l3 = variation(full[:, :l3_len] - gray[:, :l3_len], FLOOR_MV)
        delta = full[:, l3_len:] - held[:, l3_len:]
        l4 = variation(delta, FLOOR_MV)
        # With emit before delivery, R drives L3 no earlier than delay and
        # L3 drives L4 no earlier than another delay and one full tick.
        earliest = 2 * delay + 1
        oriented = sign * delta
        held_state, initial_state = checkpoints[f'{name}_held'], initial.circuit.tm2
        checks[f'{name}_l3_bitwise_same'] = exact(full[:, :l3_len], held[:, :l3_len])
        checks[f'{name}_held_chemistry_at_rest'] = all(
            exact(getattr(held_state, key), getattr(initial_state, key))
            for key in ('release', 'history', 'conductance'))
        checks[f'{name}_phase_and_sign'] = (
            l3['bodies'] > 0 and l4['bodies'] > 0 and exact(full[:earliest, l3_len:], held[:earliest, l3_len:])
            and bool(oriented.min() >= -FLOOR_MV))
        response[name] = {'l3_vs_gray': l3, 'l4_dynamic_minus_held': l4,
                          'l4_held_vs_gray': variation(held[:, l3_len:] - gray[:, l3_len:], FLOOR_MV),
                          'minimum_sign_aligned_l4_mv': float(oriented.min()),
                          'l4_spikes_dynamic': int(output[f'{name}_dynamic']['spikes'][:, l3_len:].sum()),
                          'l4_spikes_held': int(output[f'{name}_held']['spikes'][:, l3_len:].sum())}
    return output, {'engineering_pass': all(checks.values()), 'checks': checks, 'response': response,
                    'archive_bitwise_by_arm': archives, 'restored_bitwise': restored,
                    'pending_candidate_releases_at_split': pending, 'earliest_arrival_tick_zero_based': earliest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges', 'l2-edges',
                 'cuda-toolkit-bin', 'parent', 'flash-parent', 'audit', 'output'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    args.graph_id = GRAPH_ID
    if args.output.exists() and not args.preflight:
        raise FileExistsError(args.output)
    projector, eyes, paths, (sources, targets), l3_edges, l2_cut, anchors, previous = resolve(args)
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    cut_indices = [edge for _, _, edge, _ in l2_cut]
    with np.load(args.boundary_dir / 'apl_full_graph_cutover_mapping.npz', allow_pickle=False) as mapping:
        protected = set(mapping['edge_id']) | set(ctx['pairs']['edge_ids'])
    if not cut_indices or protected.intersection(cut_indices) or not np.all(ctx['weight'][cut_indices] != 0.):
        raise ValueError('an L2 cut is absent or does not belong to the ordinary owner')
    ctx['weight'][cut_indices] = 0.
    circuit = ResidentOrtCircuit(
        ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges, projector=projector,
        cuda_toolkit_bin=None if args.preflight else args.cuda_toolkit_bin,
        additional_ort_projections=paths['retina_to_l3'],
        tm2_projections=[(pre, post, count) for pre, post, _, count in l3_edges],
        t5_projections=paths['lamina_to_tm'] + paths['tm_to_t5'])
    del ctx
    try:
        disabled = cut_indices + [edge for _, _, edge, _ in l3_edges]
        if (circuit.reference.dt != DT_MS or circuit.tm2_edges != tuple(disabled[len(cut_indices):])
                or np.any(circuit.reference.cutover.matrix.data[disabled] != 0.)):
            raise ValueError('wrong clock, cut edges, or candidate owner')
        report = {'schema': 'mukha.l3-l4-direct-l2-cut.v1', 'graph_sha256': GRAPH_ID,
                  'graph_objects': len(circuit.body_ids), 'source_sha256': digest(Path(__file__)),
                  'flash_receipt_sha256': FLASH_RESULT, 'population_receipt_sha256': PARENT_SHA,
                  'audit_sha256': AUDIT_SHA, 'l3_l4_graded_routes': l3_edges, 'l2_l4_cut_routes': l2_cut,
                  'replay_ticks': [SPLIT, SPLIT + RESTORE_TICKS], 'flash_ticks': FLASH_TICKS,
                  'end_ticks': END, 'dt_ms': DT_MS, 'induction': False,
                  'l3_l4_uses_prior_candidate_kinetics': True, 'physiological_acceptance': False}
        if args.preflight:
            print(json.dumps({'graph_objects': report['graph_objects'], 'graded': len(l3_edges),
                              'cut': len(l2_cut), 'delay_ticks': circuit.reference.delay}))
            return
        import torch

        report['gpu'] = torch.cuda.get_device_name()
        if circuit._cuda is None or 'RTX 3070' not in report['gpu']:
            raise RuntimeError('this comparison requires CUDA on the local RTX 3070')
        args.output.mkdir(exist_ok=False)
        output, observed = study(circuit, eyes, anchors, sources, targets, previous)
        report.update(observed)
        partial = args.output / 'traces.partial.npz'
        np.savez_compressed(partial, bodies=np.asarray(sources + targets, dtype=np.int64), l3_count=len(sources),
                            **{f'{arm}_{key}': values for arm, row in output.items() for key, values in row.items()})
        trace = args.output / 'traces.npz'
        partial.replace(trace)
        report['traces_sha256'] = digest(trace)
        summary = args.output / 'result.tmp.json'
        summary.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        summary.replace(args.output / 'result.json')
        if not report['engineering_pass']:
            raise RuntimeError('check the saved phase, state, and archived upstream comparisons')
    finally:
        circuit.close()


if __name__ == '__main__':
    main()
