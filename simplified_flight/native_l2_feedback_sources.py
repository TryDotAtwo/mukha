"""Observe native return partners during the pinned MaleCNS flash."""

import argparse
import json
from pathlib import Path

import numpy as np

from .native_l2_flash_check import (
    AdaptedFlightVision, Anatomy, BLOCK_TICKS, DT_MS, END_TICKS, FLASH_TICKS,
    FLOOR_MV, FlightVision, MOTOR_BODIES, PARENT_SHA, ResidentOrtCircuit,
    digest, enroll, frame, screen,
)


FLASH_RESULT = '6dbb5c6582e9541aaf40526a1bf7a529209564aabe57c40c3f7fbdb3031b6d92'
FAMILIES = ('L4', 'Lai')
ADDITIONAL_FAMILIES = ('Dm6', 'Dm15', 'Dm17', 'Dm19', 'Dm1', 'C2', 'C3')
ARMS = ('gray', 'dark', 'light')


def candidate_metrics(voltage, spikes, control, columns):
    times = DT_MS * (1 + np.arange(END_TICKS))
    early = (times >= 0.) & (times < 40.)
    late = (times >= 40.) & (times < 250.)
    delta = voltage[:, columns] - control[:, columns]
    spikes = spikes[:, columns]
    early_abs = np.max(np.abs(delta[early]), axis=0)
    late_peak = delta[late].max(axis=0)
    changed = np.flatnonzero(np.any(np.abs(delta) > FLOOR_MV, axis=1))
    return {
        'voltage_changed_bodies': int(np.count_nonzero(np.max(np.abs(delta), axis=0) > FLOOR_MV)),
        'first_voltage_change_tick_zero_based': int(changed[0]) if changed.size else None,
        'max_abs_early_mv': float(early_abs.max()),
        'max_abs_late_mv': float(np.abs(delta[late]).max()),
        'max_positive_late_mv': float(np.maximum(0., late_peak).max()),
        'late_positive_bodies_above_floor': int(np.count_nonzero(late_peak > FLOOR_MV)),
        'late_positive_bodies_above_early_fraction': int(np.count_nonzero(
            late_peak > np.maximum(1e-6, .01 * early_abs))),
        'early_spikes': int(spikes[early].sum()),
        'late_spikes': int(spikes[late].sum()),
        'total_spikes': int(spikes.sum()),
    }


def record(pilot, exposure, expected, candidate_count):
    recovery = frame(FLASH_TICKS, .5)
    voltage = np.empty((END_TICKS, candidate_count), dtype=np.float64)
    spikes = np.empty(voltage.shape, dtype=np.uint8)
    start = len(MOTOR_BODIES)
    boundary = start + expected.shape[1]
    for tick in range(0, END_TICKS, BLOCK_TICKS):
        block = slice(tick, tick + BLOCK_TICKS)
        pilot.advance_held(tick, exposure if tick < FLASH_TICKS else recovery, 25., BLOCK_TICKS, induction=False)
        trace = pilot.last_trace['point_voltage']
        anchor = trace[:, start:boundary]
        target = expected[block]
        if anchor.dtype != target.dtype or anchor.shape != target.shape or anchor.tobytes() != target.tobytes():
            raise RuntimeError(f'original monitor trace differs in block starting at tick {tick}')
        voltage[block] = trace[:, boundary:]
        spikes[block] = pilot.last_trace['spikes'][:, boundary:]
    return voltage, spikes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges',
                 'l2-edges', 'cuda-toolkit-bin', 'parent', 'flash-parent', 'output'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--families', nargs='+', choices=FAMILIES + ADDITIONAL_FAMILIES, default=FAMILIES)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    selected_families = args.families
    if len(set(selected_families)) != len(selected_families):
        parser.error('--families must not repeat a cell type')
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    if args.output.exists() and not args.preflight:
        raise FileExistsError(args.output)
    flash_path = args.flash_parent / 'result.json'
    trace_path = args.flash_parent / 'traces.npz'
    parent_path = args.parent / 'result.json'
    paths_file = args.parent / 'paths.json'
    if digest(flash_path) != FLASH_RESULT or digest(parent_path) != PARENT_SHA:
        raise ValueError('different flash or population parent')
    flash = json.loads(flash_path.read_bytes())
    parent = json.loads(parent_path.read_bytes())
    if (parent['graph_sha256'] != GRAPH_ID or flash['graph_sha256'] != GRAPH_ID or
            digest(paths_file) != flash['paths_sha256'] or digest(trace_path) != flash['traces_sha256']):
        raise ValueError('different graph, paths, or archived flash trace')
    paths = json.loads(paths_file.read_bytes())
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / 'body_ids.npy', author_vertical=True)
    gray, dark, light = frame(0, .5), screen(vision, 0.), screen(vision, 1.)
    projector = AdaptedFlightVision(vision, gray, baseline_scope='uniform gray, 70 by 40 degree frontal flash')
    dark_drive = projector.project(dark)[1]
    full_dark_drive = -vision.drive_max_mv * .5 * projector.metadata()['contrast_gain']
    fully_driven = set(vision.body_ids[np.isclose(dark_drive, full_dark_drive, atol=1e-12, rtol=0)].tolist())
    if projector.metadata() != flash['projector']:
        raise ValueError('different flash projector')
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    groups = enroll(anatomy, paths, args.l2_edges, fully_driven)
    prior_monitors = [body for _, bodies in groups for body in bodies]
    with np.load(trace_path, allow_pickle=False) as archive:
        if not np.array_equal(prior_monitors, archive['bodies']):
            raise ValueError('different archived monitor order')
        prior_voltage = {name: archive[name] for name in ARMS}
    pairs = {family: [] for family in selected_families}
    for post in dict(groups)['L2']:
        for pre, edge, contacts in anatomy.inputs(post):
            family = anatomy.kind[pre]
            if family in pairs:
                pairs[family].append((pre, post, edge, contacts))
    candidates = {family: sorted({pre for pre, _, _, _ in pairs[family]}) for family in selected_families}
    if any(not bodies for bodies in candidates.values()):
        raise ValueError('missing feedback candidates')
    bodies = [body for family in selected_families for body in candidates[family]]
    families = np.array([family for family in selected_families for _ in candidates[family]])
    previous_examples = {'L4': 84489, 'Lai': 41912}
    examples = {family: previous_examples.get(family, cells[0]) for family, cells in candidates.items()}
    anatomy.inputs.cache_clear()
    del anatomy
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    circuit = ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                 projector=projector, cuda_toolkit_bin=None if args.preflight else args.cuda_toolkit_bin,
                                 additional_ort_projections=paths['retina_to_l3'],
                                 tm2_projections=paths['lamina_to_tm'], t5_projections=paths['tm_to_t5'])
    del ctx
    try:
        if circuit.reference.dt != DT_MS or any(row.shape != (END_TICKS, len(prior_monitors))
                                                for row in prior_voltage.values()):
            raise ValueError('different time step or archived trace shape')
        pilot = circuit.make_pilot(monitor_bodies=prior_monitors + bodies)
        result = {
            'schema': 'mukha.native-l2-feedback-sources.v1',
            'graph_sha256': GRAPH_ID,
            'graph_objects': len(circuit.body_ids),
            'paths_sha256': flash['paths_sha256'],
            'flash_parent_sha256': FLASH_RESULT,
            'flash_traces_sha256': flash['traces_sha256'],
            'program_sha256': digest(Path(__file__)),
            'native_dt_ms': DT_MS,
            'flash_ms': FLASH_TICKS * DT_MS,
            'induction': False,
            'diagnostic_only': True,
            'physiological_acceptance': False,
            'voltage_floor_mv': FLOOR_MV,
            'archived_monitor_count': len(prior_monitors),
            'candidate_counts': {family: len(cells) for family, cells in candidates.items()},
            'candidate_pair_counts': {family: len(edges) for family, edges in pairs.items()},
            'observed_examples': examples,
        }
        if args.preflight:
            print(json.dumps(result, allow_nan=False))
            return
        import torch

        result['gpu'] = torch.cuda.get_device_name()
        if circuit._cuda is None or 'RTX 3070' not in result['gpu']:
            raise RuntimeError('the native flash requires CUDA on the local RTX 3070')
        args.output.mkdir(exist_ok=False)
        initial = pilot.checkpoint()
        waves = {}
        result['archived_monitor_bitwise'] = {}
        for name, eyes in zip(ARMS, (gray, dark, light)):
            pilot.restore(initial)
            try:
                waves[name] = record(pilot, eyes, prior_voltage[name], len(bodies))
            except RuntimeError as exc:
                result['failed_arm'] = name
                result['failure'] = str(exc)
                (args.output / 'failure.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n',
                                                          encoding='utf-8')
                raise
            result['archived_monitor_bitwise'][name] = True
            print(f'Completed {name}', flush=True)
        control, gray_spikes = waves['gray']
        if any(not np.isfinite(voltage).all() for voltage, _ in waves.values()):
            raise RuntimeError('non-finite candidate voltage')
        result['gray_max_drift_mv'] = float(np.abs(control - control[0]).max())
        result['gray_spikes'] = int(gray_spikes.sum())
        result['candidate_response'] = {
            name: {family: candidate_metrics(*waves[name], control, families == family) for family in selected_families}
            for name in ARMS[1:]
        }
        result['example_response'] = {
            name: {family: candidate_metrics(*waves[name], control, np.asarray(bodies) == body)
                   for family, body in result['observed_examples'].items()}
            for name in ARMS[1:]
        }
        partial = args.output / 'traces.partial.npz'
        np.savez_compressed(partial, bodies=np.asarray(bodies, dtype=np.int64), families=families,
                            **{f'{name}_{field}': value for name, arrays in waves.items()
                               for field, value in zip(('point_voltage', 'spikes'), arrays)})
        saved = args.output / 'traces.npz'
        partial.replace(saved)
        result['traces_sha256'] = digest(saved)
        report = args.output / 'result.tmp.json'
        report.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        report.replace(args.output / 'result.json')
    finally:
        circuit.close()


if __name__ == '__main__':
    main()
