"""Measure the right OFF population response to the same-eye physical cabin pair."""

import argparse
from contextlib import closing
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .binocular_native_replay import FLOOR_MV, HOLD, read_inputs
from .native_t5_check import read_bytes
from .resident_ort_pilot import ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES
from .t5_vs_opponency import T5C_TO_LPI, T5D_TO_VS
from .vs_native_off_population import digest, off_paths
from .vs_native_off_replay import population, replay
from .vs_visual_population import Anatomy


OFF_RESULT_SHA = '27ac82f6471a1897574d36ca764da7a4bf75085ed2e704214ee1129bf268e923'
OFF_PATHS_SHA = 'c6c61d3447a5945729446cdc89d5237585f683fd71f5d01bd1c1131b52ae405f'
FOCAL_PARENT_SHA = 'c2bed6782bf921cbfa7d7bffdfb2e71bf114db7c3a04651852ff41d782cb0bff'
FOCAL = (T5C_TO_LPI[0], T5D_TO_VS[0])


def reached(edges, sources):
    return {post for pre, post, _ in edges if pre in sources}


def coverage(endpoints, eligible):
    return {name: {'bodies': len({pre for pre, _, _ in edges if pre in eligible}),
                   'contacts': sum(count for pre, _, count in edges if pre in eligible)}
            for name, edges in endpoints.items()}


def ledger(args, paths, endpoints, projector, sequences):
    motion, fixed = [[projector.project(frame)[1] for frame in sequences[arm]]
                     for arm in ('motion', 'fixed_craft')]
    changed = np.any(np.abs(np.subtract(motion, fixed)) > FLOOR_MV, axis=0)
    vision = projector._vision
    receptors = set(vision.body_ids[changed & vision._right].tolist())
    with args.l2_edges.open(newline='', encoding='utf8') as source:
        lamina = {int(row['l2_body_id']) for row in csv.DictReader(source)
                  if int(row['r16_body_id']) in receptors}
    lamina.update(reached(paths['retina_to_l3'], receptors))
    tm = reached(paths['lamina_to_tm'], lamina)
    t5 = reached(paths['tm_to_t5'], tm)
    return {'changed_right_receptors': len(receptors), 'reachable_lamina': len(lamina),
            'reachable_tm': len(tm), 'reachable_t5': len(t5),
            'reachable_endpoints': coverage(endpoints, t5)}


def observe(pilot, frames):
    rows = []
    for frame in frames:
        pilot.advance_held(frame.tick, frame, 25., HOLD, induction=False)
        rows.append(pilot.last_trace['point_voltage'][:, len(MOTOR_BODIES):])
    return np.concatenate(rows)


def measure(values):
    return {'minimum': float(values.min()), 'maximum': float(values.max()),
            'mean': float(values.mean()), 'rms': float(np.sqrt(np.mean(values * values)))}


def main(args):
    clock = perf_counter()
    _, _, projector, sequences, ticks, metadata = read_inputs(args)
    old = json.loads(read_bytes(args.off_result, OFF_RESULT_SHA))
    old_paths = json.loads(read_bytes(args.off_paths, OFF_PATHS_SHA))
    focal = json.loads(read_bytes(args.focal_parent, FOCAL_PARENT_SHA))
    if (old['engineering_pass'] is not True or old['paths_sha256'] != OFF_PATHS_SHA
            or focal['engineering_pass'] is not True or focal['graph_sha256'] != old['graph_sha256']
            or focal['capture_trace_sha256'] != metadata['capture_trace_sha256']):
        raise ValueError('parent graph, routes or physical input differ')

    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    if GRAPH_ID != old['graph_sha256']:
        raise ValueError('full graph differs from the parent')
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    paths, endpoints = off_paths(anatomy, args.l2_edges)
    output_paths = population(anatomy)
    for name, rows in {**paths, **endpoints}.items():
        if sorted(rows) != sorted(map(tuple, old_paths[name])):
            raise ValueError(f'right OFF cohort differs from the verified grating route: {name}')
    for name, rows in endpoints.items():
        if sorted(rows) != sorted(output_paths[name]):
            raise ValueError(f'readout has a different contact denominator: {name}')
    anatomy.inputs.cache_clear()
    del anatomy
    monitors = sorted({post for _, post, _ in paths['tm_to_t5']})
    if len(monitors) != 986 or not set(FOCAL) <= set(monitors):
        raise ValueError('the pinned cohort must include both focal cells')
    reach = ledger(args, paths, endpoints, projector, sequences)
    result = {'schema': 'mukha.binocular-off-population.v1', **metadata, **reach,
              'graph_sha256': GRAPH_ID, 'off_result_sha256': OFF_RESULT_SHA,
              'off_paths_sha256': OFF_PATHS_SHA, 'focal_parent_sha256': FOCAL_PARENT_SHA,
              'monitor_count': len(monitors), 'focal_bodies': FOCAL, 'scope': 'right OFF only'}
    print(json.dumps({'phase': 'preflight', **result}, allow_nan=False), flush=True)
    if args.preflight:
        return
    args.output.mkdir(exist_ok=False, parents=True)
    if not any(row['contacts'] for row in reach['reachable_endpoints'].values()):
        result['verdict'] = 'no_endpoint_contacts_reached_by_the_mapped_optical_input'
    else:
        import torch

        if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != 'NVIDIA GeForce RTX 3060':
            raise RuntimeError('the full graph requires exactly one RTX 3060')
        ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
        onset = metadata['first_changed_exposure']
        with closing(ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                        projector=projector, cuda_toolkit_bin=args.cuda_toolkit_bin,
                                        additional_ort_projections=paths['retina_to_l3'],
                                        tm2_projections=paths['lamina_to_tm'], t5_projections=paths['tm_to_t5'])) as circuit:
            del ctx
            if circuit._cuda is None:
                raise RuntimeError('the resident simulator requires CUDA')
            pilot = circuit.make_pilot(monitor_bodies=monitors)
            common = observe(pilot, sequences['fixed_craft'][:onset])
            start = pilot.checkpoint()
            voltages = {}
            for name, frames in sequences.items():
                pilot.restore(start)
                voltages[name] = np.vstack((common, observe(pilot, frames[onset:])))
                print(f'Completed {name}', flush=True)
        fixed, motion = voltages['fixed_craft'], voltages['motion']
        expected_shape = (len(ticks) * HOLD, len(monitors))
        if any(voltage.shape != expected_shape or not np.isfinite(voltage).all()
               for voltage in (fixed, motion)):
            raise RuntimeError('invalid recorded T5 population traces')
        raw = args.output / 't5.npz'
        np.savez_compressed(raw, bodies=monitors, physical_ticks=ticks, **voltages)
        print('Completed raw trace save', flush=True)
        result['t5_sha256'] = digest(raw)
        result['gpu'] = torch.cuda.get_device_name(0)

        changed = np.max(np.abs(motion - fixed), axis=0) > FLOOR_MV
        result['responding_endpoints'] = coverage(endpoints, set(np.asarray(monitors)[changed].tolist()))
        columns = [monitors.index(body) for body in FOCAL]
        two_cells = fixed.copy()
        two_cells[:, columns] = motion[:, columns]
        trials = {'motion': motion, 'fixed': fixed, 'two_cells': two_cells}
        output = {name: replay(output_paths, monitors, voltage, hold_lpi=False)
                  for name, voltage in trials.items()}
        if not all(np.isfinite(trace).all() and np.array_equal(trace[:onset * HOLD], output['fixed'][:onset * HOLD])
                   for trace in output.values()):
            raise RuntimeError('invalid readout values or difference before the optical fork')
        outfile = args.output / 'readout.npz'
        full_delta = output['motion'] - output['fixed']
        focal_delta = output['two_cells'] - output['fixed']
        np.savez_compressed(outfile, **output, full_minus_fixed=full_delta,
                            focal_minus_fixed=focal_delta, population_contribution=full_delta - focal_delta)
        result['readout_sha256'] = digest(outfile)
        result['readout_columns'] = ('delta_vs_mv', 'delta_excitatory_rate_per_ms', 'delta_inhibitory_rate_per_ms')
        result['vs_mv'] = {name: measure(trace[onset * HOLD:, 0]) for name, trace in {
            'full': full_delta, 'two_cells': focal_delta, 'other_cells': full_delta - focal_delta}.items()}
        result['verdict'] = 'population_contrast_measured' if changed.any() else 'no_t5_contrast_above_floor'
    result['elapsed_seconds'] = perf_counter() - clock
    (args.output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps({'verdict': result['verdict'], 'vs_mv': result.get('vs_mv')}, allow_nan=False), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges', 'l2-edges',
                 'upstream', 't5', 'capture', 'frames', 'off-result', 'off-paths', 'focal-parent', 'cuda-toolkit-bin',
                 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--preflight', action='store_true')
    main(cli.parse_args())
