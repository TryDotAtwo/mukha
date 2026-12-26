"""Compare matched physical cabin rotations on the resident MaleCNS."""

import argparse
from contextlib import closing
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .binocular_native_on import PARENTS, TARGET, observe, parents, specifications, visual_coverage
from .binocular_native_replay import DESCENDING, FLOOR_MV, compare
from .binocular_off_population import OFF_PATHS_SHA, coverage, ledger
from .binocular_pitch_excursion_capture import (
    ANGLE_DEG, BASELINE_TICKS, DT_MS, EXPOSURES, HOLD, NAMES, RAMP_TICKS, SIGN, T5_PARENT_SHA,
)
from .embodied import EyeFrame
from .flight_vision import FlightVision
from .native_t5_check import read_bytes, same_bytes
from .resident_ort_pilot import AdaptedFlightVision, ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES
from .vs_native_off_population import digest
from .vs_visual_population import Anatomy, VS


WINDOWS = {'moving': (1200, 4200), 'early_held': (4200, 7000), 'late_held': (8000, 10000)}
ACTIVE_EXPOSURE = 16


def read_capture(args, graph_sha):
    capture = json.loads(args.capture.read_bytes())
    parent = json.loads(read_bytes(args.projector_reference, T5_PARENT_SHA))
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / 'body_ids.npy')
    if (parent['graph_sha256'] != graph_sha or parent['engineering_pass'] is not True
            or capture['schema'] != 'mukha.binocular-stock-pitch-excursion.v1'
            or tuple(capture['arms']) != NAMES
            or (capture['dt_ms'], capture['hold_ticks'], capture['angle_deg'],
                capture['baseline_ticks'], capture['ramp_ticks']) != (DT_MS, HOLD, ANGLE_DEG, BASELINE_TICKS, RAMP_TICKS)
            or parent['projector']['vision_identity'] != vision.identity):
        raise ValueError('capture, graph or projector scope differs')
    if digest(args.frames) != capture['trace_sha256']:
        raise ValueError('the rendered frame digest differs')
    ticks = np.arange(EXPOSURES, dtype=np.int64) * HOLD
    expected_angles = SIGN[:, None] * ANGLE_DEG * np.clip((ticks - BASELINE_TICKS) / RAMP_TICKS, 0., 1.)
    with np.load(args.frames, allow_pickle=False) as data:
        rgb, captured = data['rgb'], data['projected_mv']
        if (not same_bytes(data['bodies'], vision.body_ids) or not same_bytes(data['exposure_ticks'], ticks)
                or not same_bytes(data['angle_deg'], expected_angles)
                or rgb.shape != (len(NAMES), EXPOSURES, 2, *vision.image_shape) or rgb.dtype != np.float32
                or captured.shape != (len(NAMES), EXPOSURES, len(vision.body_ids))):
            raise ValueError('the mirrored frame tensor, receptor order or exposure schedule differs')
    if not np.all(np.isfinite(rgb)):
        raise ValueError('the physical frame values must be finite')
    sequences = {name: tuple(EyeFrame(int(tick), *pair) for tick, pair in zip(ticks, arm, strict=True))
                 for name, arm in zip(NAMES, rgb, strict=True)}
    projector = AdaptedFlightVision(vision, sequences['zero'][0], baseline_scope='common 0 degree stock cabin',
                                    contrast_gain=parent['projector']['contrast_gain'])
    projected = np.array([[projector.project(frame)[1] for frame in sequence] for sequence in sequences.values()])
    onset = int(capture['first_possible_changed_exposure'])
    if (projector.metadata() != capture['projector'] or not same_bytes(projected, captured)
            or onset != int(np.searchsorted(ticks, BASELINE_TICKS, side='right'))
            or any(not same_bytes(arm[:onset], rgb[0, :onset]) for arm in rgb[1:])):
        raise ValueError('capture did not reproduce the stock projection and the common prefix')
    return capture, parent, projector, sequences, ticks, onset


def direction(branches, origin):
    results = {}
    for phase, (begin, end) in WINDOWS.items():
        section = slice(begin - origin, end - origin)
        plus, minus = branches['positive'][section], branches['negative'][section]
        mean = float(plus.mean()), float(minus.mean())
        results[phase] = {
            'ticks_half_open': [begin, end],
            'mean_vs_vs_zero_mv': dict(zip(NAMES[1:], mean, strict=True)),
            'mean_odd_mv': (mean[0] - mean[1]) / 2,
            'mean_even_mv': (mean[0] + mean[1]) / 2,
            'peak_abs_vs_vs_zero_mv': {'positive': float(np.abs(plus).max()),
                                       'negative': float(np.abs(minus).max())},
            'peak_abs_positive_minus_negative_mv': float(np.abs(plus - minus).max()),
            'opposed_mean_vs': min(mean) < -FLOOR_MV and max(mean) > FLOOR_MV,
        }
    return results


def run(args):
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    start = perf_counter()
    capture, t5, projector, sequences, ticks, onset = read_capture(args, GRAPH_ID)
    evidence = parents(args.parents, GRAPH_ID)
    off = json.loads(read_bytes(args.off_paths, OFF_PATHS_SHA))
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    routes, joint, rows, baseline = specifications(anatomy, evidence)
    visibility = {}
    for name in NAMES[1:]:
        sample = {'motion': sequences[name], 'fixed_craft': sequences['zero']}
        visibility[name], landmarks, registry, endpoints = visual_coverage(
            anatomy, projector, sample, args.l1_edges, off, rows)
        visibility[name]['off'] = ledger(args, off, {}, projector, sample)
    anatomy.inputs.cache_clear()
    del anatomy
    print(json.dumps({'preflight': True, 'visibility': visibility}, allow_nan=False), flush=True)
    groups = {'motor': MOTOR_BODIES, 't5': sorted({int(row[1]) for row in t5['t5_routes']})} | DESCENDING | landmarks
    bodies = list(dict.fromkeys(body for group in groups.values() for body in group))
    extra = [body for body in registry if body not in bodies]
    index = {body: i for i, body in enumerate((*bodies, *extra))}
    columns = [index[body] for body in registry]
    result = {
        'schema': 'mukha.binocular-stock-pitch-native.v1', 'graph_sha256': GRAPH_ID,
        'capture_sha256': digest(args.capture), 'frames_sha256': capture['trace_sha256'],
        'on_parents': {key: value[1] for key, value in PARENTS.items()},
        'off_paths_sha256': OFF_PATHS_SHA, 'projector_parent_sha256': T5_PARENT_SHA,
        'pairs_replaced': rows, 'visibility': visibility, 'induction': False, 'hold_ticks': HOLD,
        'onset_tick': int(ticks[onset]), 'point_voltage_floor_mv': FLOOR_MV, 'observed_bodies': bodies,
        'scope': 'prescribed mirrored stock cabin rotations; right modeled OFF and Mi9 ON populations, one joint T4d '
                 'with native graded transmission to VS; fixed gaze; no actuator or learning test',
    }
    args.output.mkdir(exist_ok=False, parents=True)
    moving = capture['optical_metrics']
    if any(not moving[label]['moving'][eye]['changed_receptors']
           for label in ('positive', 'negative', 'positive_minus_negative') for eye in ('left', 'right')):
        result['verdict'] = 'insufficient_paired_optical_contrast'
    elif any(not entry['installed_covered_t4'] or not entry['off']['reachable_t5'] for entry in visibility.values()):
        result['verdict'] = 'at_least_one_rotation_missed_the_installed_route'
    else:
        import torch

        if torch.cuda.device_count() != 1 or (gpu := torch.cuda.get_device_name(0)) != 'NVIDIA GeForce RTX 3060':
            raise RuntimeError('the full MaleCNS requires a single RTX 3060')
        ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
        size = len(ctx['ids']), len(ctx['col'])
        if size != (167216, 25587572):
            raise ValueError('the graph dimensions differ from pinned full MaleCNS')
        print(f'Allocating the full resident graph on {gpu}', flush=True)
        traces, full, counts = {}, {}, {}
        with closing(ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                        projector=projector, cuda_toolkit_bin=args.cuda_toolkit_bin,
                                        additional_ort_projections=off['retina_to_l3'],
                                        tm2_projections=off['lamina_to_tm'], t5_projections=off['tm_to_t5'],
                                        candidate_projections=routes, joint_t4=joint)) as circuit:
            del ctx
            ref = circuit.reference
            if circuit._cuda is None or abs(ref.joint_membrane.equilibrium() - baseline) > 2e-12:
                raise RuntimeError(f'CUDA backend or focal T4d {TARGET} equilibrium differs')
            delay = ref.delay
            pilot = circuit.make_pilot(monitor_bodies=(*bodies[len(MOTOR_BODIES):], *extra))
            prefix, prefix_pop, _ = observe(pilot, sequences['zero'][:onset], len(bodies), True)
            fork = pilot.checkpoint()
            print(f'Common checkpoint at tick {fork.tick}', flush=True)
            for name, sequence in sequences.items():
                pilot.restore(fork)
                head, front, front_spikes = observe(pilot, sequence[onset:ACTIVE_EXPOSURE], len(bodies), True)
                if name == 'positive':
                    active = pilot.checkpoint()
                tail, rest, rest_spikes = observe(pilot, sequence[ACTIVE_EXPOSURE:], len(bodies), True)
                if name == 'positive':
                    pilot.restore(active)
                    repeat, repeat_pop, _ = observe(pilot, sequence[ACTIVE_EXPOSURE:ACTIVE_EXPOSURE+1],
                                                    len(bodies), True)
                    restart_equal = all(same_bytes(repeat[key], values[:HOLD]) for key, values in tail.items())
                    restart_equal &= same_bytes(repeat_pop, rest[:HOLD])
                    pending = {initial.name: int(np.count_nonzero(updated.route.history != initial.route.history))
                               for initial, updated in zip(fork.circuit.candidates, active.circuit.candidates,
                                                           strict=True)}
                traces[name] = {key: np.concatenate((values, tail[key])) for key, values in head.items()}
                voltage = np.vstack((front, rest))
                full[name] = np.hstack((traces[name]['point_voltage'], voltage))[:, columns]
                counts[name] = front_spikes + rest_spikes + int(
                    traces[name]['spikes'][:, [i for i in columns if i < len(bodies)]].sum())
                print(f'Completed {name}', flush=True)

        origin = int(ticks[onset])
        vs = bodies.index(VS)
        branches, contrast = {}, {}
        for name in NAMES[1:]:
            grouped, cells, muscle = compare({'motion': traces[name], 'fixed_craft': traces['zero']},
                                             origin, bodies, groups)
            branches[name] = traces[name]['point_voltage'][:, vs] - traces['zero']['point_voltage'][:, vs]
            t4_peak = np.max(np.abs(full[name] - full['zero']), axis=0)
            contrast[name] = {
                'groups': grouped, 'cells': cells, 'muscle': muscle,
                'active_t4_count': int(np.count_nonzero(t4_peak > FLOOR_MV)), 'peak_abs_t4_mv': float(t4_peak.max()),
                'responding_endpoints': coverage(endpoints, set(np.array(registry)[t4_peak > FLOOR_MV])),
            }
        trace = args.output / 'traces.npz'
        np.savez_compressed(trace, bodies=bodies, exposure_ticks=ticks, t4_bodies=registry,
                            t4_common=np.hstack((prefix['point_voltage'], prefix_pop))[:, columns],
                            **{f't4_{name}': values for name, values in full.items()},
                            **{f'{name}_{key}': values for name, sample in {'common': prefix, **traces}.items()
                               for key, values in sample.items()})
        signed = direction(branches, origin)
        result.update(gpu=gpu, graph_objects=size[0], graph_pairs=size[1], delay_ticks=delay,
                      verdict=('opposed_during_motion' if signed['moving']['opposed_mean_vs']
                               else 'no_opposed_mean_during_motion'),
                      direction=signed, contrasts=contrast, t4_population_spikes_after_fork=counts,
                      checkpoint_tick=int(ticks[ACTIVE_EXPOSURE]), active_checkpoint_repeat=restart_equal,
                      changed_history_entries_at_checkpoint=pending, traces_sha256=digest(trace))
    result['elapsed_seconds'] = perf_counter() - start
    (args.output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps({key: result.get(key) for key in ('verdict', 'direction', 'active_checkpoint_repeat')},
                     allow_nan=False), flush=True)
    if not result.get('active_checkpoint_repeat', True):
        raise RuntimeError('active checkpoint changed the native continuation; see saved traces')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges', 'l2-edges',
                 'capture', 'frames', 'projector-reference', 'parents', 'off-paths', 'cuda-toolkit-bin', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    run(cli.parse_args())
