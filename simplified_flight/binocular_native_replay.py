"""Replay a captured same-eye-pose contrast through the full resident MaleCNS."""

import argparse
from contextlib import closing
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .embodied import EyeFrame
from .flight_vision import FlightVision
from .native_t5_check import PARENT_SHA, read_bytes, same_bytes
from .resident_ort_pilot import AdaptedFlightVision, ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES


OPTICS_SHA = 'e11eec7294b028f842af61f75bdbab3571b5f631581d2f273ce8cc322bc43fd3'
T5_SHA = '002e50d09927ca1227c0a5f2b12252bbdf71a74ff6435b5e94f9adb87d0dbad0'
DESCENDING = {'lpi': (30166,), 'vs': (10112,), 'dnovs': (11872, 10059)}
FLOOR_MV = 1e-8
HOLD = 200
EXPOSURES = 50


def read_inputs(args):
    upstream = json.loads(read_bytes(args.upstream, PARENT_SHA))
    t5 = json.loads(read_bytes(args.t5, T5_SHA))
    capture = json.loads(read_bytes(args.capture, OPTICS_SHA))
    if (upstream['engineering_pass'] is not True or t5['engineering_pass'] is not True
            or t5['parent_result_sha256'] != PARENT_SHA or upstream['graph_sha256'] != t5['graph_sha256']):
        raise ValueError('the visual-route parents do not describe the same accepted graph')
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / 'body_ids.npy')
    if vision.identity != capture['stock_vision_identity'] or vision.identity != upstream['projector']['vision_identity']:
        raise ValueError('the receptor projector differs from the captured experiment')
    with args.frames.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != capture['trace_sha256']:
            raise ValueError('the binocular capture digest differs')
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as traces:
            physical_ticks = traces['contact_stock_exposure_ticks']
            eyes = traces['contact_stock_active_and_fixed_craft_same_eye_rgb']
            captured_drive_delta = traces['contact_stock_craft_only_same_pose']
            if not same_bytes(traces['bodies'], vision.body_ids):
                raise ValueError('the capture has a different receptor order')
    if (physical_ticks.shape != (EXPOSURES,) or physical_ticks.dtype.kind != 'i'
            or not np.all(np.diff(physical_ticks) == HOLD) or capture['body_clock_ms'] != .1
            or eyes.shape != (EXPOSURES, 4, *vision.image_shape) or eyes.dtype != np.float32):
        raise ValueError('the capture must use exactly the held physical exposure schedule')
    sequences = {name: tuple(EyeFrame(i * HOLD, *pair) for i, pair in enumerate(eyes[:, start:start + 2]))
                 for name, start in (('motion', 0), ('fixed_craft', 2))}
    adapted = AdaptedFlightVision(vision, sequences['fixed_craft'][0],
                                  baseline_scope='first shared physical exposure before motor effects',
                                  contrast_gain=upstream['projector']['contrast_gain'])
    drives = {name: np.stack([adapted.project(frame)[1] for frame in sequence])
              for name, sequence in sequences.items()}
    delta = drives['motion'] - drives['fixed_craft']
    if not np.allclose(delta, captured_drive_delta, rtol=0., atol=2e-16):
        raise ValueError('replay projection differs from the captured same-pose contrast')
    changed = np.flatnonzero(np.any(delta != 0., axis=1))
    if not changed.size or not 0 < changed[0] < EXPOSURES - 1:
        raise ValueError('no shared prefix and subsequent optical contrast')
    onset = int(changed[0])
    expected = capture['result']['contact']['optics']['stock']['craft_only_same_pose']
    first_at_floor = np.flatnonzero(np.any(np.abs(delta) > FLOOR_MV, axis=1))
    if not first_at_floor.size or int(physical_ticks[first_at_floor[0]]) != min(
            expected[side]['first_tick'] for side in ('left', 'right')):
        raise ValueError('the detected physical onset does not match the capture receipt')
    groups = {'motor': MOTOR_BODIES}
    strength = np.max(np.abs(delta), axis=0)
    for name, mask in (('receptors_left', vision._left), ('receptors_right', vision._right)):
        columns = np.flatnonzero(mask & (strength > FLOOR_MV))
        if len(columns) < 8:
            raise ValueError(f'insufficient projected contrast in {name}')
        strongest = columns[np.lexsort((vision.body_ids[columns], -strength[columns]))[:8]]
        groups[name] = tuple(map(int, vision.body_ids[strongest]))
    groups['lamina'] = tuple(sorted({int(entry[0]) for entry in upstream['medulla_projections']}))
    groups['tm'] = tuple(sorted(map(int, upstream['tm'])))
    groups['t5'] = tuple(sorted({int(route[1]) for route in t5['t5_route']}))
    groups.update(DESCENDING)
    description = {'capture_result_sha256': OPTICS_SHA, 'capture_trace_sha256': capture['trace_sha256'],
                   'upstream_sha256': PARENT_SHA, 't5_sha256': T5_SHA, 'projector': adapted.metadata(),
                   'first_exposure_physical_tick': int(physical_ticks[0]), 'first_changed_exposure': onset,
                   'first_changed_physical_tick': int(physical_ticks[onset]), 'tick_ms': .1, 'hold_ticks': HOLD,
                   'exposures': EXPOSURES, 'projected_peak_abs_mv': float(strength.max()),
                   'projected_changed_receptors': {side: int(np.count_nonzero((strength > FLOOR_MV) & mask))
                                                   for side, mask in (('left', vision._left), ('right', vision._right))},
                   'monitor_groups': groups, 'induction': False}
    return upstream, t5, adapted, sequences, physical_ticks, description


def observe(pilot, frames, start, stop):
    parts, muscle = [], []
    for frame in frames[start:stop]:
        commands = pilot.advance_held(frame.tick, frame, 25., HOLD, induction=False)
        parts.append(pilot.last_trace)
        muscle.extend((command.rf_tibia_extensor, command.rf_tibia_flexor) for command in commands)
    return {**{key: np.concatenate([part[key] for part in parts]) for key in parts[0]},
            'muscle_activation': np.asarray(muscle)}


def first_true(values):
    indices = np.flatnonzero(values)
    return int(indices[0]) if len(indices) else None


def compare(traces, origin, bodies, groups):
    motion, fixed = traces['motion'], traces['fixed_craft']
    voltage = np.abs(motion['point_voltage'] - fixed['point_voltage'])
    spikes = motion['spikes'] != fixed['spikes']
    muscle = np.abs(motion['muscle_activation'] - fixed['muscle_activation'])

    def summarize(vdiff, sd, live, control):
        vtick, stick = first_true(np.any(vdiff > FLOOR_MV, axis=1)), first_true(np.any(sd, axis=1))
        return {'first_voltage_physical_tick': None if vtick is None else origin + vtick,
                'peak_abs_voltage_mv': float(vdiff.max()),
                'first_spike_difference_physical_tick': None if stick is None else origin + stick,
                'motion_spikes': int(live.sum()), 'fixed_craft_spikes': int(control.sum())}

    summaries = {name: summarize(voltage[:, cols], spikes[:, cols], motion['spikes'][:, cols], fixed['spikes'][:, cols])
                 for name, cells in groups.items() if (cols := [bodies.index(body) for body in cells])}
    cells = {body: summarize(voltage[:, i:i + 1], spikes[:, i:i + 1],
                             motion['spikes'][:, i:i + 1], fixed['spikes'][:, i:i + 1])
             for i, body in enumerate(bodies)}
    muscle_first = first_true(np.any(muscle != 0., axis=1))
    return summaries, cells, {'first_difference_physical_tick': None if muscle_first is None else origin + muscle_first,
                              'peak_abs_activation_difference': muscle.max(axis=0).tolist()}


def run(args):
    upstream, t5, projector, sequences, ticks, metadata = read_inputs(args)
    if args.preflight:
        print(json.dumps({'preflight': True, **metadata}, allow_nan=False), flush=True)
        return

    import torch
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    gpu = torch.cuda.get_device_name(0)
    if torch.cuda.device_count() != 1 or gpu != 'NVIDIA GeForce RTX 3060' or GRAPH_ID != t5['graph_sha256']:
        raise RuntimeError('expected one RTX 3060 and the pinned full MaleCNS graph')
    groups = metadata['monitor_groups']
    bodies = list(dict.fromkeys(body for group in groups.values() for body in group))
    onset = metadata['first_changed_exposure']
    clock = perf_counter()
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    size = (len(ctx['ids']), len(ctx['col']))
    if size != (167216, 25587572) or size != (t5['graph_objects'], t5['graph_pairs']):
        raise ValueError('the graph dimensions differ from full MaleCNS')
    print('Allocating full resident CUDA graph', flush=True)
    with closing(ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                    projector=projector, cuda_toolkit_bin=args.cuda_toolkit_bin,
                                    additional_ort_projections=upstream['l3_ort_projections'],
                                    tm2_projections=upstream['medulla_projections'],
                                    t5_projections=t5['t5_route'])) as circuit:
        del ctx
        if (circuit._cuda is None or circuit.ort.config_sha256 != upstream['ort_config_sha256']
                or circuit.tm2.config_sha256 != upstream['medulla_config_sha256']
                or circuit.t5.config_sha256 != t5['t5_config_sha256']
                or list(circuit.t5_edges) != t5['t5_edge_ids']
                or circuit.reference.delay != upstream['declared_delay_ticks']):
            raise RuntimeError('resident route identity/delay differs from the pinned visual path')
        pilot = circuit.make_pilot(monitor_bodies=bodies[len(MOTOR_BODIES):])
        prefix = observe(pilot, sequences['fixed_craft'], 0, onset)
        origin = pilot.checkpoint()
        print(f'Shared prefix: {origin.tick} ticks', flush=True)
        traces = {}
        for name, frames in sequences.items():
            pilot.restore(origin)
            traces[name] = observe(pilot, frames, onset, EXPOSURES)
            print(f'Completed {name} at {circuit.tick}', flush=True)
        pilot.restore(origin)
        again = observe(pilot, sequences['motion'], onset, onset + 1)
        if not all(same_bytes(traces['motion'][key][:HOLD], values) for key, values in again.items()):
            raise RuntimeError('restored motion exposure differs from the original continuation')
    summaries, cells, muscle = compare(traces, int(ticks[onset]), bodies, groups)
    args.output.mkdir(parents=True, exist_ok=False)
    trace = args.output / 'traces.npz'
    np.savez_compressed(trace, observed_bodies=bodies, physical_exposure_ticks=ticks,
                        **{f'{name}_{key}': values for name, result in {'common': prefix, **traces}.items()
                           for key, values in result.items()})
    with trace.open('rb') as stream:
        trace_sha = file_digest(stream, 'sha256').hexdigest()
    result = {'schema': 'mukha.binocular-native-replay.v1', **metadata, 'gpu': gpu, 'graph_sha256': GRAPH_ID,
              'graph_objects': size[0], 'graph_pairs': size[1], 'observed_body_order': bodies,
              'point_voltage_floor_mv': FLOOR_MV, 'elapsed_seconds': perf_counter() - clock,
              'checkpoint_replay_bitwise': True, 'cells': cells, 'groups': summaries, 'muscle': muscle,
              'traces_sha256': trace_sha}
    (args.output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps({'groups': summaries, 'muscle': muscle}, allow_nan=False), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges', 'l2-edges',
                 'upstream', 't5', 'capture', 'frames', 'cuda-toolkit-bin', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--preflight', action='store_true')
    run(cli.parse_args())
