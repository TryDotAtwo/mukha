"""Probe DNp15 and ADNM during prescribed cabin yaw on the full resident graph."""

import argparse
from contextlib import closing
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .binocular_native_graded import joined
from .binocular_native_on import PARENTS, TARGET, parents, specifications
from .binocular_native_replay import FLOOR_MV, first_true
from .binocular_neck_yaw_capture import (
    ANGLE_DEG, BASELINE, BASELINE_TICKS, DT_MS, HOLD, MOTION, NAMES, RAMP_TICKS,
    SCHEMA, T5_PARENT_SHA, pad_displacement, schedule,
)
from .binocular_off_population import OFF_PATHS_SHA
from .binocular_pitch_excursion_native import ACTIVE_EXPOSURE, WINDOWS
from .embodied import EyeFrame
from .flight_vision import FlightVision
from .native_t5_check import read_bytes, same_bytes
from .pitch_bench import PitchBench
from .resident_ort_pilot import AdaptedFlightVision, ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES
from .vs_native_off_population import digest
from .vs_visual_population import Anatomy, VS


# Order follows the descending soma (R, L). Neither ADNM soma nor nerve
# laterality identifies the sign of head torque. No decoder feeds back here.
NECK = {'DNp15': (11215, 12069), 'ADNM1': (903152, 801678), 'ADNM2': (804343, 813696)}
CONTRASTS = (('positive', 'zero'), ('negative', 'zero'), ('positive', 'negative'))


def read_capture(args, graph_sha):
    parent = json.loads(read_bytes(args.projector_reference, T5_PARENT_SHA))
    capture = json.loads(args.capture.read_bytes())
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / 'body_ids.npy')
    ticks, steps, yaw = schedule()
    onset = int(np.searchsorted(ticks, BASELINE_TICKS, side='right'))
    if (parent['engineering_pass'] is not True or parent['graph_sha256'] != graph_sha
            or parent['projector']['vision_identity'] != vision.identity
            or capture['schema'] != SCHEMA or capture['graph_sha256'] != graph_sha
            or tuple(capture['arms']) != NAMES or capture['motion_in_eye'] != MOTION
            or capture['blocked_window_frames_equal'] is not True
            or (capture['dt_ms'], capture['hold_ticks'], capture['vehicle_dt_s'], capture['angle_deg'],
                capture['baseline_ticks'], capture['ramp_ticks'], capture['common_exposures'])
            != (DT_MS, HOLD, PitchBench.dt, ANGLE_DEG, BASELINE_TICKS, RAMP_TICKS, onset)):
        raise ValueError('wrong graph, projector, yaw condition or exposure clocks')
    if digest(args.frames) != capture['trace_sha256']:
        raise ValueError('the eye frame digest differs from the capture')
    with np.load(args.frames, allow_pickle=False) as data:
        rgb, drive = data['rgb'], data['projected_mv']
        if (not same_bytes(data['bodies'], vision.body_ids) or not same_bytes(data['exposure_ticks'], ticks)
                or not same_bytes(data['vehicle_ticks'], steps) or not same_bytes(data['yaw_deg'], yaw)
                or not same_bytes(data['time_s'], steps * PitchBench.dt)
                or rgb.shape != (*yaw.shape, 2, *vision.image_shape) or rgb.dtype != np.float32
                or not np.isfinite(rgb).all() or not np.isfinite(drive).all()):
            raise ValueError('wrong eye tensor, receptor order, trajectory or sampling times')
    sequences = {name: tuple(EyeFrame(int(tick), *pair) for tick, pair in zip(ticks, arm, strict=True))
                 for name, arm in zip(NAMES, rgb, strict=True)}
    projector = AdaptedFlightVision(vision, sequences['zero'][0], baseline_scope=BASELINE,
                                    contrast_gain=parent['projector']['contrast_gain'])
    projected = np.asarray([[projector.project(frame)[1] for frame in arm] for arm in sequences.values()])
    if (not same_bytes(projected, drive) or projector.metadata() != capture['projector']
            or np.any(drive[0]) or any(not same_bytes(arm[:onset], rgb[0, :onset]) for arm in rgb[1:])
            or pad_displacement(rgb) != capture['landing_pad_held']):
        raise ValueError('reprojection, stationary control, common prefix or pad motion differs')

    # Select one receptor per eye and contrast by input alone before any
    # neural observation. A silent motor is interpretable only if the matched
    # visual difference also reached actual point neurons on the device.
    moving = (ticks >= WINDOWS['moving'][0]) & (ticks < WINDOWS['moving'][1])
    probes = {}
    for a, b in CONTRASTS:
        delta = drive[NAMES.index(a), moving] - drive[NAMES.index(b), moving]
        key = f'{a}_minus_{b}'
        probes[key] = {}
        for eye, mask in (('left', vision._left), ('right', vision._right)):
            peak = np.abs(delta).max(axis=0)
            index = int(np.argmax(np.where(mask, peak, -1.)))
            if peak[index] <= FLOOR_MV:
                raise ValueError(f'no moving R1-R6 contrast for {eye} / {key}')
            probes[key][eye] = {'body': int(vision.body_ids[index]), 'peak_input_mv': float(peak[index])}
    return capture, parent, projector, sequences, ticks, onset, probes


def record(pilot, frames):
    parts = []
    for frame in frames:
        commands = pilot.advance_held(frame.tick, frame, 25., HOLD, induction=False)
        if len(commands) != HOLD or any(m.neck_yaw != 0. or m.neck_pitch != 0. for m in commands):
            raise RuntimeError(f'nonzero neck drive or clock error at neural tick {frame.tick}')
        parts.append({key: values.copy() for key, values in pilot.last_trace.items()})
    trace = joined(parts)
    if not all(np.isfinite(values).all() for values in trace.values()):
        raise RuntimeError(f'non-finite neural trace starting at tick {frames[0].tick}')
    return trace


def contrasts(traces, bodies, origin, probes):
    summary = {}
    for a, b in CONTRASTS:
        key = f'{a}_minus_{b}'
        summary[key] = {}
        for phase, (start, stop) in WINDOWS.items():
            section = slice(start - origin, stop - origin)
            voltage = traces[a]['point_voltage'][section] - traces[b]['point_voltage'][section]
            spikes_a, spikes_b = (traces[arm]['spikes'][section] for arm in (a, b))
            cells = {}
            for i, body in enumerate(bodies):
                delta = voltage[:, i]
                first_v = first_true(np.abs(delta) > FLOOR_MV)
                first_s = first_true(spikes_a[:, i] != spikes_b[:, i])
                cells[body] = {
                    'mean_delta_mv': float(delta.mean()), 'peak_abs_delta_mv': float(np.abs(delta).max()),
                    'first_voltage_tick': None if first_v is None else start + first_v,
                    'first_spike_difference_tick': None if first_s is None else start + first_s,
                    'spikes': {a: int(spikes_a[:, i].sum()), b: int(spikes_b[:, i].sum())},
                }
            summary[key][phase] = cells
    controls = {key: {eye: summary[key]['moving'][row['body']]['first_voltage_tick']
                      for eye, row in choices.items()} for key, choices in probes.items()}
    return summary, controls


def run(args):
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    start = perf_counter()
    capture, parent, projector, sequences, ticks, onset, probes = read_capture(args, GRAPH_ID)
    evidence = parents(args.parents, GRAPH_ID)
    off = json.loads(read_bytes(args.off_paths, OFF_PATHS_SHA))
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    routes, joint, rows, baseline = specifications(anatomy, evidence)
    pairs = []
    for family, counts in (('ADNM1', (82, 150)), ('ADNM2', (40, 76))):
        for pre, post, contacts in zip(NECK['DNp15'], NECK[family], counts, strict=True):
            pair = [(src, post, count, edge) for src, edge, count in anatomy.inputs(post) if src == pre]
            if len(pair) != 1 or pair[0][2] != contacts:
                raise ValueError(f'expected {contacts} contacts for {pre} -> {post}, got {pair}')
            pairs.extend(pair)
    groups = {'tibia': MOTOR_BODIES, **NECK,
              'retinal_probes': sorted({row['body'] for eyes in probes.values() for row in eyes.values()}),
              'T5': sorted({int(row[1]) for row in parent['t5_routes']}), 'T4d': [TARGET], 'VS': [VS]}
    # Keep any directly annotated HS inputs observable without assuming an
    # installed graded link or imputing a missing electrical connection.
    hs = sorted({src for post in NECK['DNp15'] for src, _, _ in anatomy.inputs(post)
                 if anatomy.kind[src] in ('HS', 'HSE', 'HSN', 'HSS')})
    groups['direct_HS_inputs'] = hs
    anatomy.inputs.cache_clear()
    del anatomy
    bodies = list(dict.fromkeys(body for group in groups.values() for body in group))
    print(json.dumps({'phase': 'yaw_preflight', 'probes': probes, 'neck_pairs': pairs,
                      'direct_HS_inputs': hs}, allow_nan=False), flush=True)
    if args.preflight:
        return
    import torch

    if torch.cuda.device_count() != 1 or (gpu := torch.cuda.get_device_name(0)) != 'NVIDIA GeForce RTX 3060':
        raise RuntimeError('expose one RTX 3060 per independent full-graph replay')
    args.output.mkdir(parents=True, exist_ok=False)
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    size = len(ctx['ids']), len(ctx['col'])
    if size != (167216, 25587572):
        raise ValueError('full MaleCNS dimensions differ')
    traces = {}
    with closing(ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                    projector=projector, cuda_toolkit_bin=args.cuda_toolkit_bin,
                                    additional_ort_projections=off['retina_to_l3'],
                                    tm2_projections=off['lamina_to_tm'], t5_projections=off['tm_to_t5'],
                                    candidate_projections=routes, joint_t4=joint)) as circuit:
        del ctx
        ref = circuit.reference
        if circuit._cuda is None or abs(ref.joint_membrane.equilibrium() - baseline) > 2e-12:
            raise RuntimeError('the resident CUDA backend or joint working point differs')
        pilot = circuit.make_pilot(monitor_bodies=bodies[len(MOTOR_BODIES):])
        common = record(pilot, sequences['zero'][:onset])
        fork = pilot.checkpoint()
        for name, sequence in sequences.items():
            pilot.restore(fork)
            if name == 'positive':
                head = record(pilot, sequence[onset:ACTIVE_EXPOSURE])
                active = pilot.checkpoint()
                tail = record(pilot, sequence[ACTIVE_EXPOSURE:])
                traces[name] = joined((head, tail))
                pilot.restore(active)
                repeat = record(pilot, sequence[ACTIVE_EXPOSURE:ACTIVE_EXPOSURE + 1])
                restart = all(same_bytes(repeat[key], values[:HOLD]) for key, values in tail.items())
                pending = {old.name: int(np.count_nonzero(new.route.history != old.route.history))
                           for old, new in zip(fork.circuit.candidates, active.circuit.candidates, strict=True)}
            else:
                traces[name] = record(pilot, sequence[onset:])
            print(f'completed {name}', flush=True)

    trace = args.output / 'traces.npz'
    np.savez_compressed(trace, bodies=bodies, exposure_ticks=ticks,
                        **{f'{name}_{key}': values for name, rows_ in {'common': common, **traces}.items()
                           for key, values in rows_.items()})
    summaries, controls = contrasts(traces, bodies, fork.tick, probes)
    moving = summaries['positive_minus_negative']['moving']
    opposed = {group: {'voltage': [body for body in group_ids if moving[body]['first_voltage_tick'] is not None],
                       'spikes': [body for body in group_ids
                                  if moving[body]['first_spike_difference_tick'] is not None]}
               for group, group_ids in groups.items()}
    if not restart:
        verdict = 'checkpoint_replay_mismatch'
    elif not all(tick is not None for eyes in controls.values() for tick in eyes.values()):
        verdict = 'inconclusive_missing_receptor_response'
    elif any(opposed[group]['spikes'] for group in ('ADNM1', 'ADNM2')):
        verdict = 'ADNM_spike_trains_differ_between_directions'
    elif any(opposed[group]['voltage'] for group in ('ADNM1', 'ADNM2')):
        verdict = 'ADNM_voltage_only_between_directions'
    elif opposed['DNp15']['voltage'] or opposed['DNp15']['spikes']:
        verdict = 'DNp15_difference_without_ADNM_difference'
    else:
        verdict = 'no_DNp15_or_ADNM_difference_between_directions'
    result = {
        'schema': 'mukha.binocular-neck-yaw-native.v1', 'graph_sha256': GRAPH_ID,
        'graph_objects': size[0], 'graph_pairs': size[1], 'gpu': gpu, 'induction': False,
        'capture_sha256': digest(args.capture), 'frames_sha256': capture['trace_sha256'],
        'projector_parent_sha256': T5_PARENT_SHA, 'off_paths_sha256': OFF_PATHS_SHA,
        'on_parents': {key: value[1] for key, value in PARENTS.items()}, 'pairs_replaced': rows,
        'motion_in_eye': MOTION, 'neck_command_zero': True, 'observed_bodies': bodies, 'groups': groups,
        'DNp15_ADNM_pre_post_contacts_csr': pairs, 'dt_ms': DT_MS, 'hold_ticks': HOLD, 'delay_ticks': ref.delay,
        'point_voltage_floor_mv': FLOOR_MV, 'windows_half_open_replay_ticks': WINDOWS, 'fork_tick': fork.tick,
        'checkpoint_tick': active.tick, 'changed_history_entries_at_checkpoint': pending,
        'active_checkpoint_repeat': restart, 'same_process_repeat_ticks': HOLD,
        'input_probes': probes, 'probe_first_voltage_ticks': controls, 'contrasts': summaries,
        'moving_positive_vs_negative_differences': opposed, 'verdict': verdict,
        'elapsed_seconds': perf_counter() - start, 'traces_sha256': digest(trace),
        'scope': 'Forced cabin yaw with fixed gaze. Verdict compares moving-window traces. '
                 'Differences need not be opposite responses versus zero or causal transmission along a pair. '
                 'No muscle-side assignment, head movement, control or learning inference.',
    }
    (args.output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps({'verdict': verdict, 'moving': opposed, 'active_checkpoint_repeat': restart}), flush=True)
    if not restart:
        raise RuntimeError('the active checkpoint changed the monitored continuation')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges', 'l2-edges',
                 'capture', 'frames', 'projector-reference', 'parents', 'off-paths', 'cuda-toolkit-bin', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    cli.add_argument('--preflight', action='store_true', help='stop after reading frames and resolving routes')
    run(cli.parse_args())
