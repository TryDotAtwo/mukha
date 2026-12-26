"""Separate the window and instrument on the pinned stock cockpit exposures."""

import argparse
from contextlib import closing
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np

from .binocular_native_on import observe, parents, specifications
from .binocular_native_replay import FLOOR_MV, HOLD, compare
from .binocular_off_population import OFF_PATHS_SHA, ledger
from .binocular_pitch_excursion_capture import DT_MS, NAMES, metrics
from .binocular_pitch_excursion_native import ACTIVE_EXPOSURE, WINDOWS, read_capture
from .binocular_reafference_check import WindowBlocked, render
from .cockpit import Pose
from .embodied import EyeFrame
from .native_t5_check import read_bytes, same_bytes
from .optics import CockpitOptics
from .pitch_bench import PitchBench
from .resident_ort_pilot import ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES
from .right_pitch_train_check import _cockpit
from .vs_native_off_population import digest
from .vs_visual_population import Anatomy


CAPTURE_SHA = '4268968442277ab038ad26aa2b6aeee627056524e2de1b4799c54cd9f55c1916'
NATIVE_SHA = '9bfc613c2bc68caa7cf6a942fa033c453e6467c979ea79195e0d607506725883'
CUES = ('window', 'panel')
FOCAL = {'T5c': (117828,), 'T5d': (126817,), 'LPi': (30166,), 'VS': (10112,),
         'DNOVS': (11872, 10059), 'T4d': (99863,), 'motor': MOTOR_BODIES}
REPLAY_TOLERANCE_MV = 2e-10


def rgb_pair(frame):
    return np.stack((frame.left_rgb, frame.right_rgb))


def split_frames(args, capture, original, ticks):
    actor = _cockpit(args.body, args.assets, True, True)
    fresh = actor.observe()
    if fresh.tick != 0:
        raise ValueError('recover the optical center before advancing the actor')
    center = np.mean([fresh.left_eye.position_mm, fresh.right_eye.position_mm], axis=0)
    pose = tuple(Pose(tuple(position), tuple(tuple(row) for row in rotation))
                 for position, rotation in zip(capture['camera_origin_mm'], capture['camera_rotation'], strict=True))
    stock, blocked = CockpitOptics(center), WindowBlocked(center)
    bench = PitchBench(0.)
    neutral = bench.state()
    bench_rows = {}
    with np.load(args.frames, allow_pickle=False) as data:
        for i, name in enumerate(NAMES):
            bench_rows[name] = (data['angle_deg'][i], data['angular_speed_deg_s'][i])
    components = {'zero': original['zero']}
    panel_zero = [render(blocked, neutral, pose, int(tick)) for tick in ticks]
    neutral_rgb = rgb_pair(render(stock, neutral, pose, 0))
    if any(not same_bytes(neutral_rgb, rgb_pair(frame)) for frame in original['zero']):
        raise ValueError('archived stock zero does not match the reconstructed optical center')
    for name in NAMES[1:]:
        for cue in CUES:
            components[f'{cue}_{name}'] = []
        angle, speed = bench_rows[name]
        for i, (tick, theta, omega) in enumerate(zip(ticks, angle, speed, strict=True)):
            bench.tick = int(tick * DT_MS / (1000. * bench.dt))
            bench.pitch_rad = math.radians(theta)
            bench.velocity = math.radians(omega)
            craft = replace(bench.state(), foot_clearance=neutral.foot_clearance)
            full, zero = rgb_pair(original[name][i]), rgb_pair(original['zero'][i])
            if not same_bytes(full, rgb_pair(render(stock, craft, pose, int(tick)))):
                raise ValueError(f'stock camera does not reproduce archived {name} frame at tick {tick}')
            inward = rgb_pair(render(blocked, craft, pose, int(tick)))
            inward_zero = rgb_pair(panel_zero[i])
            panel = np.any(inward != inward_zero, axis=-1)
            changed = np.any(full != zero, axis=-1)
            if (np.any(panel & ~changed) or not same_bytes(inward[panel], full[panel])
                    or not same_bytes(inward_zero[panel], zero[panel])):
                raise ValueError(f'overlapping or inconsistent window and panel contrast at tick {tick}')
            window = changed & ~panel
            window_only = np.where(window[..., None], full, zero)
            panel_only = np.where(panel[..., None], full, zero)
            if not same_bytes(np.where(window[..., None], window_only, panel_only), full):
                raise RuntimeError('isolated pixel supports did not reconstitute the original frame')
            components[f'window_{name}'].append(EyeFrame(int(tick), *window_only))
            components[f'panel_{name}'].append(EyeFrame(int(tick), *panel_only))
    return components, center.tolist()


def preparation(args, graph):
    read_bytes(args.capture, CAPTURE_SHA)
    saved = json.loads(read_bytes(args.native_parent, NATIVE_SHA))
    if (saved['graph_sha256'] != graph or saved['capture_sha256'] != CAPTURE_SHA
            or saved['active_checkpoint_repeat'] is not True
            or saved['traces_sha256'] != digest(args.native_traces)):
        raise ValueError('the saved physical CUDA experiment differs')
    capture, _, projector, original, ticks, onset = read_capture(args, graph)
    isolated, center = split_frames(args, capture, original, ticks)
    deltas = {arm: np.stack([projector.project(frame)[1] for frame in sequence])
              for arm, sequence in isolated.items()}
    vision = projector._vision
    eyes = {'left': vision._left, 'right': vision._right}
    phases = {phase: (ticks >= start) & (ticks < end) for phase, (start, end) in WINDOWS.items()}
    optical = {}
    for name in NAMES[1:]:
        full = np.stack([projector.project(frame)[1] for frame in original[name]]) - deltas['zero']
        split = (deltas[f'window_{name}'] - deltas['zero']) + (deltas[f'panel_{name}'] - deltas['zero'])
        if not np.allclose(full, split, rtol=0., atol=2e-16):
            raise ValueError(f'receptor projection of isolated pixel supports does not sum for {name}')
        for cue in CUES:
            arm = f'{cue}_{name}'
            diff = deltas[arm] - deltas['zero']
            if np.any(diff[:onset] != 0.):
                raise ValueError(f'isolated prefix changed for {arm}')
            optical[arm] = {phase: metrics(diff[mask], eyes, ticks[mask]) for phase, mask in phases.items()}
    args.output.mkdir(exist_ok=False, parents=True)
    frames = args.output / 'isolated_frames.npz'
    np.savez_compressed(frames, receptor_bodies=vision.body_ids, exposure_ticks=ticks,
                        **{f'{arm}_rgb': np.stack([rgb_pair(frame) for frame in sequence])
                           for arm, sequence in isolated.items()},
                        **{f'{arm}_drive': values for arm, values in deltas.items()})
    return saved, projector, original, isolated, ticks, onset, optical, center, digest(frames)


def assert_native(saved, previous, selected, prefix, trace, arm, begin=0):
    idx = [saved['observed_bodies'].index(body) for body in selected]
    for key, values in trace.items():
        recorded = previous[f'{arm}_{key}'][begin:begin + len(values)]
        if key != 'muscle_activation':
            recorded = recorded[:, idx]
        if key in ('point_voltage', 'point_synapse'):
            agrees = np.allclose(recorded, values, rtol=0., atol=REPLAY_TOLERANCE_MV)
        else:
            agrees = same_bytes(recorded, values)
        if not agrees:
            raise RuntimeError(f'native parent differs at {arm} {key}')
    if prefix is not None:
        assert_native(saved, previous, selected, None, prefix, 'common')


def signed_means(positive, negative):
    p, n = np.asarray(positive), np.asarray(negative)
    opposite = ((p > FLOOR_MV) & (n < -FLOOR_MV)) | ((p < -FLOOR_MV) & (n > FLOOR_MV))
    means = float(p.mean()), float(n.mean())
    return {'plus_mean_mv': means[0], 'minus_mean_mv': means[1],
            'opposed_mean': min(means) < -FLOOR_MV and max(means) > FLOOR_MV,
            'opposed_cells': int(np.count_nonzero(opposite)), 'cells': int(p.size)}


def run(args):
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    saved, projector, original, isolated, ticks, onset, optical, center, optic_sha = preparation(args, GRAPH_ID)
    evidence = parents(args.parents, GRAPH_ID)
    off = json.loads(read_bytes(args.off_paths, OFF_PATHS_SHA))
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    routes, joint, rows, baseline = specifications(anatomy, evidence)
    if json.loads(json.dumps(rows)) != saved['pairs_replaced']:
        raise ValueError('the candidate routes differ from the original native comparison')
    registry = sorted({post for _, post, _ in off['tm_to_t5']})
    groups = {kind: [body for body in registry if anatomy.kind[body] == kind and anatomy.side[body] == 'R']
              for kind in ('T5c', 'T5d')}
    if len(registry) != 986 or sum(map(len, groups.values())) != 986:
        raise ValueError('the right OFF population differs from the previous registry')
    reach = {arm: ledger(args, off, {}, projector, {'motion': sequence, 'fixed_craft': isolated['zero']})
             for arm, sequence in isolated.items() if arm != 'zero'}
    anatomy.inputs.cache_clear()
    del anatomy
    print(json.dumps({'phase': 'preflight', 'optics_sha256': optic_sha, 'reach': reach}), flush=True)

    import torch

    if torch.cuda.device_count() != 1 or (gpu := torch.cuda.get_device_name(0)) != 'NVIDIA GeForce RTX 3060':
        raise RuntimeError('the full graph must run on one RTX 3060')
    bodies = list(dict.fromkeys((*MOTOR_BODIES, *(body for group in FOCAL.values() for body in group))))
    extra = [body for body in registry if body not in bodies]
    index = {body: i for i, body in enumerate((*bodies, *extra))}
    cols = [index[body] for body in registry]
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    size = len(ctx['ids']), len(ctx['col'])
    if size != (167216, 25587572):
        raise ValueError('the full MaleCNS dimensions differ')
    traces, t5_v, t5_counts = {}, {}, {}
    with closing(ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                    projector=projector, cuda_toolkit_bin=args.cuda_toolkit_bin,
                                    additional_ort_projections=off['retina_to_l3'],
                                    tm2_projections=off['lamina_to_tm'], t5_projections=off['tm_to_t5'],
                                    candidate_projections=routes, joint_t4=joint)) as circuit:
        del ctx
        if circuit._cuda is None or abs(circuit.reference.joint_membrane.equilibrium() - baseline) > 2e-12:
            raise RuntimeError('the prepared CUDA backend or joint working point differs')
        pilot = circuit.make_pilot(monitor_bodies=(*bodies[len(MOTOR_BODIES):], *extra))
        prefix, _, _ = observe(pilot, original['zero'][:onset], len(bodies), False)
        fork = pilot.checkpoint()
        with np.load(args.native_traces, allow_pickle=False) as previous:
            # Check a moving slice at the original optics before spending time on the new arms.
            active, _, _ = observe(pilot, original['positive'][onset:ACTIVE_EXPOSURE], len(bodies), False)
            assert_native(saved, previous, bodies, prefix, active, 'positive')
            for arm, sequence in isolated.items():
                pilot.restore(fork)
                head, front, count1 = observe(pilot, sequence[onset:ACTIVE_EXPOSURE], len(bodies), True)
                if arm == 'window_positive':
                    checkpoint = pilot.checkpoint()
                tail, back, count2 = observe(pilot, sequence[ACTIVE_EXPOSURE:], len(bodies), True)
                traces[arm] = {key: np.concatenate((values, tail[key])) for key, values in head.items()}
                t5_v[arm] = np.hstack((traces[arm]['point_voltage'], np.vstack((front, back))))[:, cols]
                t5_counts[arm] = count1 + count2 + int(
                    traces[arm]['spikes'][:, [i for i in cols if i < len(bodies)]].sum())
                if arm == 'zero':
                    assert_native(saved, previous, bodies, None, traces[arm], 'zero')
                if arm == 'window_positive':
                    pilot.restore(checkpoint)
                    step, population, _ = observe(pilot, sequence[ACTIVE_EXPOSURE:ACTIVE_EXPOSURE+1],
                                                   len(bodies), True)
                    restart = same_bytes(population, back[:HOLD]) and all(
                        same_bytes(values, tail[field][:HOLD]) for field, values in step.items())
                    if not restart:
                        raise RuntimeError('active window restart differed')
                print(f'Completed {arm}', flush=True)
            vs_col = saved['observed_bodies'].index(10112)
            full = {arm: previous[f'{arm}_point_voltage'][:, vs_col] - previous['zero_point_voltage'][:, vs_col]
                    for arm in NAMES[1:]}

    origin = int(ticks[onset])
    summaries, phases, interaction = {}, {}, {}
    for arm in isolated:
        if arm != 'zero':
            grouped, _, muscle = compare({'motion': traces[arm], 'fixed_craft': traces['zero']},
                                         origin, bodies, FOCAL)
            summaries[arm] = {'groups': grouped, 'muscle': muscle}
    v0 = traces['zero']['point_voltage']
    for phase, (begin, end) in WINDOWS.items():
        cut = slice(begin - origin, end - origin)
        phases[phase], interaction[phase] = {}, {}
        for cue in CUES:
            p, n = (f'{cue}_{name}' for name in NAMES[1:])
            phase_means = [(traces[arm]['point_voltage'][cut] - v0[cut]).mean(axis=0) for arm in (p, n)]
            phase_t5 = [(t5_v[arm][cut] - t5_v['zero'][cut]).mean(axis=0) for arm in (p, n)]
            phases[phase][cue] = {
                'focal': {name: signed_means(*(mean[bodies.index(group[0])] for mean in phase_means))
                          for name, group in FOCAL.items() if len(group) == 1},
                'right_population': {kind: signed_means(*(mean[np.isin(registry, cells)] for mean in phase_t5))
                                     for kind, cells in groups.items()},
            }
        col = bodies.index(10112)
        for arm in NAMES[1:]:
            summed = sum(traces[f'{cue}_{arm}']['point_voltage'][cut, col] - v0[cut, col] for cue in CUES)
            interaction[phase][arm] = float(np.mean(full[arm][cut] - summed))
    output_trace = args.output / 'neural.npz'
    np.savez_compressed(output_trace, bodies=bodies, registry=registry, exposure_ticks=ticks,
                        **{f'{arm}_t5_v': voltage for arm, voltage in t5_v.items()},
                        **{f'{arm}_{key}': values for arm, block in {'common': prefix, **traces}.items()
                           for key, values in block.items()})
    result = {'schema': 'mukha.binocular-cabin-cues.v1', 'graph_sha256': GRAPH_ID, 'graph_objects': size[0],
              'graph_pairs': size[1], 'native_parent_sha256': NATIVE_SHA, 'capture_sha256': CAPTURE_SHA,
              'optical_center_mm': center, 'optical_metrics': optical, 'optical_reach': reach, 'gpu': gpu,
              'restored_window_exposure': restart, 'native_parent_zero_and_active_match': True,
              't5_spikes_after_fork': t5_counts, 'windows': phases, 'vs_full_minus_isolated_sum_mv': interaction,
              'contrasts': summaries, 'isolated_frames_sha256': optic_sha, 'neural_sha256': digest(output_trace)}
    (args.output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps({'phase': 'complete', 'moving': phases['moving'], 'vs_interaction': interaction}, allow_nan=False),
          flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges', 'l2-edges',
                 'capture', 'frames', 'projector-reference', 'parents', 'off-paths', 'cuda-toolkit-bin', 'output',
                 'body', 'assets', 'native-parent', 'native-traces'):
        cli.add_argument('--' + name, type=Path, required=True)
    run(cli.parse_args())
