"""Right-gaze pitch contrast with a hypothetical graded right T4d population.

Only the extra, non-joint T4d -> VS pairs change owner. Compare their live
release with a clamp on their presynaptic sample from the same fork. The
clamp retains delay history, receptor kinetics and tonic conductance. It
does not reinstate the archived ordinary edges or silence the T4d cells.
"""

import argparse
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import binocular_pitch_excursion_native as pitch
from .binocular_native_graded import joined
from .binocular_native_on import DIRECT, TARGET, observe, parents, specifications, visual_coverage
from .binocular_native_replay import DESCENDING, FLOOR_MV, compare
from .binocular_off_population import OFF_PATHS_SHA, coverage, ledger
from .binocular_pitch_excursion_capture import DT_MS, HOLD, NAMES
from .native_t5_check import read_bytes, same_bytes
from .resident_ort_pilot import ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES
from .vs_native_off_population import digest
from .vs_visual_population import Anatomy, VS


RIGHT_CAPTURE_SHA = 'e64929cec732a616d0c18be0a65cf12b417aa3104327460d51d75a1c33285187'
POPULATION = 'T4d_point_R_VS'


def population_routes(anatomy, evidence):
    routes, joint, rows, baseline = specifications(anatomy, evidence)
    direct = next(route for route in routes if route.name == DIRECT)
    # Select by published anatomy alone, before any stimulus response is read.
    right = [(pre, VS, edge, n) for pre, edge, n in anatomy.typed(anatomy.inputs(VS), 'T4d')
             if anatomy.side[pre] == 'R']
    added = [row for row in right if row[0] != TARGET]
    if ([row for row in right if row[0] == TARGET] != rows[DIRECT]
            or len({row[0] for row in right}) != len(right)
            or (len(added), sum(row[3] for row in added)) != (470, 5324)):
        raise ValueError('right T4d population or its joint source differs from the pinned graph')
    # ResidentOrtCircuit resolves both None values to the ordinary point rest.
    # Keep the joint cell on its own equilibrium and all original rates intact.
    extra = replace(direct, name=POPULATION, pairs=tuple((pre, post, n) for pre, post, _, n in added),
                    baseline_pre_mv=None, release_midpoint_mv=None)
    rows[POPULATION] = added
    return (*routes, extra), joint, rows, baseline


def run(args):
    import torch
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    start = perf_counter()
    if torch.cuda.device_count() != 1:
        raise RuntimeError('expose exactly one CUDA device to this worker')
    gpu = torch.cuda.get_device_name(0)
    if digest(args.capture) != RIGHT_CAPTURE_SHA:
        raise ValueError('expected the archived right-gaze capture')
    capture, t5, projector, sequences, ticks, onset = pitch.read_capture(args, GRAPH_ID)
    origin = int(ticks[onset])
    off = json.loads(read_bytes(args.off_paths, OFF_PATHS_SHA))
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    routes, joint, rows, baseline = population_routes(anatomy, parents(args.parents, GRAPH_ID))
    visibility = {}
    for name in NAMES[1:]:
        sample = {'motion': sequences[name], 'fixed_craft': sequences['zero']}
        visibility[name], landmarks, registry, endpoints = visual_coverage(
            anatomy, projector, sample, args.l1_edges, off, rows)
        visibility[name]['off'] = ledger(args, off, {}, projector, sample)
    anatomy.inputs.cache_clear()
    del anatomy
    groups = {'motor': MOTOR_BODIES, 't5': sorted({int(row[1]) for row in t5['t5_routes']})} | DESCENDING | landmarks
    bodies = list(dict.fromkeys(body for group in groups.values() for body in group))
    extra = [body for body in registry if body not in bodies]
    index = {body: i for i, body in enumerate((*bodies, *extra))}
    columns = [index[body] for body in registry]
    added = rows[POPULATION]
    added_endpoints = {POPULATION: [(pre, post, n) for pre, post, _, n in added]}
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    size = len(ctx['ids']), len(ctx['col'])
    if size != (167216, 25587572):
        raise ValueError('the full MaleCNS dimensions differ')
    args.output.mkdir(parents=True, exist_ok=False)
    print(f'{gpu}: {size}, replacing {len(added)} additional T4d pairs', flush=True)
    # The resident constructor checks unique CSR ownership against APL, local
    # contacts and all visual routes, then checks every replaced residual is zero.
    traces, full, counts = {}, {}, {}
    with closing(ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                    projector=projector, cuda_toolkit_bin=args.cuda_toolkit_bin,
                                    additional_ort_projections=off['retina_to_l3'],
                                    tm2_projections=off['lamina_to_tm'], t5_projections=off['tm_to_t5'],
                                    candidate_projections=routes, joint_t4=joint)) as circuit:
        del ctx
        ref = circuit.reference
        owner = circuit._candidates[POPULATION]
        if (circuit._cuda is None or ref.dt != DT_MS or ref.delay != 18
                or abs(ref.joint_membrane.equilibrium() - baseline) > 2e-12
                or not np.all(ref.point_voltage[owner.source_indices] == ref.rest)):
            raise RuntimeError('CUDA, delay or source equilibrium differs from the stated model')
        delay = ref.delay
        route = {'name': POPULATION, 'pairs': len(added), 'contacts': sum(row[3] for row in added),
                 'config_sha256': owner.config_sha256, 'point_baseline_and_midpoint_mv': ref.rest,
                 'joint_baseline_and_midpoint_mv': baseline, 'reversal_mv': routes[-1].reversal_mv,
                 'max_rate_per_contact_ms': routes[-1].max_rate_per_contact_ms,
                 'tonic_conductance_per_ms': float(owner.baseline_conductance_rate_per_ms[0])}
        pilot = circuit.make_pilot(monitor_bodies=(*bodies[len(MOTOR_BODIES):], *extra))
        prefix, prefix_pop, _ = observe(pilot, sequences['zero'][:onset], len(bodies), True)
        fork = pilot.checkpoint()
        for held in (False, True):
            for name, frames in sequences.items():
                key = name + ('_held' if held else '')
                pilot.restore(fork)
                circuit.hold_candidate_release_at_rest(POPULATION, held)
                if key == 'positive':
                    split = pitch.ACTIVE_EXPOSURE
                    head, front, first = observe(pilot, frames[onset:split], len(bodies), True)
                    active = pilot.checkpoint()
                    tail, rest, last = observe(pilot, frames[split:], len(bodies), True)
                    pilot.restore(active)
                    repeat, repeated_pop, _ = observe(pilot, frames[split:split + 1], len(bodies), True)
                    equal = (same_bytes(repeated_pop, rest[:HOLD])
                             and all(same_bytes(repeat[k], v[:HOLD]) for k, v in tail.items()))
                    pending = {a.name: int(np.count_nonzero(b.route.history != a.route.history))
                               for a, b in zip(fork.circuit.candidates, active.circuit.candidates, strict=True)}
                    sample, voltage, spikes = joined((head, tail)), np.vstack((front, rest)), first + last
                    del head, tail, front, rest
                else:
                    sample, voltage, spikes = observe(pilot, frames[onset:], len(bodies), True)
                traces[key] = sample
                full[key] = np.hstack((sample['point_voltage'], voltage))[:, columns]
                counts[key] = spikes + int(sample['spikes'][:, [i for i in columns if i < len(bodies)]].sum())
                del voltage
                print(f'Completed {key}', flush=True)

    def summarize(suffix):
        zero = 'zero' + suffix
        contrasts, branches = {}, {}
        for name in NAMES[1:]:
            key = name + suffix
            grouped, cells, muscle = compare({'motion': traces[key], 'fixed_craft': traces[zero]},
                                             origin, bodies, groups)
            branches[name] = traces[key]['point_voltage'][:, index[VS]] - traces[zero]['point_voltage'][:, index[VS]]
            peak = np.max(np.abs(full[key] - full[zero]), axis=0)
            changed = set(np.asarray(registry)[peak > FLOOR_MV])
            contrasts[name] = {'groups': grouped, 'cells': cells, 'muscle': muscle,
                               'active_t4_count': len(changed), 'peak_abs_t4_mv': float(peak.max()),
                               'responding_endpoints': coverage(endpoints | added_endpoints, changed)}
        return {'contrasts': contrasts, 'direction': pitch.direction(branches, origin),
                't4_population_spikes_after_fork': {name: counts[name + suffix] for name in NAMES}}, branches

    live, live_vs = summarize('')
    held, held_vs = summarize('_held')
    interaction = pitch.direction({name: live_vs[name] - held_vs[name] for name in NAMES[1:]}, origin)
    early = all(same_bytes(values[:delay], traces[name + '_held'][k][:delay])
                for name in NAMES for k, values in traces[name].items())
    trace = args.output / 'traces.npz'
    np.savez_compressed(trace, bodies=bodies, exposure_ticks=ticks, t4_bodies=registry,
                        t4_common=np.hstack((prefix['point_voltage'], prefix_pop))[:, columns],
                        **{f't4_{name}': values for name, values in full.items()},
                        **{f'{name}_{k}': v for name, arm in {'common': prefix, **traces}.items()
                           for k, v in arm.items()})
    result = {
        'schema': 'mukha.binocular-right-t4d-population.v1', 'gpu': gpu, 'graph_sha256': GRAPH_ID,
        'graph_objects': size[0], 'graph_pairs': size[1], 'capture_sha256': RIGHT_CAPTURE_SHA,
        'frames_sha256': capture['trace_sha256'], 'off_paths_sha256': OFF_PATHS_SHA,
        'on_parents': {key: value[1] for key, value in pitch.PARENTS.items()},
        'projector_parent_sha256': pitch.T5_PARENT_SHA, 'pairs_replaced': rows, 'population_route': route,
        'scope': 'hypothetical graded output for all right point T4d inputs to VS 10112, joint 99863 retained; '
                 'fixed gaze, prescribed frames, no independent physiological or actuator test',
        'control': 'hold only the added presynaptic release input at point rest from the fork; '
                   'interaction = (live pitch - live zero) - (held pitch - held zero)',
        'induction': False, 'visibility': visibility, 'observed_bodies': bodies, 'point_voltage_floor_mv': FLOOR_MV,
        'dt_ms': DT_MS, 'hold_ticks': HOLD, 'delay_ticks': delay, 'onset_tick': origin,
        'checkpoint_tick': active.tick, 'active_checkpoint_repeat': equal, 'first_delay_bitwise_equal': early,
        'changed_history_entries_at_checkpoint': pending, 'added_history_changed': pending[POPULATION] > 0,
        **live, 'held': held, 'interaction': interaction, 'traces_sha256': digest(trace),
        'verdict': ('opposed_during_motion' if live['direction']['moving']['opposed_mean_vs']
                    else 'no_opposed_mean_during_motion'),
        'elapsed_seconds': perf_counter() - start,
    }
    (args.output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps({k: result[k] for k in ('verdict', 'interaction', 'active_checkpoint_repeat',
                                             'first_delay_bitwise_equal', 'added_history_changed')}), flush=True)
    if not (early and equal):
        raise RuntimeError('causal delay or active restore failed; see saved observations')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges', 'l2-edges',
                 'capture', 'frames', 'projector-reference', 'parents', 'off-paths', 'cuda-toolkit-bin', 'output'):
        cli.add_argument('--' + name, type=Path, required=True)
    run(cli.parse_args())
