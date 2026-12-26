"""Probe a graded L2–Dm15–L2 candidate on the real MaleCNS flash input."""

import argparse
import json
from pathlib import Path

import numpy as np

from .lamina_lai_release_control import exact
from .native_l2_feedback_sources import FLASH_RESULT
from .native_l2_flash_check import (
    AdaptedFlightVision, Anatomy, DT_MS, END_TICKS, FLASH_TICKS, FLOOR_MV,
    FlightVision, MOTOR_BODIES, PARENT_SHA, ResidentOrtCircuit, digest, frame, metrics, screen,
)
from .native_l3_l4_cut_check import observe
from .resident_lamina_ort_check import PARAMETERS
from .resident_ort_pilot import GradedProjection


ANATOMY_SHA = 'f8aa4f0df2944db4cfdc22f878bc955e43097af3c9ab14ce8f70bd2e78e1bcbc'
EXPRESSION_SHA = 'd180adb1ac588d5d792af5e9f4eaf82659bfe3ad006a3a3ed99e1b203ee6f852'
FORWARD, RETURN = 'L2_to_Dm15', 'Dm15_to_L2'


def resolve(args):
    population = args.parent / 'paths.json'
    flash = args.flash_parent / 'result.json'
    if (digest(args.anatomy) != ANATOMY_SHA or digest(args.expression) != EXPRESSION_SHA
            or digest(flash) != FLASH_RESULT or digest(args.parent / 'result.json') != PARENT_SHA):
        raise ValueError('different source evidence for the candidate')
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    scope = json.loads(args.anatomy.read_bytes())
    reference = json.loads(flash.read_bytes())
    if digest(population) != reference['paths_sha256'] or scope['graph_sha256'] != reference['graph_sha256']:
        raise ValueError('different reference geometry')
    targets = scope['target_l2_bodies']
    returns = [(pre, post, edge, n) for post in targets
               for pre, edge, n in anatomy.typed(anatomy.inputs(post), 'Dm15')]
    relays = sorted({pre for pre, _, _, _ in returns})
    forwards = [(pre, post, edge, n) for post in relays
                for pre, edge, n in anatomy.typed(anatomy.inputs(post), 'L2')]
    expected = scope['partner_families']['Dm15']['all_return_edges']
    if len(returns) != expected['return_pairs'] or sum(r[3] for r in returns) != expected['return_contacts']:
        raise ValueError('different Dm15 return scope')
    anatomy.inputs.cache_clear()
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / 'body_ids.npy', author_vertical=True)
    gray = frame(0, .5)
    projector = AdaptedFlightVision(vision, gray, baseline_scope='uniform gray, 70 by 40 degree frontal flash')
    if projector.metadata() != reference['projector']:
        raise ValueError('different flash projector')
    optics = {'gray': gray, 'dark': screen(vision, 0.), 'light': screen(vision, 1.)}
    return json.loads(population.read_bytes()), projector, optics, targets, relays, forwards, returns


def assemble(args, paths, projector, forwards, returns):
    from male_cns_artificial_profile_20261122 import load_graph

    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    specs = tuple(GradedProjection(name, tuple((pre, post, n) for pre, post, _, n in pairs), reversal)
                  for name, pairs, reversal in ((FORWARD, forwards, 0.), (RETURN, returns, -80.)))
    circuit = ResidentOrtCircuit(
        ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges, projector=projector,
        cuda_toolkit_bin=None if args.preflight else args.cuda_toolkit_bin,
        additional_ort_projections=paths['retina_to_l3'], tm2_projections=paths['lamina_to_tm'],
        t5_projections=paths['tm_to_t5'], candidate_projections=specs,
    )
    return circuit


def held(circuit, forward, feedback):
    circuit.hold_candidate_release_at_rest(FORWARD, forward)
    circuit.hold_candidate_release_at_rest(RETURN, feedback)


def study(circuit, optics, targets, relays):
    pilot = circuit.make_pilot(monitor_bodies=targets + relays)
    baseline = pilot.checkpoint()
    delay = circuit.reference.delay
    min_forward, min_return = 2 * delay + 1, 3 * delay + 2
    split_tick = min_forward + max(1, delay // 2)
    during = split_tick + 40
    start = len(MOTOR_BODIES)
    target = slice(start, start + len(targets))
    relay = slice(target.stop, None)
    waves = {'gray': observe(pilot, optics['gray'], 0, END_TICKS)}
    pilot.restore(baseline)
    held(circuit, True, True)
    fixed_gray = observe(pilot, optics['gray'], 0, during)
    checks = {'gray_controls_equal': all(exact(values, waves['gray'][key][:during])
                                        for key, values in fixed_gray.items())}
    pending = {}
    for polarity in ('dark', 'light'):
        for condition, freeze_feed, freeze_return in (
                ('intact', False, False), ('forward_only', False, True), ('held', True, True)):
            key = f'{polarity}_{condition}'
            pilot.restore(baseline)
            held(circuit, freeze_feed, freeze_return)
            if key == 'light_intact':
                head = observe(pilot, optics[polarity], 0, split_tick)
                split = pilot.checkpoint()
                tail = observe(pilot, optics[polarity], split_tick, END_TICKS)
                waves[key] = {field: np.concatenate((head[field], tail[field])) for field in head}
                for route, initial in zip(split.circuit.candidates, baseline.circuit.candidates):
                    queued = np.arange(split_tick - delay, split_tick) % len(route.route.history)
                    pending[route.name] = int(np.count_nonzero(
                        route.route.history[queued] != initial.route.history[queued]))
                held(circuit, True, True)
                pilot.restore(split)
                resumed = observe(pilot, optics[polarity], split_tick, during)
                checks['restore_with_pending_release'] = all(pending.values()) and all(
                    exact(trace, waves[key][field][split_tick:during]) for field, trace in resumed.items())
            else:
                waves[key] = observe(pilot, optics[polarity], 0, END_TICKS)
            print(f'Completed {key}', flush=True)
    time = DT_MS * (np.arange(END_TICKS) + 1)
    late = (time >= 40.) & (time < 250.)
    normal = waves['gray']['point_voltage'][:, target]
    output = {}
    for polarity, sign in (('dark', 1), ('light', -1)):
        on, forward, fixed = (waves[f'{polarity}_{name}']['point_voltage']
                              for name in ('intact', 'forward_only', 'held'))
        feed = forward[:, relay] - fixed[:, relay]
        back = on[:, target] - forward[:, target]
        feed_ticks = np.flatnonzero(np.max(np.abs(feed), axis=1) > FLOOR_MV)
        back_ticks = np.flatnonzero(np.max(np.abs(back), axis=1) > FLOOR_MV)
        checks[f'{polarity}_delay'] = (exact(forward[:min_forward, relay], fixed[:min_forward, relay])
                                       and exact(on[:min_return, target], forward[:min_return, target])
                                       and bool(feed_ticks.size and back_ticks.size))
        checks[f'{polarity}_expected_sign'] = bool(
            (sign * feed.mean(axis=1)).max() > FLOOR_MV and (-sign * back[late].mean(axis=1)).max() > FLOOR_MV)
        output[polarity] = {
            'first_forward_tick': int(feed_ticks[0]) if feed_ticks.size else None,
            'first_return_tick': int(back_ticks[0]) if back_ticks.size else None,
            'peak_forward_mean_in_expected_direction_mv': float((sign * feed.mean(axis=1)).max()),
            'peak_late_return_mean_in_expected_direction_mv': float((-sign * back[late].mean(axis=1)).max()),
            'intact_l2': metrics(time, sign * (on[:, target] - normal).mean(axis=1)),
            'held_return_l2': metrics(time, sign * (forward[:, target] - normal).mean(axis=1)),
        }
    return waves, {'checks': checks, 'first_allowed_forward_tick': min_forward,
                   'first_allowed_return_tick': min_return, 'split_tick': split_tick,
                   'pending_nonbaseline_release_at_split': pending, 'polarity': output,
                   'engineering_pass': all(checks.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges',
                 'l2-edges', 'cuda-toolkit-bin', 'parent', 'flash-parent', 'anatomy', 'expression', 'output'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if args.output.exists() and not args.preflight:
        raise FileExistsError(args.output)
    paths, projector, optics, targets, relays, forwards, returns = resolve(args)
    circuit = assemble(args, paths, projector, forwards, returns)
    try:
        from .t5_ct1_slice import GRAPH_ID

        report = {
            'schema': 'mukha.native-l2-dm15-loop.v1', 'graph_sha256': GRAPH_ID,
            'program_sha256': digest(Path(__file__)),
            'resident_source_sha256': digest(Path(__file__).with_name('resident_ort_pilot.py')),
            'anatomy_sha256': ANATOMY_SHA, 'expression_sha256': EXPRESSION_SHA, 'flash_sha256': FLASH_RESULT,
            'parameters_candidate_only': {**PARAMETERS, 'forward_reversal_mv': 0., 'return_reversal_mv': -80.},
            'dt_ms': circuit.reference.dt, 'delay_ticks': circuit.reference.delay,
            'flash_ticks': FLASH_TICKS, 'observed_l2': targets, 'observed_dm15': relays,
            'forward_pair_count': len(forwards), 'return_pair_count': len(returns),
            'forward_contacts': sum(row[3] for row in forwards), 'return_contacts': sum(row[3] for row in returns),
            'forward_edges_pre_post_csr_count': forwards, 'return_edges_pre_post_csr_count': returns,
            'physiological_acceptance': False,
        }
        if report['dt_ms'] != DT_MS:
            raise RuntimeError('different flash timebase')
        if args.preflight:
            print(json.dumps({key: report[key] for key in ('graph_sha256', 'delay_ticks', 'forward_pair_count',
                                                          'return_pair_count')}, allow_nan=False))
            return
        import torch

        report['gpu'] = torch.cuda.get_device_name()
        if circuit._cuda is None or 'RTX 3070' not in report['gpu']:
            raise RuntimeError('the candidate requires the local RTX 3070 CUDA path')
        args.output.mkdir(exist_ok=False)
        waves, assertions = study(circuit, optics, targets, relays)
        report.update(assertions)
        saved = args.output / 'traces.npz'
        np.savez_compressed(saved, bodies=np.array(MOTOR_BODIES + tuple(targets + relays)),
                            **{f'{arm}_{field}': trace for arm, data in waves.items() for field, trace in data.items()})
        report['traces_sha256'] = digest(saved)
        (args.output / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        if not report['engineering_pass']:
            raise RuntimeError(f'candidate engineering checks failed: {report["checks"]}')
    finally:
        circuit.close()


if __name__ == '__main__':
    main()
