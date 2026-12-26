"""Exercise the joint T4 prepare phase in the resident full MaleCNS runtime."""

import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from .native_t4_input_check import Anatomy, FORWARD, GRAPH_ID, GradedProjection, digest, exact, make_circuit
from .native_t4_input_check import resolve as native_paths
from .resident_t4_prepare import JointT4Config
from .t4_joint_assay import TARGET, resolve as t4_inputs


GLU, ACH = 'Mi9_T4_joint', 'Mi1_Tm3_T4_joint'
TICKS, SPLIT = 90, 38
FLOOR, TOLERANCE = 1e-6, 2e-10


def setup(args):
    args.t4_iv = args.sources / 'glu_iv_by_cell.json'
    projector, _, paths, _, old_routes, *_ = native_paths(args)
    families, parameters, maximum, source_digests = t4_inputs(args.graph_dir, args.receptor_table, args.sources)
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    incoming = anatomy.inputs(TARGET)
    ordinary_body, ordinary_edge, ordinary_count = max(anatomy.typed(incoming, 'Mi4'), key=lambda row: row[2])
    anatomy.inputs.cache_clear()
    previous = next(route for route in old_routes if route.name == FORWARD)
    glu, ach = families['Mi9'], families['Mi1'] + families['Tm3']
    matched = tuple(GradedProjection(name, tuple((body, TARGET, count) for body, _, count in pairs), rev)
                    for name, pairs, rev in zip((GLU, ACH), (glu, ach), parameters['reversal_mv']))
    config = JointT4Config((GLU, ACH), parameters['capacitance_pf'], parameters['leak_ns'],
                           parameters['leak_reversal_mv'], maximum)
    setup_report = {'sources_sha256': source_digests, 'ordinary_Mi4': (ordinary_body, ordinary_edge, ordinary_count),
                    'inputs_pre_csr_contacts': families, 'membrane': parameters, 'max_by_receptor_ns': maximum}
    return projector, paths, (previous, *matched), config, incoming, setup_report


def prepare(circuit, incoming, replaced, ordinary):
    ref = circuit.reference
    membrane = ref.joint_membrane
    bodies = {pre for pre, _, _ in incoming} | {TARGET}
    indices = {int(body): i for i, body in enumerate(circuit.body_ids)
               if body in bodies}
    target = indices[TARGET]
    if (target in ref.local_post or target in ref.boundary.source_post or membrane.target != target
            or not ref.cutover.matrix.data[ordinary[1]]):
        raise ValueError('expected T4 with ordinary Mi4 and no APL/local receivers')
    if np.any(ref.cutover.matrix.data[replaced]):
        raise ValueError('graded contacts must be absent from the ordinary sum')
    nodes = np.array([indices[pre] for pre, _, _ in incoming] + [target])
    drive = np.zeros((TICKS, len(circuit.body_ids)), dtype=np.float64)
    drive[0, membrane.routes[0].source_indices] = -4.
    drive[4, membrane.routes[1].source_indices] = 6.
    drive[2, indices[ordinary[0]]] = 12.
    # Deliberately fire an already replaced source. Its weight must stay out
    # of the ordinary trace when that spike comes due.
    drive[27, membrane.routes[0].source_indices[0]] = 16.
    weights = np.array([ref.cutover.matrix.data[edge] for _, edge, _ in incoming])
    return nodes, drive, weights


def replay(circuit, observed, drive, nodes, weights, *, held):
    """Replay the receiver from actual presynaptic point state and spikes."""
    ref = circuit.reference
    membrane = ref.joint_membrane
    sources = {int(node): i for i, node in enumerate(nodes[:-1])}
    parts = [np.array([sources[int(node)] for node in route.source_indices]) for route in membrane.routes]
    initial = [route.checkpoint() for route in membrane.routes]
    pre = np.full(len(sources), ref.rest)
    ready = np.zeros(len(sources), dtype=np.int64)
    s_pre = np.zeros(len(sources))
    v, s, target_ready = membrane.equilibrium(), 0., 0
    expected = np.empty((TICKS, 2))
    expected_spikes = np.empty(TICKS, dtype=np.uint8)
    for t in range(TICKS):
        enable = ready <= t
        pre[enable] = (ref.rest + ref.a * (pre[enable] - ref.rest) + ref.c * s_pre[enable]
                       + drive[t, nodes[:-1]][enable])
        if target_ready <= t:
            v = membrane.step(v, s)
            fired = v > ref.threshold
            arrival = observed['spikes'][t - ref.delay, :-1] @ weights if t >= ref.delay else 0.
            s = ref.b * s + arrival
            if fired:
                v, s, target_ready = ref.reset, 0., t + ref.refractory
        else:
            fired = False
        for route, part in zip(membrane.routes, parts):
            sample = np.full(len(part), ref.rest) if held else pre[part]
            route.advance(t, sample, np.array([v]))
        expected[t] = v, s
        expected_spikes[t] = fired
        spiked = observed['spikes'][t, :-1].astype(bool)
        ready[spiked] = t + ref.refractory * ~ref.sensory[nodes[:-1]][spiked]
        pre = observed['point_voltage'][t, :-1].copy()
        s_pre = observed['point_synapse'][t, :-1]
    for route, state in zip(membrane.routes, initial):
        route.restore(state)
    return expected, expected_spikes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges', 'l2-edges',
                 'cuda-toolkit-bin', 'parent', 'flash-parent', 'sources', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if not args.preflight and args.output.exists():
        raise FileExistsError(args.output)
    projector, paths, routes, config, incoming, report = setup(args)
    families = report['inputs_pre_csr_contacts']
    replaced = [edge for rows in families.values() for _, edge, _ in rows]
    report.update(graph_sha256=GRAPH_ID, schema='mukha.native-joint-t4-phase.v1', target=TARGET, split_tick=SPLIT,
                  tolerances={'parity_mv': TOLERANCE, 'contrast_mv': FLOOR},
                  scope='full-graph phases under synthetic presynaptic point inputs', physiology_accepted=False)
    toolkit = None if args.preflight else args.cuda_toolkit_bin
    if toolkit is not None:
        import torch

        report['gpu'] = torch.cuda.get_device_name()
        if 'RTX 3070' not in report['gpu']:
            raise RuntimeError('expected the local RTX 3070')
    with closing(make_circuit(args, paths, projector, routes, toolkit, joint_t4=config)) as circuit:
        nodes, drive, weights = prepare(circuit, incoming, replaced, report['ordinary_Mi4'])
        report['inputs_bodies_in_observer_order'] = circuit.body_ids[nodes].tolist()
        if args.preflight:
            sample = circuit.advance(0, drive[:1], induction=0, observe_nodes=nodes)
            report['cpu_start_tick_point_shape'] = list(sample['point_voltage'].shape)
            print(json.dumps(report, indent=2, allow_nan=False))
            return
        initial = circuit.checkpoint()
        run = lambda start, stop: circuit.advance(start, drive[start:stop], induction=0, observe_nodes=nodes)
        head = run(0, SPLIT)
        checkpoint = circuit.checkpoint()
        tail = run(SPLIT, TICKS)
        live = {name: np.concatenate((head[name], tail[name])) for name in head}
        circuit.restore(checkpoint)
        repeated = run(SPLIT, TICKS)
        report['bitwise_replay_with_live_queues'] = all(exact(values, repeated[name]) for name, values in tail.items())
        delay = circuit.reference.delay
        pending = []
        for start, mid in zip(initial.candidates[1:], checkpoint.candidates[1:]):
            indices = np.arange(SPLIT - delay, SPLIT) % len(mid.route.history)
            pending.append(int(np.count_nonzero(mid.route.history[indices] != start.route.history[indices])))
        report['live_queue_records'] = pending
        circuit.restore(initial)
        for name in (GLU, ACH):
            circuit.hold_candidate_release_at_rest(name, True)
        held = run(0, TICKS)
        result = {}
        for name, sample in (('active', live), ('held', held)):
            expected, spikes = replay(circuit, sample, drive, nodes, weights, held=name == 'held')
            current = sample['point_synapse'][:, -1]
            result[name] = {
                'max_voltage_error_mv': float(np.max(np.abs(sample['point_voltage'][:, -1] - expected[:, 0]))),
                'max_ordinary_trace_error_mv': float(np.max(np.abs(current - expected[:, 1]))),
                'spikes_exact': bool(np.array_equal(spikes, sample['spikes'][:, -1])),
                'max_ordinary_trace_mv': float(np.max(np.abs(current))),
            }
        report['comparison'] = result
        report['early_voltage_difference_mv'] = float(np.max(np.abs(
            live['point_voltage'][:delay + 1, -1] - held['point_voltage'][:delay + 1, -1])))
        report['late_voltage_difference_mv'] = float(np.max(np.abs(
            live['point_voltage'][delay + 1:, -1] - held['point_voltage'][delay + 1:, -1])))
        selected_columns = [i for i, row in enumerate(incoming) if row[1] in replaced]
        report['replaced_pairs_source_spikes'] = int(live['spikes'][:-delay, selected_columns].sum())
    report['numerical_assay_pass'] = (
        report['bitwise_replay_with_live_queues'] and all(report['live_queue_records'])
        and report['early_voltage_difference_mv'] == 0. and report['late_voltage_difference_mv'] > FLOOR
        and report['replaced_pairs_source_spikes'] > 0
        and all(row['spikes_exact'] and row['max_voltage_error_mv'] < TOLERANCE
                and row['max_ordinary_trace_error_mv'] < TOLERANCE and row['max_ordinary_trace_mv'] > FLOOR
                for row in report['comparison'].values()))
    names = ('native_t4_joint_check.py', 'resident_ort_pilot.py', 'resident_t4_prepare.py', 'resident_t4_prepare.cu',
             'resident_cpu_observation.py', 'resident_cuda_win.py', 't4_joint_membrane.py')
    report['source_sha256'] = {name: digest(Path(__file__).with_name(name)) for name in names}
    args.output.mkdir()
    traces = args.output / 'traces.npz'
    np.savez_compressed(traces, **{f'{arm}_{field}': values
                                  for arm, wave in (('active', live), ('held', held)) for field, values in wave.items()})
    report['traces_sha256'] = digest(traces)
    (args.output / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps({key: value for key, value in report.items() if key != 'inputs_pre_csr_contacts'},
                     indent=2, allow_nan=False))
    if not report['numerical_assay_pass']:
        raise RuntimeError('full graph phase test failed; see result.json')


if __name__ == '__main__':
    main()
