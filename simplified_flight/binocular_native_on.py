"""Replay the same-pose cabin frames with the pinned right ON and OFF routes."""

import argparse
from contextlib import closing
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .binocular_native_graded import ROUTES, joined, measure
from .binocular_native_replay import FLOOR_MV, HOLD, compare, read_inputs
from .binocular_off_population import OFF_PATHS_SHA, coverage, reached
from .native_t5_check import read_bytes, same_bytes
from .resident_lamina_ort_check import EDGE_SHA
from .resident_ort_pilot import GradedProjection, ResidentOrtCircuit
from .resident_pilot import MOTOR_BODIES
from .resident_t4_prepare import JointT4Config
from .vs_native_off_population import digest
from .vs_visual_population import Anatomy, VS


PARENTS = {
    'cohort': ('cohort.json', '2aa5dc7492d4f0b1730acb7db7af5d86b0c0cdfdb69f822900137e4d16f1e846',
               'causal_path_checks_pass'),
    'joint': ('joint.json', '4197502f0e8cba63662d288f0dea93654b787b43d9b1564682eef67653346748',
              'numerical_assay_pass'),
    'l1': ('l1.json', '601a246c26e226c8d8e4da7be1eb71fe62901ae8b8c4414a4155482fc062c49a',
           'delivery_assay_pass'),
    'output': ('output.json', '82e4795d09daad4a6be37a2b48001da11b1533cb0ab52fbacf95c3d5a22dc8ec',
               'delivery_assay_pass'),
}
TARGET = 99863
GLU, ACH, DIRECT = 'Mi9_T4_joint', 'Mi1_Tm3_T4_joint', 'T4d_VS'
ACTIVE_EXPOSURE = 30


def parents(folder, graph):
    results = {}
    for key, (name, sha, passed) in PARENTS.items():
        result = json.loads(read_bytes(folder / name, sha))
        if result[passed] is not True or result['graph_sha256'] != graph:
            raise ValueError(f'ON parent failed or uses a different graph: {name}')
        results[key] = result
    return results


def specifications(anatomy, evidence):
    cohort, joint = evidence['cohort'], evidence['joint']
    first = cohort['candidate_edges_pre_post_csr_count']
    families = joint['inputs_pre_csr_contacts']
    membrane = joint['membrane']
    if joint['target'] != TARGET or evidence['output']['retinal_parent_sha256'] != PARENTS['l1'][1]:
        raise ValueError('the joint T4d and output parent differ')
    config = JointT4Config((GLU, ACH), membrane['capacitance_pf'], membrane['leak_ns'],
                           membrane['leak_reversal_mv'], tuple(joint['max_by_receptor_ns']))
    rows = {
        'L3_Mi9': first['L3_to_Mi9'],
        'Mi9_T4_cohort': [row for row in first['Mi9_to_T4'] if row[1] != TARGET],
        'L1_Mi1_Tm3': [row for edges in evidence['l1']['replaced_pre_post_csr_contacts'].values() for row in edges],
        GLU: [(pre, TARGET, edge, count) for pre, edge, count in families['Mi9']],
        ACH: [(pre, TARGET, edge, count) for family in ('Mi1', 'Tm3') for pre, edge, count in families[family]],
    }
    direct_pre, direct_post, count, edge = evidence['output']['pre_post_contacts_csr']
    if (direct_pre, direct_post) != (TARGET, VS):
        raise ValueError('the focal T4d must deliver to the pinned VS')
    rows[DIRECT] = [(direct_pre, direct_post, edge, count)]
    rows.update({name: [(pre, post, edge, count)] for name, ((pre, post, count, edge), _, _) in ROUTES.items()})
    reversals = {'L3_Mi9': 0., 'Mi9_T4_cohort': cohort['t4_reversal_mv'],
                 'L1_Mi1_Tm3': evidence['l1']['hypothetical_parameters']['chloride_mv'],
                 GLU: membrane['reversal_mv'][0], ACH: membrane['reversal_mv'][1],
                 DIRECT: evidence['output']['reversal_mv']}
    reversals.update({name: entry[1] for name, entry in ROUTES.items()})
    rate = {name: entry[2] for name, entry in ROUTES.items()}
    rate[DIRECT] = evidence['output']['engineering_kinetics']['max_rate_per_contact_ms']
    baseline = evidence['output']['baseline_pre_mv']
    for edges in rows.values():
        for pre, post, edge, count in edges:
            anatomy.verify_pair((pre, post, count, edge))
    shape = lambda values: tuple((pre, post, count) for pre, post, _, count in values)
    routes = tuple(GradedProjection(name, shape(edges), reversals[name],
                                   baseline_pre_mv=baseline if name == DIRECT else None,
                                   release_midpoint_mv=baseline if name == DIRECT else None,
                                   max_rate_per_contact_ms=rate.get(name)) for name, edges in rows.items())
    return routes, config, rows, baseline


def visual_coverage(anatomy, projector, sequences, l1_table, off, rows):
    drives = {name: [projector.project(frame)[1] for frame in frames] for name, frames in sequences.items()}
    changed = np.any(np.abs(np.subtract(drives['motion'], drives['fixed_craft'])) > FLOOR_MV, axis=0)
    vision = projector._vision
    right = set(vision.body_ids[changed & vision._right].tolist())
    read_bytes(l1_table, EDGE_SHA['l1'])
    with l1_table.open(encoding='utf8', newline='') as stream:
        l1 = {int(row['l1_body_id']) for row in csv.DictReader(stream)
              if int(row['r16_body_id']) in right}
    l3 = reached(off['retina_to_l3'], right)
    raw_t4 = {TARGET} | {post for _, post, _, _ in rows['Mi9_T4_cohort']}
    lpi = anatomy.typed(anatomy.inputs(VS), 'LPi34')
    endpoints = {
        'T4d_to_VS': [(body, VS, count) for body, _, count in anatomy.typed(anatomy.inputs(VS), 'T4d')
                      if anatomy.side[body] == 'R'],
        'T4c_to_LPi34': [(body, post, count) for post, _, _ in lpi
                         for body, _, count in anatomy.typed(anatomy.inputs(post), 'T4c')
                         if anatomy.side[body] == 'R'],
    }
    def linked(relays, lamina_family, supported):
        return any(pre in supported for relay in relays for pre, _, _ in
                   anatomy.typed(anatomy.inputs(relay), lamina_family))

    l1_mapped, l3_mapped = set(), set()
    full_targets = raw_t4 | {pre for edges in endpoints.values() for pre, _, _ in edges}
    for target in full_targets:
        incoming = anatomy.inputs(target)
        if linked([pre for name in ('Mi1', 'Tm3') for pre, _, _ in anatomy.typed(incoming, name)], 'L1', l1):
            l1_mapped.add(target)
        if linked([pre for pre, _, _ in anatomy.typed(incoming, 'Mi9')], 'L3', l3):
            l3_mapped.add(target)
    pairs = lambda name: [(pre, post, count) for pre, post, _, count in rows[name]]
    mi9 = reached(pairs('L3_Mi9'), l3)
    ach = reached(pairs('L1_Mi1_Tm3'), l1)
    live = reached(pairs('Mi9_T4_cohort') + pairs(GLU), mi9) | reached(pairs(ACH), ach)
    landmarks = {'ON_L1': sorted({pre for pre, _, _, _ in rows['L1_Mi1_Tm3']}),
                 'ON_L3': sorted({pre for pre, post, _, _ in rows['L3_Mi9']
                                  if post in {x[0] for x in rows[GLU]}}),
                 'ON_Mi9': sorted({pre for pre, _, _, _ in rows[GLU]}),
                 'ON_Mi1_Tm3': sorted({pre for pre, _, _, _ in rows[ACH]}),
                 'ON_T4d': [TARGET], 'ON_VS': [VS]}
    registry = sorted(raw_t4 | {pre for edges in endpoints.values() for pre, _, _ in edges})
    details = {'changed_right_receptors': len(right), 'cohort_body_count': len(registry),
               'right_endpoint_total': coverage(endpoints, set(registry)),
               'right_endpoint_anatomical_l1': coverage(endpoints, l1_mapped),
               'right_endpoint_anatomical_l3': coverage(endpoints, l3_mapped),
               'right_endpoint_installed': coverage(endpoints, live),
               'installed_covered_t4': len(live), 'focal_t4_installed_covered': TARGET in live}
    return details, landmarks, registry, endpoints


def observe(pilot, frames, end_normal, keep_population):
    small, voltages, population_spikes = [], [], 0
    for frame in frames:
        commands = pilot.advance_held(frame.tick, frame, 25., HOLD, induction=False)
        trace = pilot.last_trace
        small.append({**{key: values[:, :end_normal].copy() for key, values in trace.items()},
                      'muscle_activation': np.array([(m.rf_tibia_extensor, m.rf_tibia_flexor) for m in commands])})
        if keep_population:
            voltages.append(trace['point_voltage'][:, end_normal:].copy())
        population_spikes += int(trace['spikes'][:, end_normal:].sum())
    return joined(small), np.concatenate(voltages) if keep_population else None, population_spikes


def run(args):
    clock = perf_counter()
    _, off_parent, projector, sequences, ticks, metadata = read_inputs(args)
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    if off_parent['graph_sha256'] != GRAPH_ID:
        raise ValueError('cabin and native graph differ')
    evidence = parents(args.parents, GRAPH_ID)
    off = json.loads(read_bytes(args.off_paths, OFF_PATHS_SHA))
    anatomy = Anatomy(args.graph_dir, args.receptor_table)
    routes, joint, rows, baseline = specifications(anatomy, evidence)
    visibility, landmarks, registry, endpoints = visual_coverage(anatomy, projector, sequences, args.l1_edges, off, rows)
    anatomy.inputs.cache_clear()
    del anatomy
    result = {'schema': 'mukha.binocular-native-on.v1', **metadata, **visibility, 'graph_sha256': GRAPH_ID,
              'on_parent_sha256': {key: config[1] for key, config in PARENTS.items()},
              'off_paths_sha256': OFF_PATHS_SHA, 'pairs_replaced': rows, 'baseline_t4_mv': baseline,
              'scope': 'right population Mi9 route, one joint T4d and its 29-contact VS connection'}
    print(json.dumps({'preflight': True, **visibility}, allow_nan=False), flush=True)
    if args.preflight:
        return
    args.output.mkdir(exist_ok=False, parents=True)
    if not visibility['installed_covered_t4']:
        result['verdict'] = 'no_installed_on_route_reached'
    else:
        import torch

        gpu = torch.cuda.get_device_name(0)
        if torch.cuda.device_count() != 1 or gpu != 'NVIDIA GeForce RTX 3060':
            raise RuntimeError('the full MaleCNS requires a single RTX 3060')
        groups = dict(metadata['monitor_groups']) | landmarks
        bodies = list(dict.fromkeys(body for group in groups.values() for body in group))
        # Observe the focal T4d once and put it back in the population's saved column order.
        extra = [body for body in registry if body not in bodies]
        index = {body: i for i, body in enumerate((*bodies, *extra))}
        columns = [index[body] for body in registry]
        already_observed_t4 = [i for i in columns if i < len(bodies)]
        onset = metadata['first_changed_exposure']
        if not onset < ACTIVE_EXPOSURE < len(ticks):
            raise ValueError('checkpoint must lie inside the active interval')
        ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
        with closing(ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges, l2_edges=args.l2_edges,
                                        projector=projector, cuda_toolkit_bin=args.cuda_toolkit_bin,
                                        additional_ort_projections=off['retina_to_l3'],
                                        tm2_projections=off['lamina_to_tm'], t5_projections=off['tm_to_t5'],
                                        candidate_projections=routes, joint_t4=joint)) as circuit:
            del ctx
            ref = circuit.reference
            if circuit._cuda is None or abs(ref.joint_membrane.equilibrium() - baseline) > 2e-12:
                raise RuntimeError('focal membrane baseline or physical backend differs')
            ordinary, edge, _ = evidence['joint']['ordinary_Mi4']
            target_index = ref.joint_membrane.target
            if (not ref.cutover.matrix.data[edge] or target_index in ref.local_post
                    or target_index in ref.boundary.source_post):
                raise RuntimeError(f'focal T4 must retain its ordinary Mi4 input {ordinary}')
            delay = ref.delay
            pilot = circuit.make_pilot(monitor_bodies=(*bodies[len(MOTOR_BODIES):], *extra))
            physical_onset = int(ticks[onset])
            prefix, prefix_pop, _ = observe(pilot, sequences['fixed_craft'][:onset], len(bodies), True)
            fork = pilot.checkpoint()
            probes, full, counts = {}, {}, {}
            for held in (False, True):
                for name, seq in sequences.items():
                    key = f'{name}_held' if held else name
                    pilot.restore(fork)
                    circuit.hold_candidate_release_at_rest(DIRECT, held)
                    if key == 'motion':
                        head, head_pop, sp1 = observe(pilot, seq[onset:ACTIVE_EXPOSURE], len(bodies), True)
                        active = pilot.checkpoint()
                        rest, rest_pop, sp2 = observe(pilot, seq[ACTIVE_EXPOSURE:], len(bodies), True)
                        pilot.restore(active)
                        short, short_pop, _ = observe(pilot, seq[ACTIVE_EXPOSURE:ACTIVE_EXPOSURE+1],
                                                      len(bodies), True)
                        repeat = all(same_bytes(short[k], v[:len(short[k])]) for k, v in rest.items())
                        repeat &= same_bytes(short_pop, rest_pop[:len(short_pop)])
                        pending = {old.name: int(np.count_nonzero(new.route.history != old.route.history))
                                   for old, new in zip(fork.circuit.candidates, active.circuit.candidates, strict=True)}
                        trace, voltage, spike_count = joined((head, rest)), np.vstack((head_pop, rest_pop)), sp1 + sp2
                    else:
                        trace, voltage, spike_count = observe(pilot, seq[onset:], len(bodies), not held)
                    probes[key] = trace
                    counts[key] = spike_count + int(trace['spikes'][:, already_observed_t4].sum())
                    if not held:
                        full[name] = np.vstack((np.hstack((prefix['point_voltage'], prefix_pop)),
                                                np.hstack((trace['point_voltage'], voltage))))[:, columns]
                    print(f'Completed {key}', flush=True)

        trace_file = args.output / 'traces.npz'
        np.savez_compressed(trace_file, bodies=bodies, physical_exposure_ticks=ticks, t4_bodies=registry,
                            **{f't4_{name}': sample for name, sample in full.items()},
                            **{f'{name}_{key}': values for name, trace in {'common': prefix, **probes}.items()
                               for key, values in trace.items()})
        early = all(same_bytes(probes[name][k][:delay], probes[f'{name}_held'][k][:delay])
                    for name in sequences for k in probes[name])
        contrasts = {}
        for held in (False, True):
            sample = {name: probes[f'{name}_held' if held else name] for name in sequences}
            grouped, cells, muscle = compare(sample, physical_onset, bodies, groups)
            contrasts['held' if held else 'live'] = {'groups': grouped, 'cells': cells, 'muscle': muscle}
        vs = bodies.index(VS)
        voltage = {label: arm['point_voltage'][:, vs] for label, arm in probes.items()}
        live = voltage['motion'] - voltage['fixed_craft']
        held = voltage['motion_held'] - voltage['fixed_craft_held']
        t4_peak = np.max(np.abs(full['motion'] - full['fixed_craft']), axis=0)
        result.update(gpu=gpu, verdict='completed', first_delay_equal=early, active_checkpoint_repeat=repeat,
                      changed_history_entries_at_checkpoint=pending,
                      all_population_spikes_after_fork=counts, delay_ticks=delay, traces_sha256=digest(trace_file),
                      active_t4_count=int(np.count_nonzero(t4_peak > FLOOR_MV)), peak_t4_mv=float(t4_peak.max()),
                      responding_endpoints=coverage(endpoints, set(np.array(registry)[t4_peak > FLOOR_MV])),
                      comparisons=contrasts, interaction_vs=measure(live - held, physical_onset))
    result['elapsed_seconds'] = perf_counter() - clock
    (args.output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps({'verdict': result['verdict'], 'vs': result.get('interaction_vs'),
                      'checkpoint': result.get('active_checkpoint_repeat')}, allow_nan=False), flush=True)
    if not result.get('first_delay_equal', True) or not result.get('active_checkpoint_repeat', True):
        raise RuntimeError('the causal delay or active continuation check failed; see saved traces')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'receptor-table', 'l1-edges', 'l2-edges',
                 'upstream', 't5', 'capture', 'frames', 'parents', 'off-paths', 'cuda-toolkit-bin', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--preflight', action='store_true')
    run(parser.parse_args())
