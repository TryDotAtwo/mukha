"""First acute MaleCNS-to-cockpit check on two held pitch starts and an afferent cut."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from .cockpit import Cockpit
from .embodied import EmbodiedFlight
from .flight_vision import FlightVision
from .pitch_bench import PitchBench
from .resident_pilot import MOTOR_BODIES, ResidentPilot


LAMINA_RECEPTORS = (159278, 168283, 204315, 206683, 229757, 293163)
LAMINA_TARGETS = (27465, 27434)  # Right ME_R_col_09_11, L1 and L2 respectively.


class CpuCircuit:
    """Expose the independent full reference through the resident pilot's API."""

    def __init__(self, ctx, boundary_dir, *, point_callback=None, apl_native_library=None,
                 sparse_point_route=False, cuda_toolkit_bin=None):
        from male_cns_artificial_profile_20261122 import GRAPH_ID, GROUPS, load_boundary
        from .resident_cpu_observation import PreparedAPLRoute, ResidentCPUObservation

        self._cuda = self._cuda_dnovs2 = None
        if cuda_toolkit_bin is not None:
            apl_native_library, sparse_point_route = None, False
        if sparse_point_route and apl_native_library is None:
            raise ValueError('Sparse point routing requires the native Hines CPU solver')
        boundary, params = load_boundary(boundary_dir, ctx['ids'])
        if apl_native_library is None:
            from apl_combined_cpu_reference_20261122 import CombinedCPUReference

            reference_type = CombinedCPUReference
        elif sparse_point_route:
            from apl_combined_cpu_sparse_point_20261130 import SparsePointCPUReference

            reference_type = SparsePointCPUReference
            params = dict(params, apl_native_library=apl_native_library)
        else:
            from apl_combined_cpu_native_hines_20261130 import NativeHinesCPUReference

            reference_type = NativeHinesCPUReference
            params = dict(params, apl_native_library=apl_native_library)
        class FlightReference(ResidentCPUObservation, reference_type):
            pass

        p = ctx['pairs']
        self.reference = FlightReference(
            ctx['row'], ctx['col'], ctx['counts'], ctx['weight'], boundary, sensory_mask=ctx['sensory'],
            graph_source_sha256=GRAPH_ID, local_edge_ids=p['edge_ids'], selected_contacts=p['selected_contacts'],
            contact_unit=.02, teacher=p['teacher'], group_ids=p['group_ids'], groups=GROUPS, **params)
        if sparse_point_route:
            bound_boundary = self.reference.boundary
            bound_boundary.route = PreparedAPLRoute(bound_boundary, self.reference.cutover.edge_weights)
        self.zero_apl = {i: np.zeros(forest.n) for i, forest in boundary.forests.items()}
        self._point_callback = point_callback
        if cuda_toolkit_bin is not None:
            from .dnovs2_cuda import DNOVS2Cuda
            from .resident_cuda_win import ResidentCudaWin

            sources = Path(__file__).resolve().parents[1] / "remote_work" / "hige_order_20261106"
            self._cuda = ResidentCudaWin(self.reference, cuda_toolkit_bin, sources, capture_route=True)
            try:
                self._cuda_dnovs2 = DNOVS2Cuda(self._cuda.stream, cuda_toolkit_bin)
            except Exception:
                self._cuda.close()
                raise

    @property
    def tick(self):
        return self.reference.tick if self._cuda is None else self._cuda.tick

    def advance(self, start_tick, point_inputs, *, induction, observe_nodes):
        if start_tick != self.tick:
            raise ValueError('CPU reference start tick differs')
        if observe_nodes is None:
            raise ValueError('invalid CPU observation indices')
        if self._cuda is not None:
            from .resident_visual_motion import DNOVS2Coupling

            graded = self._point_callback
            after_finish = None
            if graded is not None:
                if not isinstance(graded, DNOVS2Coupling):
                    raise ValueError("CUDA flight supports the DNOVS2 graded point callback")
                q = self._cuda.workspace

                def after_finish(tick):
                    self._cuda_dnovs2.enqueue(q["point_v"], q["allowed"], q["spikes"], graded, tick)

            return self._cuda.advance(start_tick, point_inputs, induction=induction,
                                      observe_nodes=observe_nodes, after_finish=after_finish,
                                      pitch=self._pitch_arrival())
        trace = {'spikes': [], 'point_voltage': [], 'point_synapse': []}
        for drive in point_inputs:
            row = self.reference.step(drive, self.zero_apl, induction, graded_point=self._point_callback,
                                      observe_nodes=observe_nodes)
            for name in trace:
                trace[name].append(row[name])
        return {name: np.stack(values) for name, values in trace.items()}

    def _pitch_arrival(self):
        return None

    def checkpoint(self):
        return self.reference.checkpoint() if self._cuda is None else self._cuda.checkpoint()

    def restore(self, state):
        if self._cuda is None:
            self.reference.restore(state)
        else:
            self._cuda.restore(state)

    def close(self):
        if self._cuda is not None:
            try:
                self._cuda_dnovs2.close()
            finally:
                self._cuda.close()


class CutVision:
    def __init__(self, vision):
        self.vision = vision

    def project(self, eyes):
        indices, values = self.vision.project(eyes)
        return indices, np.zeros_like(values)


def run(args):
    from male_cns_artificial_profile_20261122 import GRAPH_ID, create_circuit, load_graph

    clock = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / 'body_ids.npy')
    if args.backend == 'cpu':
        ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
        body_ids = ctx['ids']
        circuit = CpuCircuit(ctx, args.boundary_dir, apl_native_library=args.apl_native_library,
                             sparse_point_route=args.sparse_point_route)
        del ctx
    else:
        circuit = create_circuit(args.graph_dir, args.pairs, args.library_dir, True, args.boundary_dir)
        body_ids = np.load(args.graph_dir / 'body_ids.npy', mmap_mode='r', allow_pickle=False)

    def make_flight(sign, projector, monitor=()):
        body = Cockpit(args.body, asset_manifest=args.asset_manifest, right_knee_actuation=True)
        pilot = ResidentPilot(circuit, body_ids, projector, monitor_bodies=monitor)
        return EmbodiedFlight(PitchBench(math.radians(12 * sign)), body, pilot, (5., 3.))

    try:
        parent = circuit.checkpoint()
        if args.lamina:
            delta = None
            monitors = LAMINA_RECEPTORS + LAMINA_TARGETS
            scenarios = (('positive', 1, vision), ('positive_cut', 1, CutVision(vision)))
        else:
            probes = [vision.project(make_flight(sign, vision).eyes)[1] for sign in (1, -1)]
            delta = np.abs(probes[0] - probes[1])
            most_separated = np.argsort(-delta, kind='stable')[:16]
            if np.count_nonzero(delta > 1e-10) < len(most_separated):
                raise RuntimeError('actual cockpit eyes do not separate the two pitch stimuli')
            monitors = tuple(int(value) for value in vision.body_ids[most_separated])
            scenarios = (('positive', 1, vision), ('negative', -1, vision), ('positive_cut', 1, CutVision(vision)))
        cases, arrays = {}, {}
        positive_start = None
        probe_start = len(MOTOR_BODIES)
        receptor_selection = slice(probe_start, -len(LAMINA_TARGETS) if args.lamina else None)
        for label, sign, projector in scenarios:
            circuit.restore(parent)
            flight = make_flight(sign, projector, monitors)
            if label == 'positive':
                positive_start = flight.cockpit.snapshot()
            if label == 'positive_cut' and flight.cockpit.snapshot() != positive_start:
                raise RuntimeError('visual-cut branches have different starting cockpit state')
            selected = {name: [] for name in ('spikes', 'point_voltage', 'point_synapse', 'physical')}
            samples = dict.fromkeys(('foreleg_stick_contact', 'foreleg_stick_back_contact'), 0)
            first_contact = None
            start_case = time.monotonic()

            def observe_contacts(state):
                nonlocal first_contact
                for pair in state.step_contacts:
                    if pair.name in samples and pair.count:
                        samples[pair.name] += pair.count
                        if first_contact is None:
                            first_contact = state.tick - 1

            for _ in range(args.steps):
                expected = flight.cockpit.observe().controls.pitch
                craft, cockpit = flight.advance(observe_body_step=observe_contacts)
                if craft.applied[1] != expected:
                    raise RuntimeError('pitch bench received a value outside of its physical cockpit')
                for key in ('spikes', 'point_voltage', 'point_synapse'):
                    selected[key].append(flight.pilot.last_trace[key])
                selected['physical'].append([craft.time, flight.plant.pitch_rad, craft.applied[1],
                                             cockpit.right_knee_rad, *flight.pilot.activation])
            traces = {name: np.concatenate(values, axis=0) if name != 'physical' else np.asarray(values)
                      for name, values in selected.items()}
            for name, data in traces.items():
                arrays[f'{label}_{name}'] = data
            motor_events = np.flatnonzero(traces['spikes'][:, :len(MOTOR_BODIES)].any(axis=1))
            pitch_commands = np.flatnonzero(np.abs(traces['physical'][:, 2]) > 1e-8)
            cases[label] = {'ticks': circuit.tick, 'wall_s': time.monotonic() - start_case,
                'first_motor_transition': int(motor_events[0]) if len(motor_events) else None,
                'first_stick_contact_transition': first_contact,
                'first_applied_pitch_neural_tick': (int(pitch_commands[0]) * flight.neural_ticks
                                                    if len(pitch_commands) else None),
                'motor_spikes_by_body': {
                str(body): int(traces['spikes'][:, i].sum()) for i, body in enumerate(MOTOR_BODIES)},
                'receptor_probe_spikes': int(traces['spikes'][:, receptor_selection].sum()),
                'peak_abs_physical_pitch_command': float(np.abs(traces['physical'][:, 2]).max()),
                'final_pitch_rad': flight.plant.pitch_rad, 'contact_samples': samples}
            print(label, cases[label], flush=True)

        def difference(left, right, key, selection):
            a, b = (arrays[f'{case}_{key}'][:, selection] for case in (left, right))
            return float(np.max(np.abs(a.astype(np.float64) - b)))

        angle_voltage = (None if args.lamina else
                         difference('positive', 'negative', 'point_voltage', receptor_selection))
        cut_voltage = difference('positive', 'positive_cut', 'point_voltage', receptor_selection)
        motor_spike_delta = difference('positive', 'positive_cut', 'spikes', slice(None, probe_start))
        command_delta = difference('positive', 'positive_cut', 'physical', 2)
        trace_path = args.output / 'pitch_traces.npz'
        np.savez_compressed(trace_path, **arrays)
        first = cases['positive']
        order = (first['first_motor_transition'], first['first_stick_contact_transition'],
                 first['first_applied_pitch_neural_tick'])
        linked = None not in order and order[0] <= order[1] < order[2]
        result = {'scope': 'acute_full_graph_lamina' if args.lamina else 'acute_full_graph_pitch_inference',
                  'backend': args.backend, 'apl': 'on',
                  'apl_passive_solver': ('cuda' if args.backend == 'cuda' else
                                        'native_hines' if args.apl_native_library is not None else 'python'),
                  'sparse_point_route': args.sparse_point_route,
                  'graph_sha256': GRAPH_ID, 'graph_nodes': len(body_ids), 'graph_pairs': 25587572,
                  'vision': vision.metadata(), 'vision_identity': vision.identity, 'cases': cases,
                  'monitor_body_ids_in_order': [*MOTOR_BODIES, *monitors],
                  'physical_columns': ['time_s', 'pitch_rad', 'applied_pitch', 'right_knee_rad',
                                       'extensor_activation', 'flexor_activation'],
                  'changed_visual_inputs': None if delta is None else int(np.count_nonzero(delta > 1e-10)),
                  'observed_receptor_pose_delta_mv': angle_voltage, 'observed_receptor_cut_delta_mv': cut_voltage,
                  'observed_motor_cut_spike_delta': motor_spike_delta, 'observed_cut_pitch_command_delta': command_delta,
                  'visual_bridge_discriminates': cut_voltage > 1e-8 and (args.lamina or angle_voltage > 1e-8),
                  'motor_and_command_cut_contrast': motor_spike_delta > 0 and command_delta > 1e-8,
                  'motor_contact_command_order': linked,
                  'induction': False, 'learning_tested': False, 'retention_tested': False,
                  'trace_sha256': hashlib.sha256(trace_path.read_bytes()).hexdigest(),
                  'wall_s': time.monotonic() - clock}
        if args.lamina:
            result['lamina'] = {}
            events = np.flatnonzero(arrays['positive_spikes'][:, receptor_selection].any(axis=1))
            result['first_receptor_emission_tick'] = int(events[0]) if len(events) else None
            for offset, body_id in enumerate(LAMINA_TARGETS, len(MOTOR_BODIES) + len(LAMINA_RECEPTORS)):
                g_delta = arrays['positive_point_synapse'][:, offset] - arrays['positive_cut_point_synapse'][:, offset]
                v_delta = arrays['positive_point_voltage'][:, offset] - arrays['positive_cut_point_voltage'][:, offset]
                arrivals = np.flatnonzero(np.abs(g_delta) > 1e-8)
                first = int(arrivals[0]) if len(arrivals) else None
                result['lamina'][str(body_id)] = {
                    'first_synapse_difference_tick': first,
                    'synapse_difference_at_first_tick': None if first is None else float(g_delta[first]),
                    'voltage_delta_mv_min_max': [float(v_delta.min()), float(v_delta.max())],
                    'spikes': int(arrays['positive_spikes'][:, offset].sum())}
        (args.output / 'pitch_result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n',
                                                      encoding='utf-8')
        return result
    finally:
        circuit.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'body', 'asset-manifest',
                 'receptor-table', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--backend', choices=('cpu', 'cuda'), required=True)
    parser.add_argument('--apl-native-library', type=Path,
                        help='CPU only: use the compiled fixed-current Hines library for passive APL')
    parser.add_argument('--sparse-point-route', action='store_true',
                        help='visit only active binary sources during quiet native CPU ticks')
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--lamina', action='store_true', help='observe the matched right lamina column and afferent cut')
    args = parser.parse_args()
    if args.apl_native_library is not None and args.backend != 'cpu':
        parser.error('--apl-native-library requires --backend cpu')
    if args.sparse_point_route and args.apl_native_library is None:
        parser.error('--sparse-point-route requires --apl-native-library')
    if not (2 if args.lamina else 1) <= args.steps <= 40:
        parser.error('expected a bounded acute run of 1 to 40 vehicle steps')
    result = run(args)
    return 0 if result['visual_bridge_discriminates'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
