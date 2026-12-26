"""Acute physical-panel transmission through two graded pairs on full MaleCNS."""

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .cockpit import Cockpit
from .embodied import EmbodiedFlight
from .lamina_ort import LaminaOrt, OrtCheckpoint
from .plant import GRAVITY
from .r8_panel_vision import R8_BODIES, R8PanelVision
from .resident_pilot import MOTOR_BODIES, ResidentPilot
from .resident_pitch_check import CpuCircuit
from .side_attitude_panel_check import HeldAngle


MI15_BODIES = (126639, 122042)
METU_BODIES = (71867, 67136)
EDGES = (16933450, 16686627)
COUNTS = (17, 32)
# Fixed engineering parameters for the first causal check. The source
# observations leave these magnitudes and timings uncalibrated.
GRADED_PARAMETERS = dict(release_tau_ms=2., receptor_tau_ms=5., rise_mv=2.,
                         max_rate_per_contact_ms=.0001, chloride_mv=0.)


@dataclass(frozen=True, slots=True)
class R8Snapshot:
    point: dict
    graded: OrtCheckpoint
    projector_identity: str
    enabled: bool


class ResidentR8Circuit(CpuCircuit):
    """Replace exactly the named R8y→Mi15 pairs in the full CPU reference."""

    def __init__(self, ctx, boundary_dir, projector):
        edges = np.asarray(EDGES, dtype=np.intp)
        pre = ctx['col'][edges]
        post = np.searchsorted(ctx['row'][1:], edges, side='right')
        count = ctx['counts'][edges]
        weights = ctx['weight']
        ordinary = weights[edges]
        if (not np.array_equal(ctx['ids'][pre], R8_BODIES)
                or not np.array_equal(ctx['ids'][post], MI15_BODIES)
                or not np.array_equal(count, COUNTS)
                or not np.array_equal(ordinary, count * .02)
                or np.isin(edges, ctx['pairs']['edge_ids']).any()
                or not np.array_equal(np.sort(pre), projector.indices)):
            raise ValueError('the exact R8, Mi15 or ownership pins differ')
        weights[edges] = 0.
        try:
            super().__init__(ctx, boundary_dir, point_callback=self._grade)
        finally:
            weights[edges] = ordinary
        ref = self.reference
        if np.any(ref.cutover.matrix.data[edges] != 0.) or np.isin(edges, ref.boundary.edge_id).any():
            raise RuntimeError('another graph owner still controls a graded R8 pair')
        self.graded = LaminaOrt(pre, post, count, dt_ms=ref.dt, delay_ticks=ref.delay,
                                 baseline_pre_mv=ref.rest, release_midpoint_mv=ref.rest,
                                 **GRADED_PARAMETERS)
        self._tonic = self.graded.baseline_delta_mv(np.full(len(post), ref.rest))
        self._projector_identity = projector.identity
        self._enabled = True
        self._valid = True

    def _grade(self, tick, voltage, allowed):
        circuit = self.graded
        target = circuit.target_indices
        step = circuit.advance(tick, voltage[circuit.source_indices], voltage[target])
        if self._enabled:
            active = allowed[target]
            voltage[target[active]] += (step - self._tonic)[active]

    def _require_valid(self):
        if not self._valid or self.graded.tick != self.tick:
            raise RuntimeError('restore the complete point and graded R8 checkpoint')

    def cut(self):
        self._require_valid()
        self._enabled = False

    def advance(self, start_tick, point_inputs, *, induction, observe_nodes):
        self._require_valid()
        if type(start_tick) is not int or start_tick != self.tick:
            raise ValueError('R8 pilot start tick differs')
        self._valid = False
        trace = super().advance(start_tick, point_inputs, induction=induction, observe_nodes=observe_nodes)
        self._valid = self.tick == self.graded.tick == start_tick + len(point_inputs)
        self._require_valid()
        return trace

    def checkpoint(self):
        self._require_valid()
        return R8Snapshot(super().checkpoint(), self.graded.checkpoint(), self._projector_identity, self._enabled)

    def restore(self, state):
        if (not isinstance(state, R8Snapshot) or state.projector_identity != self._projector_identity
                or type(state.enabled) is not bool or not isinstance(state.graded, OrtCheckpoint)
                or state.graded.config_sha256 != self.graded.config_sha256
                or state.point['point']['tick'] != state.graded.tick):
            raise ValueError('R8 checkpoint configuration or clock differs')
        self._valid = False
        super().restore(state.point)
        self.graded.restore(state.graded)
        self._enabled = state.enabled
        self._valid = True


def first_difference(matrix):
    hits = [np.flatnonzero(np.abs(delta) > 1e-12) for delta in matrix.T]
    return [int(ticks[0]) if len(ticks) else None for ticks in hits]


def run(args):
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    target = (5., 3.)
    def create_flight(angle, pilot):
        body = Cockpit(args.body, asset_manifest=args.asset_manifest, right_knee_actuation=True,
                        neck_reference_support=True, rest_gravity_mm_s2=-1000 * GRAVITY)
        return EmbodiedFlight(HeldAngle(math.radians(angle)), body, pilot, target, side_attitude_panel=True)

    base = create_flight(0, None).eyes
    vision = R8PanelVision(args.graph_dir / 'body_ids.npy', args.registration, base)
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    circuit = ResidentR8Circuit(ctx, args.boundary_dir, vision)
    ids = ctx['ids']
    del ctx
    parent = circuit.checkpoint()
    monitor = (*R8_BODIES, *MI15_BODIES, *METU_BODIES)

    def advance(flight):
        expected = flight.cockpit.observe().controls.pitch
        craft, body = flight.advance(induction=False)
        if craft.applied[1] != expected or circuit.tick != body.tick:
            raise AssertionError('the neural, physical control or vehicle clocks differ')
        return flight.pilot.last_trace

    traces, exposure, terminal = {}, {}, {}
    restart_exact = False
    for name, angle in (('positive', 18), ('negative', -18), ('positive_cut', 18), ('neutral', 0)):
        print(f'Running {name}', flush=True)
        circuit.restore(parent)
        pilot = ResidentPilot(circuit, ids, vision, monitor_bodies=monitor)
        flight = create_flight(angle, pilot)
        if flight.neural_ticks <= circuit.reference.delay:
            raise AssertionError('need the first synaptic arrival within the vehicle step')
        if name == 'positive_cut':
            circuit.cut()
        exposure[name] = {'right_rgb_sha256': hashlib.sha256(flight.eyes.right_rgb).hexdigest(),
                          'drive_in_graph_order_mv_per_tick': vision.project(flight.eyes)[1].tolist()}
        traces[name] = advance(flight)
        terminal[name] = flight.cockpit.observe().controls.pitch
        if name == 'positive':
            midpoint = flight.checkpoint()
            if not np.any(midpoint.pilot.circuit.graded.history != .5):
                raise AssertionError('restart fixture lacks any pending graded samples')
            continued = advance(flight)
            flight.restore(midpoint)
            restarted = advance(flight)
            restart_exact = all(continued[k].tobytes() == restarted[k].tobytes() for k in continued)

    n = len(MOTOR_BODIES)
    voltage = {name: trace['point_voltage'][:, n:] for name, trace in traces.items()}
    neutral = voltage['neutral']
    positive = voltage['positive'] - neutral
    negative = voltage['negative'] - neutral
    contact_contrast = voltage['positive'][:, 2:4] - voltage['positive_cut'][:, 2:4]
    latency = first_difference(contact_contrast)
    peaks = {name: (values.min(axis=0).tolist(), values.max(axis=0).tolist())
             for name, values in (('positive', positive), ('negative', negative))}
    same_source = voltage['positive'][:, :2].tobytes() == voltage['positive_cut'][:, :2].tobytes()
    motor_spikes = {name: int(trace['spikes'][:, :n].sum()) for name, trace in traces.items()}
    receptor_spikes = {name: trace['spikes'][:, n:n+2].sum(axis=0).tolist() for name, trace in traces.items()}
    relay_spikes = {name: trace['spikes'][:, n+2:].sum(axis=0).tolist() for name, trace in traces.items()}
    checks = {'restart_exact': restart_exact, 'same_positive_exposure': exposure['positive'] == exposure['positive_cut'],
              'same_r8_under_edge_cut': same_source, 'arrival_phase': latency == [circuit.reference.delay] * 2,
              'positive_signs': bool(np.all(positive[-1, 2:4] * [1, -1] > 1e-6)),
              'negative_signs': bool(np.all(negative[-1, 2:4] * [-1, 1] > 1e-6)),
              'cut_matches_neutral': np.array_equal(voltage['positive_cut'][:, 2:4], neutral[:, 2:4])}

    args.output.mkdir(parents=True)
    trace_path = args.output / 'traces.npz'
    np.savez_compressed(trace_path, **{f'{name}_{field}': data for name, trace in traces.items()
                                     for field, data in trace.items()})
    result = {'scope': 'live full CPU MaleCNS, acute visual contrast under held physical pitch',
              'graph_sha256': GRAPH_ID, 'apl': True, 'induction': False,
              'engineering_pass': all(checks.values()), 'checks': checks,
              'replacement_edges': list(zip(R8_BODIES, MI15_BODIES, EDGES, COUNTS)),
              'projector': vision.metadata(), 'graded': GRADED_PARAMETERS,
              'graded_config_sha256': circuit.graded.config_sha256, 'exposures': exposure,
              'monitor_body_ids_in_order': (*MOTOR_BODIES, *monitor),
              'ticks_per_arm': len(voltage['positive']), 'first_mi15_causal_tick': latency,
              'min_max_delta_vs_neutral_mv': peaks, 'r8_unchanged_under_edge_cut': same_source,
              'r8_spikes': receptor_spikes, 'mi15_and_metu_spikes': relay_spikes,
              'motor_spikes': motor_spikes, 'terminal_physical_pitch_commands': terminal,
              'restart_with_occupied_graded_queue_bitwise': restart_exact,
              'trace_sha256': hashlib.sha256(trace_path.read_bytes()).hexdigest()}
    (args.output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'body', 'asset-manifest', 'registration', 'output'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    result = run(parser.parse_args())
    print(json.dumps(result, allow_nan=False))
    raise SystemExit(0 if result['engineering_pass'] else 1)
