"""Probe physical right-knee sensing on the unchanged full MaleCNS CPU profile."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from .cockpit import Cockpit, DT_S
from .embodied import EmbodiedFlight
from .flight_vision import FlightVision
from .pitch_bench import PitchBench
from .plant import GRAVITY
from .resident_pilot import MOTOR_BODIES, RIGHT_KNEE_AFFERENT_BODY, ResidentPilot, RightKneeInput, compact_indices
from .resident_pitch_check import CpuCircuit
from .resident_thermal_probe_check import HeldView, NEURAL_FIELDS, _first


SNP = RIGHT_KNEE_AFFERENT_BODY
RELAYS = (800549, 801355, 802990, 804082, 903573, 902619, 904589)
ACCESSORY = (817509, 837745, 1050091581, 1050126678, 1050156705, 1050268065)
MONITORS = (SNP, *RELAYS, *ACCESSORY)
READOUTS = (*MOTOR_BODIES, *MONITORS)
DIRECT_TARGETS = ((800549, 7, 22464672), (810098, 2, 24258972))
TICKS, RAMP_START, RAMP_TICKS = 200, 50, 64
Q_DELTA, GAIN, PULSE_MV = .04, 2., 8.
TOL = 1e-10


class PrescribedKnee(Cockpit):
    """Diagnostic q/qdot constraint with the exact lever contact pairs cut."""

    def __init__(self, source, manifest):
        super().__init__(source, asset_manifest=manifest, stick_contact=False, right_knee_actuation=True,
                         right_knee_sensing=True, neck_reference_support=True,
                         rest_gravity_mm_s2=-1000 * GRAVITY)
        joint = self.model.joint("joint_RFTibia_pitch").id
        self.q_index = int(self.model.jnt_qposadr[joint])
        self.v_index = int(self.model.jnt_dofadr[joint])
        self.q_initial = float(self._data.qpos[self.q_index])
        lo, hi = self.model.jnt_range[joint]
        if not self.model.jnt_limited[joint] or not lo < self.q_initial < self.q_initial + Q_DELTA < hi:
            raise ValueError("the prescribed right-knee ramp does not fit inside the physical joint limits")
        self.moving = False

    def prescribe(self, moving):
        self.moving = moving
        self._place()

    def _place(self):
        elapsed = self._tick - RAMP_START
        fraction = min(1., max(0., elapsed / RAMP_TICKS))
        self._data.qpos[self.q_index] = self.q_initial + (Q_DELTA * fraction if self.moving else 0.)
        during_ramp = self.moving and 0 <= elapsed < RAMP_TICKS
        self._data.qvel[self.v_index] = Q_DELTA / (DT_S * RAMP_TICKS) if during_ramp else 0.

    def step(self, motors, effective_gravity_mm_s2=0.):
        super().step(motors, effective_gravity_mm_s2)
        self._place()
        state = self.observe()
        if any(pair.count for pair in (*state.contacts, *state.step_contacts) if 'stick' in pair.name):
            raise RuntimeError("the imposed right-knee stimulus encountered a lever contact")
        return state


class SingleAfferentPulse:
    """Carry the prior +8 mV diagnostic pulse through the existing sparse input API."""

    def __init__(self, index):
        self.indices = np.asarray([index], dtype=np.intp)
        self.tick = None

    def project(self, tick, temperature_c, ticks):
        if temperature_c != 25. or ticks != 1:
            raise ValueError("right-knee assay needs its fixed temperature and per-tick observations")
        return self.indices, np.asarray([PULSE_MV if tick == self.tick else 0.])

    def checkpoint(self):
        return self.tick

    def restore(self, tick):
        self.tick = tick


class ObservedCircuit(CpuCircuit):
    def __init__(self, ctx, boundary_dir, sensor_index):
        super().__init__(ctx, boundary_dir)
        self.sensor_index = sensor_index
        self.sensor_drive = None

    def advance(self, start_tick, point_inputs, *, induction, observe_nodes):
        if induction or point_inputs.shape[0] != 1:
            raise ValueError("expected one inference tick")
        self.sensor_drive = float(point_inputs[0, self.sensor_index])
        return super().advance(start_tick, point_inputs, induction=induction, observe_nodes=observe_nodes)


class RecordedPilot(ResidentPilot):
    def advance(self, tick, observation, *, induction):
        motor = super().advance(tick, observation, induction=induction)
        for name in NEURAL_FIELDS:
            self.rows[name].append(self.last_trace[name][0].copy())
        self.rows["sensor"].append((tick, observation.right_knee_rad, observation.right_knee_opening_rad,
                                    self.circuit.sensor_drive, *self.activation))
        return motor


def _check_edges(ctx):
    for body, count, edge in DIRECT_TARGETS:
        post = np.searchsorted(ctx['row'][1:], edge, side='right')
        if (ctx['ids'][post] != body or ctx['ids'][ctx['col'][edge]] != SNP or
                ctx['counts'][edge] != count or ctx['weight'][edge] != .02 * count or
                edge in ctx['pairs']['edge_ids']):
            raise ValueError(f"unexpected pinned SNpp51 diagnostic edge {edge}")


def _effects(baseline, branch, start):
    spike = branch["spikes"] != baseline["spikes"]
    voltage = branch["point_voltage"] - baseline["point_voltage"]
    trace = branch["point_synapse"] - baseline["point_synapse"]
    return {str(body): {"baseline_spikes": int(baseline["spikes"][:, i].sum()),
                        "branch_spikes": int(branch["spikes"][:, i].sum()),
                        "first_spike_difference_tick": _first(spike[:, i], start),
                        "first_voltage_difference_tick": _first(np.abs(voltage[:, i]) > TOL, start),
                        "first_synapse_difference_tick": _first(np.abs(trace[:, i]) > TOL, start),
                        "voltage_difference_mv": [float(voltage[:, i].min()), float(voltage[:, i].max())]}
            for i, body in enumerate(READOUTS)}


def _validate(branches, start, q_initial, opening_initial, delay, synapse_gain):
    sham, cut, angle, pulse = (branches[name] for name in ("sham", "moving_cut", "moving_angle", "pulse"))
    for branch in branches.values():
        if (not np.array_equal(branch["sensor"][:, 0], np.arange(start, start + TICKS)) or
                any(branch[field].shape != (TICKS, len(READOUTS)) for field in NEURAL_FIELDS) or
                any(not np.isfinite(array).all() for array in branch.values())):
            raise AssertionError("wrong absolute clock, missing neural samples or nonfinite output")
        if (sham["spikes"][:RAMP_START].tobytes() != branch["spikes"][:RAMP_START].tobytes() or
                any(not np.allclose(sham[field][:RAMP_START], branch[field][:RAMP_START], rtol=0., atol=TOL)
                    for field in ("point_voltage", "point_synapse", "sensor"))):
            raise AssertionError("the branches differ before intervention")
    stationary = np.full(TICKS, q_initial)
    ramp = q_initial + Q_DELTA * np.clip((np.arange(TICKS) - RAMP_START) / RAMP_TICKS, 0., 1.)
    for branch, expected in ((sham, stationary), (cut, ramp), (angle, ramp), (pulse, stationary)):
        if not np.array_equal(branch["sensor"][:, 1], expected):
            raise AssertionError("the policy did not see the prescribed start-of-tick knee position")
    if not np.allclose(cut["sensor"][:, 2], angle["sensor"][:, 2], rtol=0., atol=1e-12):
        raise AssertionError("the moving arms saw different physical opening trajectories")
    if (sham["spikes"].tobytes() != cut["spikes"].tobytes() or
            any(not np.allclose(sham[field], cut[field], atol=TOL, rtol=0.)
                for field in ("point_voltage", "point_synapse"))):
        raise AssertionError("physical motion leaked into the circuit with the angle gain cut")
    expected = GAIN * np.maximum(0., angle["sensor"][:, 2] - opening_initial)
    if not np.array_equal(angle["sensor"][:, 3], expected):
        raise AssertionError("wrong effective SNpp51 angle drive")
    assert expected[RAMP_START + RAMP_TICKS] > 0., "the ramp failed to increase physical opening"
    # Recomputed landmark coordinates can vary by roundoff during body motion
    # even at a fixed joint. A stationary gain-2 arm must remain at this floor.
    quiet = GAIN * np.maximum(0., sham["sensor"][:, 2] - opening_initial)
    if (not np.array_equal(sham["sensor"][:, 3], quiet) or np.any(quiet > 1e-12) or
            np.any(cut["sensor"][:, 3])):
        raise AssertionError("nonzero cut or resolved stationary-sham drive")
    pulse_drive = np.zeros(TICKS)
    pulse_drive[RAMP_START] = PULSE_MV
    pulse_angle_drive = GAIN * np.maximum(0., pulse["sensor"][:, 2] - opening_initial)
    if (np.any(pulse_angle_drive > 1e-12) or
            not np.array_equal(pulse["sensor"][:, 3], pulse_drive + pulse_angle_drive)):
        raise AssertionError("the direct afferent pulse was not isolated")
    emit, arrival = RAMP_START + 1, RAMP_START + 1 + delay
    snpp = READOUTS.index(SNP)
    if _first(pulse["spikes"][:, snpp] != sham["spikes"][:, snpp], 0) != emit or not pulse["spikes"][emit, snpp]:
        raise AssertionError("the positive control did not emit the expected additional SNpp51 spike")
    positive = {}
    for body, count, _ in DIRECT_TARGETS:
        i = READOUTS.index(body)
        syn = pulse["point_synapse"][:, i] - sham["point_synapse"][:, i]
        voltage = pulse["point_voltage"][:, i] - sham["point_voltage"][:, i]
        if (_first(np.abs(syn) > TOL, 0) != arrival or _first(np.abs(voltage) > TOL, 0) != arrival + 1 or
                not np.isclose(syn[arrival], .02 * count, atol=TOL, rtol=0.) or
                not np.isclose(voltage[arrival + 1], synapse_gain * .02 * count, atol=TOL, rtol=0.)):
            raise AssertionError(f"incorrect first response to the direct SNpp51 control at body {body}")
        positive[str(body)] = {"trace_delta": float(syn[arrival]), "voltage_delta_mv": float(voltage[arrival + 1])}
    return {"emit_tick": start + emit, "arrival_tick": start + arrival, "voltage_tick": start + arrival + 1,
            "targets": positive}


def run(args):
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    trace_path = args.output / 'right_afferent_traces.npz'
    body = PrescribedKnee(args.body, args.asset_manifest)
    body.prescribe(False)
    opening = body.observe().right_knee_opening_rad
    profiles = {gain: RightKneeInput(opening, gain) for gain in (0., GAIN)}
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / 'body_ids.npy')
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    ids = ctx['ids']
    graph_shape = len(ids), len(ctx['col'])
    _check_edges(ctx)
    sensor_index, = compact_indices(ids, (SNP,))
    circuit = ObservedCircuit(ctx, args.boundary_dir, sensor_index)
    del ctx
    peripheral = SingleAfferentPulse(sensor_index)
    pilots = {gain: RecordedPilot(circuit, ids, vision, thermal=peripheral, monitor_bodies=MONITORS,
                                  right_knee=profile) for gain, profile in profiles.items()}
    flight = EmbodiedFlight(PitchBench(0.), body, pilots[GAIN], (5., 3.))
    held = HeldView(vision, flight.eyes)
    if sensor_index in held.projection[0] or TICKS % flight.neural_ticks:
        raise ValueError("held eye drive or mismatched clocks would confound the SNpp51 input")
    for pilot in pilots.values():
        pilot.projector = held
    parent = flight.checkpoint()
    start = parent.pilot.tick
    rows = {}
    try:
        for name, moving, gain, direct in (('sham', False, GAIN, False), ('moving_cut', True, 0., False),
                                          ('moving_angle', True, GAIN, False), ('pulse', False, GAIN, True)):
            print(f'Acquiring {name} from tick {start}', flush=True)
            flight.pilot = pilots[gain]
            # Vary only the explicitly selected sensor profile binding. All
            # physical, neural and peripheral initial state is the common parent.
            flight.restore(replace(parent, pilot=replace(parent.pilot, right_knee=profiles[gain])))
            body.prescribe(moving)
            peripheral.tick = start + RAMP_START if direct else None
            flight.pilot.rows = rows[name] = {field: [] for field in (*NEURAL_FIELDS, 'sensor', 'applied')}
            for _ in range(TICKS // flight.neural_ticks):
                state = body.observe()
                c = state.controls
                craft, _ = flight.advance(temperature_c=25., induction=False)
                if craft.applied != (c.throttle, c.pitch, c.yaw, c.roll):
                    raise AssertionError("applied control differs from the pre-step physical cockpit")
                flight.pilot.rows['applied'].append((state.tick, *craft.applied))
    finally:
        traces = {name: {key: np.asarray(value) for key, value in branch.items()} for name, branch in rows.items()}
        np.savez_compressed(trace_path, **{f'{name}_{key}': values for name, branch in traces.items()
                                          for key, values in branch.items()})
        circuit.close()
    positive = _validate(traces, start, body.q_initial, opening, circuit.reference.delay, circuit.reference.c)
    effects = _effects(traces['moving_cut'], traces['moving_angle'], start)
    result = dict(scope="diagnostic imposed-opening full MaleCNS point/APL CPU response, inference only",
                  graph_sha256=GRAPH_ID, graph_nodes=graph_shape[0], graph_pairs=graph_shape[1],
                  apl=True, induction=False, held_actual_view=True, stick_contact=False,
                  cockpit_model_sha256=body.model_identity, temperature_c=25., dt_s=DT_S,
                  start_tick=start, ticks_per_branch=TICKS, ramp_starts_tick=start + RAMP_START,
                  ramp_ticks=RAMP_TICKS, q_initial_rad=body.q_initial, q_delta_rad=Q_DELTA,
                  reference_opening_rad=opening, gain_mv_per_rad=GAIN, pulse_mv=PULSE_MV,
                  readouts=READOUTS, accessory_annotation_candidates=ACCESSORY,
                  sensor_columns=('absolute_tick', 'right_knee_q_rad', 'right_interior_opening_rad',
                                  'measured_snpp51_drive_mv', 'extensor_activation', 'flexor_activation'),
                  applied_columns=('cockpit_tick', 'throttle', 'pitch', 'yaw', 'roll'),
                  motion_precedes_sensing=True, same_moving_opening=True, cut_matches_sham=True,
                  neural_comparison_atol=TOL, moving_opening_comparison_atol_rad=1e-12,
                  peak_angle_drive_mv=float(traces['moving_angle']['sensor'][:, 3].max()),
                  angle_vs_cut=effects, pulse_positive=positive,
                  trace_sha256=sha256(trace_path.read_bytes()).hexdigest(), wall_s=time.monotonic() - started)
    encoded = json.dumps(result, indent=2, allow_nan=False) + '\n'
    (args.output / 'right_afferent_result.json').write_text(encoded, encoding='utf-8')
    print(json.dumps({key: result[key] for key in ('peak_angle_drive_mv', 'pulse_positive', 'wall_s')}),
          flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('graph-dir', 'pairs', 'boundary-dir', 'library-dir', 'body', 'asset-manifest',
                   'receptor-table', 'output'):
        parser.add_argument(f'--{option}', required=True, type=Path)
    run(parser.parse_args())
