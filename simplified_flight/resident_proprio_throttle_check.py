"""Compare live resident left throttle with four peripheral inputs enabled and cut."""

import argparse
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np

from .cockpit import Cockpit
from .embodied import EmbodiedFlight
from .plant import GRAVITY, RocketPlant
from .resident_pilot import THROTTLE_EXTENSOR_BODY, ResidentPilot, compact_indices
from .resident_pitch_check import CpuCircuit
from .resident_throttle_replay_check import BODY_IDS_SHA, LEGACY_REPORT_SHA, NullProjector, pinned_bytes


SOURCES = (817697, 821306, 908487, 912317)
GAIN_MV_PER_RAD = 200.
PERTURBATION_RAD = math.radians(10.)
BRANCH_STEPS = 6


class ProprioceptiveInput:
    """Add the measured start-of-tick left knee signal at the pinned input IDs."""

    def __init__(self, downstream, indices):
        self.downstream = downstream
        self.indices = np.array(indices, dtype=np.intp)
        self.value = 0.

    @property
    def tick(self):
        return self.downstream.tick

    def advance(self, tick, drive, *, induction, observe_nodes):
        if induction != 0 or drive.shape[0] != 1:
            raise ValueError("proprioceptive probe requires one physical step and induction off")
        drive[0, self.indices] += self.value
        return self.downstream.advance(tick, drive, induction=induction, observe_nodes=observe_nodes)

    def checkpoint(self):
        return self.downstream.checkpoint()

    def restore(self, state):
        self.downstream.restore(state)


class KneeObservationPilot:
    """Use EmbodiedFlight's per-tick observation and the actual resident decoder."""

    def __init__(self, circuit, ids, reference_rad):
        self.input = ProprioceptiveInput(circuit, compact_indices(ids, SOURCES))
        self.resident = ResidentPilot(self.input, ids, NullProjector(), monitor_bodies=SOURCES, left_throttle=True)
        self.reference_rad = reference_rad
        self.enabled = False
        self.history = []
        self.observed = np.array(self.resident.observe)
        self.columns = [int(np.flatnonzero(self.observed == index).item())
                        for index in compact_indices(ids, (*SOURCES, THROTTLE_EXTENSOR_BODY))]

    def advance(self, tick, observation, *, induction):
        knee = observation.left_knee_rad
        drive = GAIN_MV_PER_RAD * max(0., knee - self.reference_rad) if self.enabled else 0.
        self.input.value = drive
        (command,) = self.resident.advance_held(tick, observation.eyes, observation.temperature_c, 1,
                                                induction=induction)
        trace = self.resident.last_trace
        self.history.append((knee, drive, command.lf_tibia_extensor,
                             trace["spikes"][0, self.columns].copy(),
                             trace["point_voltage"][0, self.columns].copy(),
                             trace["point_synapse"][0, self.columns].copy()))
        return command

    def checkpoint(self):
        return self.resident.checkpoint()

    def restore(self, state):
        self.resident.restore(state)
        self.history.clear()


def perturbed_body(source, manifest, *, throttle_contact=False, left_knee_return_offset_rad=0.,
                   throttle_return_stiffness=0.5, right_pitch_controls=False,
                   stick_gap_mm=.01, pitch_fork_offset_mm=0.):
    body = Cockpit(source, asset_manifest=manifest, rest_gravity_mm_s2=-1000 * GRAVITY, right_knee_actuation=True,
                   throttle_contact=throttle_contact, left_knee_return_offset_rad=left_knee_return_offset_rad,
                   throttle_return_stiffness=throttle_return_stiffness,
                   right_knee_passive_centering=right_pitch_controls, right_knee_sensing=right_pitch_controls,
                   neck_reference_support=right_pitch_controls, pitch_contact_force_sensing=right_pitch_controls,
                   stick_gap_mm=stick_gap_mm, pitch_fork_offset_mm=pitch_fork_offset_mm)
    initial = body.observe()
    joint = mujoco.mj_name2id(body.model, mujoco.mjtObj.mjOBJ_JOINT, "joint_LFTibia_pitch")
    if joint < 0:
        raise ValueError("source left tibia joint missing")
    position = initial.left_knee_rad + PERTURBATION_RAD
    low, high = body.model.jnt_range[joint]
    if not low < position < high:
        raise ValueError("source perturbation exceeds cockpit joint range")
    # One named diagnostic initial-condition intervention before clock zero.
    body._data.qpos[body.model.jnt_qposadr[joint]] = position
    mujoco.mj_forward(body.model, body._data)
    return body, initial.left_knee_rad


def first(mask, offset=0):
    hits = np.flatnonzero(mask)
    return None if len(hits) == 0 else int(hits[0]) + offset


def collect(flight, steps):
    physical, applied = [], []

    def observe(body):
        contacts = sum(pair.count for pair in body.step_contacts if pair.name == "foreleg_throttle_contact")
        physical.append((contacts, body.throttle_mm, body.left_knee_rad))

    for _ in range(steps):
        start = flight.cockpit.observe()
        craft, _ = flight.advance(observe_body_step=observe)
        if craft.applied[0] != start.controls.throttle:
            raise RuntimeError("live throttle bypassed the measured cockpit control")
        applied.append((start.tick, craft.applied[0], craft.thrust))
    knee, drive, activation, spikes, voltage, synapse = (np.array(values) for values in zip(*flight.pilot.history))
    contacts, slide, next_angle = np.asarray(physical).T
    if not np.array_equal(knee[1:], next_angle[:-1]):
        raise RuntimeError("proprioception did not sample the preceding physical state")
    return {
        "knee": knee, "drive": drive, "spikes": spikes, "voltage": voltage, "synapse": synapse,
        "activation": activation, "contacts": contacts, "slide": slide, "next_angle": next_angle,
        "plant": np.array(applied),
    }


def summary(trace):
    return {
        "source_spikes": trace["spikes"][:, :len(SOURCES)].sum(axis=0).tolist(),
        "first_source_spike_tick": first(trace["spikes"][:, :len(SOURCES)].any(axis=1)),
        "motor_ticks": np.flatnonzero(trace["spikes"][:, -1]).tolist(),
        "motor_voltage_mv_min_max": [float(trace["voltage"][:, -1].min()), float(trace["voltage"][:, -1].max())],
        "motor_synapse_min_max": [float(trace["synapse"][:, -1].min()), float(trace["synapse"][:, -1].max())],
        "initial_drive_mv_per_afferent": float(trace["drive"][0]),
        "peak_drive_mv_per_afferent": float(trace["drive"].max()),
        "first_left_activation_tick": first(trace["activation"] > 0),
        "first_contact_interval_tick": first(trace["contacts"] > 0),
        "first_positive_slide_sample_tick": first(trace["slide"] > 1e-12, 1),
        "peak_slide_mm": float(trace["slide"].max()),
        "first_throttle_sample_tick": next((int(tick) for tick, throttle, _ in trace["plant"] if throttle > 0), None),
        "peak_applied_throttle": float(trace["plant"][:, 1].max()),
        "peak_thrust_n": float(trace["plant"][:, 2].max()),
    }


class PeripheralInputFixture:
    """Preflight clock and exact target columns without replacing a live-run result."""

    tick = 0

    def __init__(self, ids):
        self.indices = np.array(compact_indices(ids, SOURCES))
        self.tick = 0

    def checkpoint(self):
        return self.tick

    def restore(self, state):
        self.tick = state

    def advance(self, tick, drive, *, induction, observe_nodes):
        if tick != self.tick or induction != 0 or np.count_nonzero(drive) != np.count_nonzero(drive[0, self.indices]):
            raise ValueError("peripheral-only input missed the selected tick or input columns")
        values = drive[0, self.indices]
        if not np.all(values == values[0]):
            raise ValueError("source afferents got unequal drive")
        self.tick += 1
        shape = (1, len(observe_nodes))
        return {"spikes": np.zeros(shape, dtype=np.uint8), "point_voltage": np.full(shape, -52.),
                "point_synapse": np.zeros(shape)}


def run(args):
    source = json.loads(pinned_bytes(args.legacy_report, LEGACY_REPORT_SHA))
    if (source["central_direct_drive"] is not False or tuple(source["sensor_body_ids"]) != SOURCES
            or source["sensor_gain_mv_per_rad_each"] != GAIN_MV_PER_RAD
            or math.radians(source["initial_perturbation_deg"]) != PERTURBATION_RAD):
        raise ValueError("legacy proprioceptive input settings disagree")
    clock = time.monotonic()
    if args.preflight:
        ids = np.load(BytesIO(pinned_bytes(args.graph_dir / "body_ids.npy", BODY_IDS_SHA)), allow_pickle=False)
        circuit = PeripheralInputFixture(ids)
    else:
        from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph
        ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
        ids = ctx["ids"]
        circuit = CpuCircuit(ctx, args.boundary_dir)
        del ctx
    body, reference = perturbed_body(args.body, args.asset_manifest)
    pilot = KneeObservationPilot(circuit, ids, reference)
    flight = EmbodiedFlight(RocketPlant(), body, pilot, (5., 3.))
    if args.preflight:
        start = flight.checkpoint()
        cut = collect(flight, 1)
        flight.restore(start)
        pilot.enabled = True
        measured = collect(flight, 1)
        if (not np.isclose(measured["drive"][0], GAIN_MV_PER_RAD * PERTURBATION_RAD, atol=1e-12, rtol=0.)
                or np.any(cut["drive"]) or not np.array_equal(measured["knee"], cut["knee"])):
            raise RuntimeError("physical initial perturbation or cut from the common checkpoint differs")
        return {"scope": "physical_input_preflight_with_stub_circuit", "resident_graph_live": False,
                "first_drive_mv_each": float(measured["drive"][0]), "actual_knee_reference_rad": reference,
                "first_knee_angle_rad": float(measured["knee"][0]), "tick_count": circuit.tick,
                "motor_neuron": THROTTLE_EXTENSOR_BODY, "afferents": SOURCES, "wall_s": time.monotonic() - clock}

    try:
        start = flight.checkpoint()
        branches = {}
        for name, enabled in (("cut", False), ("active", True)):
            flight.restore(start)
            pilot.enabled = enabled
            branches[name] = collect(flight, BRANCH_STEPS)
        active, cut = branches["active"], branches["cut"]
        metrics = {name: summary(trace) for name, trace in branches.items()}
        first_afferent = first((active["spikes"][:, :-1] != cut["spikes"][:, :-1]).any(axis=1))
        first_motor = first(active["spikes"][:, -1] != cut["spikes"][:, -1])
        chain = (first_afferent, first_motor,
                 first(active["activation"] != cut["activation"]), first(active["contacts"] != cut["contacts"]),
                 first(abs(active["slide"] - cut["slide"]) > 1e-12, 1))
        first_output = next((int(tick) for (tick, a, _), (_, c, _) in zip(active["plant"], cut["plant"])
                             if abs(a - c) > 1e-12), None)
        phases = (*chain, first_output)
        endogenous_throttle = (all(tick is not None for tick in phases)
                               and tuple(sorted(phases)) == phases
                               and bool(active["spikes"][first_motor, -1])
                               and metrics["active"]["peak_applied_throttle"] >
                               metrics["cut"]["peak_applied_throttle"])
        return {
            "scope": "same_checkpoint_peripheral_left_knee_full_graph", "resident_graph_live": True,
            "backend": "cpu", "visual_neural_input": "zero_in_both_branches",
            "endogenous_throttle_contrast": bool(endogenous_throttle), "graph_sha256": GRAPH_ID,
            "apl": "on", "learning_tested": False, "induction": False, "legacy_report_sha256": LEGACY_REPORT_SHA,
            "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "model_identity": start.body.model_identity, "afferents": SOURCES, "motor_neuron": THROTTLE_EXTENSOR_BODY,
            "body_reference_rad": reference, "perturbation_rad": PERTURBATION_RAD, "gain_mv_per_rad": GAIN_MV_PER_RAD,
            "ticks_per_branch": len(active["drive"]), "metrics": metrics,
            "first_motor_voltage_difference_tick": first(abs(active["voltage"][:, -1] - cut["voltage"][:, -1]) > 1e-9),
            "first_motor_synapse_difference_tick": first(abs(active["synapse"][:, -1] - cut["synapse"][:, -1]) > 1e-9),
            "first_contrast_source_spike_motor_spike_activation_contact_slide": chain,
            "first_throttle_sample_difference_tick": first_output, "wall_s": time.monotonic() - clock,
        }
    finally:
        circuit.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("body", "asset-manifest", "graph-dir", "legacy-report", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("pairs", "library-dir", "boundary-dir"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not args.preflight:
        if args.pairs is None or args.library_dir is None or args.boundary_dir is None:
            parser.error("live CPU run requires --pairs, --library-dir and --boundary-dir")
        for name in ("apl_full_graph_cutover_mapping.npz", "apl_10540.swc", "apl_10977.swc"):
            if not (args.boundary_dir / name).is_file():
                parser.error(f"pinned APL input unavailable: {args.boundary_dir / name}")
    result = run(args)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
