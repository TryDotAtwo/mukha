"""Replay archived MaleCNS events through the resident left-extensor output."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import mujoco
import numpy as np

from .cockpit import Cockpit
from .embodied import EmbodiedFlight
from .plant import GRAVITY, RocketPlant
from .resident_pilot import MOTOR_BODIES, THROTTLE_EXTENSOR_BODY, ResidentPilot


BODY_IDS_SHA = "6bad3ab247ccb08f958962dd2a3da97289822bb4fe1e345a936db1c8741e05f8"
LEGACY_REPORT_SHA = "bd26788b5b8586ebd658552fb2cb4a17db72ff0262ed57e9b6d6a7eca1daad98"
MONITORED_SENSOR_BODY = 912317
STEPS, SPLIT_STEP = 20, 5


def pinned_bytes(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"archived throttle input differs: {path.name}")
    return raw


class ArchivedEvents:
    """Only substitutes the circuit advance with records from the frozen trajectory."""

    def __init__(self, events):
        self.events = events
        self.tick = 0

    def advance(self, start_tick, drive, *, induction, observe_nodes):
        if self.tick != start_tick or induction != 0 or np.any(drive):
            raise ValueError("event replay needs its recorded clock, induction off and zero drive")
        stop = start_tick + len(drive)
        columns = {node: j for j, node in enumerate(observe_nodes)}
        spikes = np.zeros((len(drive), len(columns)), dtype=np.uint8)
        for tick, node in self.events:
            if start_tick <= tick < stop and node in columns:
                spikes[tick - start_tick, columns[node]] = 1
        self.tick = stop
        return {"spikes": spikes}

    def checkpoint(self):
        return self.tick

    def restore(self, tick):
        self.tick = tick


class NullProjector:
    def project(self, _eyes):
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float64)


class MeasuredPilot(ResidentPilot):
    def advance_held(self, *args, **kwargs):
        commands = super().advance_held(*args, **kwargs)
        self.commands = commands
        return commands


def collect(flight, start, stop):
    body_history, plant_history, events = [], [], []
    for _ in range(start, stop):
        before = flight.cockpit.observe()
        body_samples = []
        craft, _ = flight.advance(observe_body_step=body_samples.append)
        if craft.applied != (before.controls.throttle, before.controls.pitch,
                             before.controls.yaw, before.controls.roll):
            raise RuntimeError("plant did not use the sampled cockpit controls")
        for command, body in zip(flight.pilot.commands, body_samples, strict=True):
            contacts = sum(item.count for item in body.step_contacts if item.name == "foreleg_throttle_contact")
            body_history.append((body.tick, command.lf_tibia_extensor, body.left_knee_rad, contacts, body.throttle_mm))
        events.extend(tuple(map(int, row)) for row in flight.pilot.last_trace["spikes"])
        plant_history.append((before.tick, craft.applied[0], craft.thrust))
    return body_history, plant_history, events


def summary(record, initial_knee, left_column):
    body, craft, events = record
    # Body rows sample qpos at the end of the step; activation and contact use the preceding interval.
    return {
        "observed_motor_event_ticks": [tick for tick, row in enumerate(events) if row[left_column]],
        "first_left_activation_tick": next((t - 1 for t, a, _, _, _ in body if a > 0), None),
        "peak_left_activation": max(a for _, a, _, _, _ in body),
        "peak_abs_left_knee_change_rad": max(abs(knee - initial_knee) for _, _, knee, _, _ in body),
        "first_contact_interval_tick": next((t - 1 for t, _, _, c, _ in body if c > 0), None),
        "first_positive_slide_sample_tick": next((t for t, _, _, _, slide in body if slide > 1e-12), None),
        "peak_slide_mm": max(slide for _, _, _, _, slide in body),
        "first_nonzero_applied_throttle_sample_tick": next((t for t, throttle, _ in craft if throttle > 0), None),
        "peak_applied_throttle": max(throttle for _, throttle, _ in craft),
        "peak_thrust_n": max(thrust for _, _, thrust in craft),
    }


def run(args):
    receipt = json.loads(pinned_bytes(args.legacy_report, LEGACY_REPORT_SHA))
    legacy = next(case for case in receipt["cases"] if case["case"] == "four_sensory_motor_connected")
    events = np.load(BytesIO(pinned_bytes(args.events, legacy["event_sha256"])), allow_pickle=False)
    body_ids = np.load(BytesIO(pinned_bytes(args.body_ids, BODY_IDS_SHA)), allow_pickle=False)
    motor_index = int(np.flatnonzero(body_ids == THROTTLE_EXTENSOR_BODY).item())
    if events.dtype != np.uint32 or events.shape != (legacy["event_count"], 2):
        raise ValueError("unexpected archived event geometry")
    motor_ticks = events[events[:, 1] == motor_index, 0].tolist()
    if motor_ticks != legacy["motor_spike_ticks"]:
        raise ValueError("archived left motor times disagree with the result")
    record = {}
    snapshots = {}
    model_identity = {}
    cases = (("connected", True, True), ("contact_off", False, True), ("decoder_off", True, False))

    def make_flight(contact, enabled):
        cockpit = Cockpit(args.body, asset_manifest=args.asset_manifest, rest_gravity_mm_s2=-1000 * GRAVITY,
                          throttle_contact=contact, right_knee_actuation=True)
        monitors = (MONITORED_SENSOR_BODY,) if enabled else (MONITORED_SENSOR_BODY, THROTTLE_EXTENSOR_BODY)
        pilot = MeasuredPilot(ArchivedEvents(events), body_ids, NullProjector(),
                              monitor_bodies=monitors, left_throttle=enabled)
        assert tuple(int(body_ids[idx]) for idx in pilot.observe) == (
            *MOTOR_BODIES, MONITORED_SENSOR_BODY, THROTTLE_EXTENSOR_BODY
        )
        return EmbodiedFlight(RocketPlant(), cockpit, pilot, (5., 3.))

    metrics = {}
    for name, contact, enabled in cases:
        flight = make_flight(contact, enabled)
        initial = flight.cockpit.observe()
        prefix = collect(flight, 0, SPLIT_STEP)
        snapshots[name] = flight.checkpoint()
        model_identity[name] = snapshots[name].body.model_identity
        suffix = collect(flight, SPLIT_STEP, STEPS)
        record[name] = [left + right for left, right in zip(prefix, suffix, strict=True)]
        metrics[name] = summary(record[name], initial.left_knee_rad, flight.pilot.observe.index(motor_index))
        if name == "connected":
            restored = make_flight(contact, enabled)
            restored.restore(snapshots[name])
            restore_matches = collect(restored, SPLIT_STEP, STEPS) == suffix

    wrong = make_flight(True, False).pilot
    try:
        wrong.restore(snapshots["connected"].pilot)
        rejected_wrong_mode = False
    except ValueError as exc:
        rejected_wrong_mode = "left-throttle" in str(exc) and wrong.circuit.tick == 0

    same_events = all(record[name][2] == record["connected"][2] for name in record)
    kinematics = metrics["connected"]
    passed = (same_events and restore_matches and rejected_wrong_mode
              and kinematics["observed_motor_event_ticks"] == motor_ticks
              and kinematics["first_left_activation_tick"] == motor_ticks[0]
              and kinematics["first_contact_interval_tick"] is not None
              and kinematics["first_positive_slide_sample_tick"] is not None
              and kinematics["peak_thrust_n"] > 0
              and all(metrics[name]["peak_applied_throttle"] == metrics[name]["peak_thrust_n"] == 0
                      for name in ("contact_off", "decoder_off")))
    return {
        "scope": "archived_spike_replay_through_resident_decoder_and_physical_cabin",
        "passed": passed, "resident_graph_live": False, "learning_tested": False,
        "mujoco_version": mujoco.__version__, "left_extensor_body_id": THROTTLE_EXTENSOR_BODY,
        "left_extensor_graph_index": motor_index, "body_ids_sha256": BODY_IDS_SHA,
        "legacy_report_sha256": LEGACY_REPORT_SHA, "legacy_events_sha256": legacy["event_sha256"],
        "legacy_motor_ticks": motor_ticks, "case_model_identity": model_identity, "branches": metrics,
        "decoder_sha256": hashlib.sha256(Path(__file__).with_name("resident_pilot.py").read_bytes()).hexdigest(),
        "diagnostic_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "equal_observed_events": same_events, "restart_matches": restore_matches,
        "restart_tick": snapshots["connected"].pilot.tick,
        "restart_left_activation": snapshots["connected"].pilot.left_extensor_activation,
        "incompatible_decoder_restore_rejected_before_mutation": rejected_wrong_mode,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("body", "asset-manifest", "body-ids", "legacy-report", "events", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = run(args)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(result, allow_nan=False, indent=2) + "\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
