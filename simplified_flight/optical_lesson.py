"""Run a frozen v2 tilt lesson through an embodied optical pilot.

Pass each case's training/probe snapshots and a factory that constructs a
compatible fresh flight from a snapshot's configuration and neural_start_tick.
Calls are serial and the factory may reuse one idle resident circuit. Supply a
deterministic heat_phase for the current stateless thermal bridge. The case
snapshots and verified runtime inputs are supplied by the experiment launcher.
"""

import json
import math
from pathlib import Path

from .learning_gate import (
    DELAY_NS, IDENTITIES, MODEL_TICK_NS, MOVEMENT_ARMS, MOVEMENT_ONLY, MOVEMENT_PLAN_SCHEMA,
    MOVEMENT_RECORD_SCHEMA, _check_plan, _error_rad, _match_induction_off_heat, _match_knee_opening,
    _read, _sha_value, score,
)
from .lesson_runtime import (
    lesson_neural_checkpoint_sha256, physical_start_sha256, retained_probe_snapshot, run_stage,
)


def _contingent_training_issue(samples, plan, case):
    heat = [sample[2] for sample in samples]
    if not any(heat) or all(heat):
        return "contingent heater never changed over training"
    if max(sample[3] for sample in samples) <= plan["ambient_c"] + plan["temperature_tolerance_c"]:
        return "contingent heater produced no measurable warming"
    start, stop = case["knee_match_tick_range"]
    knee = [sample[5] for sample in samples[start:stop]]
    if max(knee) - min(knee) <= plan["knee_match_atol_rad"]:
        return "contingent knee did not move enough in the frozen matching window"
    return None


def _yoked_training_issue(yoked, own, donor, plan, case):
    ambient, tolerance = plan["ambient_c"], plan["temperature_tolerance_c"]
    heat = [sample[2] for sample in yoked]
    if heat != [sample[2] for sample in donor]:
        return "yoked heater did not replay its donor"
    if sum(heat) != sum(sample[2] for sample in own):
        return "yoked heater dose did not match its recipient"
    if heat == [_error_rad(sample[1], case["target_rad"]) > plan["heat_error_rad"] for sample in yoked]:
        return "yoked heater coincided with the recipient's own contingency"
    if any(abs(sample[3] - source[3]) > tolerance for sample, source in zip(yoked, donor, strict=True)):
        return "yoked temperature waveform differed from its donor"
    if max(abs(sample[3] - trained[3]) for sample, trained in zip(yoked, own, strict=True)) <= tolerance:
        return "yoked and contingent temperature waveforms were indistinguishable"

    def excess(samples):
        return math.fsum(max(0.0, sample[3] - ambient) for sample in samples) / len(samples)

    if abs(excess(yoked) - excess(own)) > tolerance:
        return "yoked warming above ambient did not match its recipient"
    return None


def run_optical_lesson(plan_path, *, plan_sha256, starts, make_flight, heat_phase, output_dir):
    """Run sham-controlled training, ten seconds of delay, and matched recall.

    starts maps each plan ID to (training_snapshot, probe_snapshot). A failed
    training prerequisite returns the partial stage records and skips every
    delay. The precheck measures knee movement and delivered heat, so passive
    motion may satisfy it. It provides no evidence of acquisition. A completed
    run writes one v2 record per arm and uses the existing scorer. The result
    concerns recorded one-axis behavior under the supplied protocol.
    """
    plan, actual_sha = _read(plan_path)
    if _sha_value(plan_sha256, "plan") != actual_sha:
        raise ValueError("plan SHA-256 differs from the locked experiment")
    cases = _check_plan(plan)
    if plan["schema"] != MOVEMENT_PLAN_SCHEMA or set(starts) != set(cases):
        raise ValueError("optical lesson requires a v2 plan and exactly its declared case starts")
    for case_id, case in cases.items():
        training, probe = starts[case_id]
        retained_probe_snapshot(probe, training)
        pilot = training.pilot
        coupling = getattr(pilot, "coupling_enabled", getattr(pilot.circuit, "ort_enabled", False))
        if pilot.thermal is None or coupling is not True:
            raise ValueError(f"{case_id}: optical lesson requires thermal input and visual coupling")
        for snapshot, phase in ((training, "training"), (probe, "probe")):
            if (physical_start_sha256(snapshot) != case[f"{phase}_start_sha256"]
                    or lesson_neural_checkpoint_sha256(snapshot.pilot) != case["parent_sha256"]
                    or snapshot.pilot.tick != training.pilot.tick):
                raise ValueError(f"{case_id}: {phase} snapshot differs from the frozen start")

    def advance(snapshot, case, arm, stage, ticks, expected_start, *, donor_heat=None, keep_snapshot=False):
        flight = make_flight(snapshot)
        flight.restore(snapshot)
        record = run_stage(
            flight, stage=stage, arm=arm, ticks=ticks, start_sha256=expected_start,
            heat_phase=heat_phase, temperature_tolerance_c=plan["temperature_tolerance_c"],
            ambient_c=plan["ambient_c"], target_rad=case["target_rad"], heat_error_rad=plan["heat_error_rad"],
            donor_heat=donor_heat, record_training_knee=True,
        )
        return record, flight.checkpoint() if keep_snapshot else None

    training_records = {key: {} for key in cases}
    trained_states = {key: {} for key in cases}

    def train(case_id, arm, donor_heat=None):
        case = cases[case_id]
        record, checkpoint = advance(
            starts[case_id][0], case, arm, "training", case["training_ticks"], case["training_start_sha256"],
            donor_heat=donor_heat, keep_snapshot=True,
        )
        training_records[case_id][arm], trained_states[case_id][arm] = record, checkpoint
        return record["samples"]

    def blocked(case_id, arm, reason):
        return {"status": "training_controls_blocked", "plan_sha256": actual_sha, "pair_id": case_id,
                "arm": arm, "reason": reason, "delay_ticks_advanced": 0, "training": training_records}

    for case_id, case in cases.items():
        issue = _contingent_training_issue(train(case_id, "contingent"), plan, case)
        if issue is not None:
            return blocked(case_id, "contingent", issue)
    for case_id, case in cases.items():
        own = training_records[case_id]["contingent"]["samples"]
        donor = training_records[case["yoke_from"]]["contingent"]["samples"]
        yoked = train(case_id, "yoked", [sample[2] for sample in donor])
        issue = _yoked_training_issue(yoked, own, donor, plan, case)
        if issue is not None:
            return blocked(case_id, "yoked", issue)
        movement = train(case_id, MOVEMENT_ONLY)
        try:
            _match_knee_opening(own, movement, case["knee_match_tick_range"], plan["knee_match_atol_rad"])
        except ValueError as error:
            return blocked(case_id, MOVEMENT_ONLY, str(error))
        induction_off = train(case_id, "induction_off", [sample[2] for sample in own])
        try:
            _match_induction_off_heat(own, induction_off, plan["temperature_tolerance_c"])
        except ValueError as error:
            return blocked(case_id, "induction_off", str(error))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    record_paths = []
    for index, (case_id, case) in enumerate(cases.items(), start=1):
        probe = starts[case_id][1]
        probe_start = case["probe_start_sha256"]
        before, _ = advance(probe, case, "contingent", "before", case["probe_ticks"], probe_start)
        for arm in MOVEMENT_ARMS:
            trained = trained_states[case_id].pop(arm)
            delay, retained = advance(trained, case, arm, "delay", DELAY_NS // MODEL_TICK_NS,
                                      physical_start_sha256(trained), keep_snapshot=True)
            after, _ = advance(retained_probe_snapshot(probe, retained), case, arm, "after",
                               case["probe_ticks"], probe_start)
            record = {"schema": MOVEMENT_RECORD_SCHEMA, "plan_sha256": actual_sha, "pair_id": case_id,
                      "arm": arm, **{key: plan[key] for key in IDENTITIES},
                      "stages": {"before": before, "training": training_records[case_id].pop(arm),
                                 "delay": delay, "after": after}}
            path = output_dir / f"{index:02d}_{arm}.json"
            path.write_text(json.dumps(record, allow_nan=False, separators=(",", ":")), encoding="utf-8")
            record_paths.append(path)
    result = score(plan_path, record_paths, plan_sha256=actual_sha)
    result["record_paths"] = [str(path) for path in record_paths]
    return result
