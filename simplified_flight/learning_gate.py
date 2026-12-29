"""Collect and score one-axis visual flight lessons on model time.

The episode runner supplies telemetry and actual checkpoint identities. This
module evaluates the recorded experiment. It does not drive the craft, deliver
heat, alter synapses, or authenticate the telemetry producer.

The v2 plan locks knee_match_atol_rad and a per-case half-open training
knee_match_tick_range, relative to the training start. Its training samples
append the actual pre-tick knee opening. Recall and the other stage formats
stay the same. The four-arm decision compares movement only in the locked
training window; the recall trajectories are outcomes.
"""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path


GRAPH_SHA256 = "9713c7799f7dbf8432d0fe3db4272930ad479a44cc51c5a926832f5efcb0ebad"
PLAN_SCHEMA = "flight-tilt-lesson-plan-v1"
RECORD_SCHEMA = "flight-tilt-lesson-record-v1"
MOVEMENT_PLAN_SCHEMA = "flight-tilt-lesson-plan-v2"
MOVEMENT_RECORD_SCHEMA = "flight-tilt-lesson-record-v2"
MODEL_TICK_NS = 100_000
DELAY_NS = 10_000_000_000
ARMS = ("contingent", "yoked", "induction_off")
MOVEMENT_ONLY = "movement_only"
MOVEMENT_ARMS = (*ARMS, MOVEMENT_ONLY)
STAGES = ("before", "training", "delay", "after")
IDENTITIES = ("graph_sha256", "plant_sha256", "runtime_sha256", "thermal_bridge_sha256")


class StageRecorder:
    """Record the sample at each tick that actually advanced in the runner."""

    def __init__(self, start_tick, start_sha256, neural_before_sha256):
        self.start_tick = _integer(start_tick, "start tick", minimum=0)
        self.start_sha256 = _sha_value(start_sha256, "stage start")
        self.neural_before_sha256 = _sha_value(neural_before_sha256, "neural before")
        self.samples = []
        self.finished = False

    def observe(self, *, tick, tilt_rad, heat_on, temperature_c, induction, knee_opening_rad=None):
        if self.finished:
            raise ValueError("stage recording has already finished")
        sample = [tick, tilt_rad, heat_on, temperature_c, induction]
        track_knee = knee_opening_rad is not None
        if track_knee:
            sample.append(knee_opening_rad)
        _check_sample(sample, self.start_tick + len(self.samples), track_knee=track_knee)
        self.samples.append(sample)

    def finish(self, *, runtime_next_tick, neural_after_sha256):
        if self.finished or not self.samples or _integer(runtime_next_tick, "next tick", minimum=1) != (
            self.start_tick + len(self.samples)
        ):
            raise ValueError("stage does not match the runtime's completed ticks")
        end_sha = _sha_value(neural_after_sha256, "neural after")
        self.finished = True
        return {
            "start_sha256": self.start_sha256,
            "neural_before_sha256": self.neural_before_sha256,
            "neural_after_sha256": end_sha,
            "samples": self.samples,
        }


def _require_fields(value, fields, label):
    if type(value) is not dict or set(value) != set(fields):
        raise ValueError(f"unexpected fields in {label}")


def _integer(value, label, *, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"invalid {label}")
    return value


def _number(value, label):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"invalid {label}")
    return float(value)


def _angle(value, label):
    angle = _number(value, label)
    if not -math.pi <= angle <= math.pi:
        raise ValueError(f"expected principal radians for {label}")
    return angle


def _knee_opening(value):
    opening = _angle(value, "right-knee opening")
    if opening < 0:
        raise ValueError("expected unsigned right-knee opening")
    return opening


def _error_rad(tilt, target):
    return abs(math.remainder(tilt - target, math.tau))


def _sha_value(value, label):
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"invalid SHA-256 for {label}")
    return value


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def _read(path):
    def reject_constant(value):
        raise ValueError(f"invalid JSON number {value}")

    raw = Path(path).read_bytes()
    return (json.loads(raw, object_pairs_hook=_unique_object, parse_constant=reject_constant),
            hashlib.sha256(raw).hexdigest())


def _check_plan(plan):
    if type(plan) is not dict or plan.get("schema") not in (PLAN_SCHEMA, MOVEMENT_PLAN_SCHEMA):
        raise ValueError("unexpected plan schema")
    movement = plan["schema"] == MOVEMENT_PLAN_SCHEMA
    fields = ("schema", *IDENTITIES, "tick_ns", "heat_error_rad", "ambient_c",
              "temperature_tolerance_c", "min_improvement_rad", "pairs")
    _require_fields(plan, (*fields, "knee_match_atol_rad") if movement else fields, "plan")
    if plan["graph_sha256"] != GRAPH_SHA256:
        raise ValueError("unexpected plan schema or MaleCNS graph")
    for field in IDENTITIES:
        _sha_value(plan[field], field)
    if _integer(plan["tick_ns"], "model tick in ns", minimum=1) != MODEL_TICK_NS:
        raise ValueError("model tick differs from the pinned 0.1 ms runtime clock")
    _number(plan["ambient_c"], "ambient temperature")
    for field in ("heat_error_rad", "min_improvement_rad"):
        if not 0 < _angle(plan[field], field) < math.pi:
            raise ValueError(f"expected an angle between zero and pi for {field}")
    if _number(plan["temperature_tolerance_c"], "temperature tolerance") <= 0:
        raise ValueError("expected a positive temperature tolerance")
    if movement and not 0 < _knee_opening(plan["knee_match_atol_rad"]) < math.pi:
        raise ValueError("expected a positive knee matching tolerance below pi")

    pairs = {}
    if type(plan["pairs"]) is not list or not plan["pairs"]:
        raise ValueError("the plan requires at least one matched case")
    for pair in plan["pairs"]:
        fields = ("id", "yoke_from", "parent_sha256", "training_start_sha256", "probe_start_sha256",
                  "target_rad", "training_ticks", "probe_ticks")
        _require_fields(pair, (*fields, "knee_match_tick_range") if movement else fields, "matched case")
        key = pair["id"]
        if type(key) is not str or not key or key in pairs:
            raise ValueError("missing or repeated matched-case ID")
        for field in ("parent_sha256", "training_start_sha256", "probe_start_sha256"):
            _sha_value(pair[field], field)
        _angle(pair["target_rad"], "tilt target")
        _integer(pair["training_ticks"], "training length", minimum=1)
        _integer(pair["probe_ticks"], "probe length", minimum=1)
        if movement:
            interval = pair["knee_match_tick_range"]
            if (type(interval) is not list or len(interval) != 2
                    or any(type(offset) is not int for offset in interval)
                    or not 0 <= interval[0] < interval[1] <= pair["training_ticks"]
                    or interval[1] - interval[0] < 2):
                raise ValueError("expected a frozen knee matching interval of at least two training ticks")
        pairs[key] = pair
    starts = {pair["training_start_sha256"] for pair in pairs.values()}
    probes = {pair["probe_start_sha256"] for pair in pairs.values()}
    if starts & probes or min(len(starts), len(probes)) != len(pairs):
        raise ValueError("training and held-out probe starts must each be distinct and disjoint")
    used_donors = set()
    for key, pair in pairs.items():
        donor = pair["yoke_from"]
        if (type(donor) is not str or donor not in pairs or donor == key or donor in used_donors
                or pairs[donor]["training_ticks"] != pair["training_ticks"]):
            raise ValueError("each case needs a distinct, preassigned yoke donor with the same training duration")
        used_donors.add(donor)
    return pairs


def _check_sample(sample, tick, *, track_knee=False):
    if type(sample) is not list or len(sample) != 5 + track_knee:
        raise ValueError("unexpected telemetry fields for the lesson phase")
    if _integer(sample[0], "sample tick", minimum=0) != tick:
        raise ValueError(f"expected contiguous model tick {tick}, got {sample[0]}")
    _angle(sample[1], "tilt")
    _number(sample[3], "temperature")
    if type(sample[2]) is not bool or type(sample[4]) is not bool:
        raise ValueError("heater and induction flags must be booleans")
    if track_knee:
        _knee_opening(sample[5])


def _check_stage_temperature(temperature, *, arm, stage, ambient, tolerance):
    if (stage != "training" or arm == MOVEMENT_ONLY) and abs(temperature - ambient) > tolerance:
        raise ValueError(f"arista temperature is outside the declared ambient range in {arm}/{stage}")


def _check_record(record, plan, plan_sha, pair):
    _require_fields(record, ("schema", "plan_sha256", "pair_id", "arm", *IDENTITIES,
                             "stages"), "record")
    movement = plan["schema"] == MOVEMENT_PLAN_SCHEMA
    record_schema = MOVEMENT_RECORD_SCHEMA if movement else RECORD_SCHEMA
    if (record["schema"] != record_schema or record["plan_sha256"] != plan_sha
            or any(record[field] != plan[field] for field in IDENTITIES)):
        raise ValueError("record does not match the frozen graph, plant, thermal bridge, or plan")
    arm = record["arm"]
    _require_fields(record["stages"], STAGES, "stages")
    before, training, delay, after = (record["stages"][name] for name in STAGES)
    for name, stage in zip(STAGES, (before, training, delay, after)):
        _require_fields(stage, ("start_sha256", "neural_before_sha256", "neural_after_sha256", "samples"), name)
        for field in ("start_sha256", "neural_before_sha256", "neural_after_sha256"):
            _sha_value(stage[field], field)
        if type(stage["samples"]) is not list or not stage["samples"]:
            raise ValueError(f"missing {name} samples")
        if type(stage["samples"][0]) is not list or not stage["samples"][0]:
            raise ValueError(f"invalid first {name} sample")
        first_tick = _integer(stage["samples"][0][0], "stage's first tick", minimum=0)
        is_training = name == "training"
        active = is_training and arm != "induction_off"
        heater_allowed = is_training and arm != MOVEMENT_ONLY
        for offset, sample in enumerate(stage["samples"]):
            _check_sample(sample, first_tick + offset, track_knee=movement and is_training)
            if sample[4] != active or (not heater_allowed and sample[2]):
                raise ValueError(f"unexpected induction or heater in {arm}/{name}")
            _check_stage_temperature(sample[3], arm=arm, stage=name, ambient=plan["ambient_c"],
                                     tolerance=plan["temperature_tolerance_c"])

    if (before["start_sha256"] != pair["probe_start_sha256"]
            or after["start_sha256"] != pair["probe_start_sha256"]
            or training["start_sha256"] != pair["training_start_sha256"]
            or before["neural_before_sha256"] != pair["parent_sha256"]
            or training["neural_before_sha256"] != pair["parent_sha256"]
            or before["samples"][0][0] != training["samples"][0][0]):
        raise ValueError("probe/training start does not match the plan or common baseline checkpoint")
    if (len(before["samples"]) != pair["probe_ticks"] or len(after["samples"]) != pair["probe_ticks"]
            or len(training["samples"]) != pair["training_ticks"]):
        raise ValueError("training or probe length differs from the plan")
    if len(delay["samples"]) * plan["tick_ns"] != DELAY_NS:
        raise ValueError("delay must contain exactly 10 seconds of advanced model ticks")
    if before["samples"][0][1] != after["samples"][0][1]:
        raise ValueError("the same probe start reports different initial tilt")
    for previous, following in ((training, delay), (delay, after)):
        if (previous["samples"][-1][0] + 1 != following["samples"][0][0]
                or previous["neural_after_sha256"] != following["neural_before_sha256"]):
            raise ValueError("training, delay and recall must continue one model clock and neural state")
    return record["stages"]


def _match_knee_opening(contingent, movement_only, interval, tolerance):
    start, stop = interval
    trained, no_heat = contingent[start:stop], movement_only[start:stop]
    if any(left[0] != right[0] for left, right in zip(trained, no_heat, strict=True)):
        raise ValueError("movement-only control is not synchronized to the contingent knee window")
    spans = [max(trace[5] for trace in samples) - min(trace[5] for trace in samples)
             for samples in (trained, no_heat)]
    delta = max(abs(left[5] - right[5]) for left, right in zip(trained, no_heat, strict=True))
    if min(spans) <= tolerance or delta > tolerance:
        raise ValueError("movement-only control did not match a nontrivial contingent knee window")
    return {"first_tick": trained[0][0], "stop_tick": trained[-1][0] + 1,
            "contingent_span_rad": spans[0], "movement_only_span_rad": spans[1], "max_delta_rad": delta}


def _match_induction_off_heat(contingent, induction_off, tolerance):
    for paired, control in zip(contingent, induction_off, strict=True):
        if paired[0] != control[0] or paired[2] != control[2] or abs(paired[3] - control[3]) > tolerance:
            raise ValueError(f"induction-off exposure differs from contingent training at tick {paired[0]}")


def _score_pair(arms, donor_training, plan, pair, expected_arms):
    """Match the donor waveform and the recipient's realized training exposure."""
    baseline = arms["contingent"]["before"]["samples"]
    if any(stages["before"]["samples"] != baseline for stages in arms.values()):
        raise ValueError("matched arms do not have the same baseline")
    target = pair["target_rad"]
    arm_rows = {}
    own_training = arms["contingent"]["training"]["samples"]
    own_heat = [sample[2] for sample in own_training]
    donor_heat = [sample[2] for sample in donor_training]
    ambient = plan["ambient_c"]
    tolerance = plan["temperature_tolerance_c"]

    def excess_temperature(samples):
        return math.fsum(max(0.0, sample[3] - ambient) for sample in samples) / len(samples)

    own_exposure = excess_temperature(own_training)
    if not any(own_heat) or all(own_heat):
        raise ValueError("contingent run must exercise both heated and unheated states")
    if max(sample[3] for sample in own_training) <= ambient + tolerance:
        raise ValueError("heater signal did not generate measurable thermal exposure")
    baseline_error = math.fsum(_error_rad(sample[1], target) for sample in baseline) / len(baseline)
    for arm, stages in arms.items():
        training = stages["training"]["samples"]
        if training[0][1] != own_training[0][1]:
            raise ValueError("matched arms report different initial training tilts")
        heat = [sample[2] for sample in training]
        heater_on_ticks = sum(heat)
        own_schedule = [_error_rad(sample[1], target) > plan["heat_error_rad"] for sample in training]
        exposure = excess_temperature(training)
        if arm == "yoked":
            if heat != donor_heat or heat == own_schedule:
                raise ValueError("yoked heater must replay its donor and differ from its own contingency")
            if any(abs(sample[3] - donor[3]) > tolerance for sample, donor in zip(training, donor_training)):
                raise ValueError("yoked temperature waveform differs from its donor")
            if heater_on_ticks != sum(own_heat) or abs(exposure - own_exposure) > tolerance:
                raise ValueError("yoked exposure is not matched to its recipient's contingent arm")
            yoked_max_temperature_gap_c = max(abs(sample[3] - paired[3])
                                               for sample, paired in zip(training, own_training, strict=True))
            if MOVEMENT_ONLY in arms and yoked_max_temperature_gap_c <= tolerance:
                raise ValueError("contingent and yoked runs have indistinguishable applied temperature waveforms")
        elif arm == "induction_off" and MOVEMENT_ONLY in arms:
            _match_induction_off_heat(own_training, training, tolerance)
        elif arm != MOVEMENT_ONLY and heat != own_schedule:
            raise ValueError(f"heater does not follow recorded tilt in {arm}")
        outside_ticks = sum(own_schedule)
        inside_ticks = len(training) - outside_ticks
        outside_heater_on_ticks = sum(outside and heated for outside, heated in zip(own_schedule, heat))
        inside_heater_on_ticks = heater_on_ticks - outside_heater_on_ticks
        outside_heat_rate = outside_heater_on_ticks / outside_ticks if outside_ticks else None
        inside_heat_rate = inside_heater_on_ticks / inside_ticks if inside_ticks else None
        exposure_differential = (outside_heat_rate - inside_heat_rate
                                 if outside_heat_rate is not None and inside_heat_rate is not None else None)
        after = stages["after"]["samples"]
        after_error = math.fsum(_error_rad(sample[1], target) for sample in after) / len(after)
        arm_rows[arm] = {"before_mae_rad": baseline_error, "after_mae_rad": after_error,
                         "improvement_rad": baseline_error - after_error,
                         "heater_on_ticks": heater_on_ticks,
                         "heater_contingency": {
                             "outside_threshold_ticks": outside_ticks,
                             "inside_threshold_ticks": inside_ticks,
                             "outside_heater_on_ticks": outside_heater_on_ticks,
                             "inside_heater_on_ticks": inside_heater_on_ticks,
                             "p_heater_on_given_outside": outside_heat_rate,
                             "p_heater_on_given_inside": inside_heat_rate,
                             "exposure_differential": exposure_differential,
                         },
                         "thermal_exposure_above_ambient_c_s": exposure * len(training) * MODEL_TICK_NS / 1e9,
                         "training_peak_temperature_c": max(sample[3] for sample in training),
                         "delay_ticks": len(stages["delay"]["samples"])}

    improvement = arm_rows["contingent"]["improvement_rad"]
    contrasts = {arm: improvement - arm_rows[arm]["improvement_rad"] for arm in expected_arms[1:]}
    passed = min(improvement, *contrasts.values()) >= plan["min_improvement_rad"]
    contingent_ed = arm_rows["contingent"]["heater_contingency"]["exposure_differential"]
    contingency_contrasts = {}
    for arm in expected_arms[1:]:
        control_ed = arm_rows[arm]["heater_contingency"]["exposure_differential"]
        contingency_contrasts[arm] = contingent_ed - control_ed if control_ed is not None else None
    result = {"pair_id": pair["id"], "yoke_from": pair["yoke_from"], "arms": arm_rows,
              "contingent_minus_control_improvement_rad": contrasts,
              "contingent_minus_control_heater_exposure_differential": contingency_contrasts, "passed": passed}
    if MOVEMENT_ONLY in arms:
        result["contingent_yoked_max_temperature_gap_c"] = yoked_max_temperature_gap_c
        result["movement_only_knee_match"] = _match_knee_opening(
            own_training, arms[MOVEMENT_ONLY]["training"]["samples"], pair["knee_match_tick_range"],
            plan["knee_match_atol_rad"])
    return result


def _recall_coverage(arms, cases, matched, movement):
    """Scope of the observed probes. Legacy records contain no mark-only sibling."""
    by_sign = {"negative": [], "positive": [], "no_unique_direction": []}
    by_parent = {}
    for row in matched:
        key = row["pair_id"]
        probe = arms[key]["contingent"]["after"]
        error = math.remainder(probe["samples"][0][1] - cases[key]["target_rad"], math.tau)
        side = ("no_unique_direction" if abs(error) in (0., math.pi)
                else "positive" if error > 0. else "negative")
        by_sign[side].append(key)
        row["probe_initial_error_rad"] = error
        # Equal signs on two physical starts and opposite signs after two
        # unrelated lessons have different evidential value.
        by_parent.setdefault(probe["neural_before_sha256"], set()).add(side)
    needed = {"positive", "negative"}
    both = bool(by_sign["positive"] and by_sign["negative"])
    same = [digest for digest, sides in by_parent.items() if needed <= sides]
    missing = []
    if not movement:
        missing.append("movement_only_arm")
    if not both:
        missing.append("both_initial_error_signs")
    if not same:
        missing.append("opposite_probes_from_one_delayed_neural_state")
    if not all(row["passed"] for row in matched):
        missing.append("prespecified_margin_against_every_control")
    # v1/v2 delay starts are not an erase fork. No change to the return
    # code of the historical, narrower controls test.
    missing.append("matched_memory_erasure")
    return {"cases_by_initial_error": by_sign, "both_directions_observed": both,
            "common_recall_parents_covering_both_signs": sorted(same),
            "recorded_bidirectional_controls_passed": (
                movement and both and all(row["passed"] for row in matched)),
            "causal_recall_demonstrated": False, "missing": missing}


def score(plan_path, record_paths, *, plan_sha256):
    """Score a frozen plan's complete set of matched runtime traces."""
    plan, actual_sha = _read(plan_path)
    if _sha_value(plan_sha256, "plan") != actual_sha:
        raise ValueError("plan SHA-256 differs from the locked experiment")
    cases = _check_plan(plan)
    expected_arms = MOVEMENT_ARMS if plan["schema"] == MOVEMENT_PLAN_SCHEMA else ARMS
    arms_by_case = {key: {} for key in cases}
    record_sha = {}
    for path in record_paths:
        record, digest = _read(path)
        if type(record) is not dict:
            raise ValueError("record must be a JSON object")
        pair_id, arm = record.get("pair_id"), record.get("arm")
        if type(pair_id) is not str or pair_id not in cases or arm not in expected_arms:
            raise ValueError("undeclared matched case or training arm")
        bucket = arms_by_case[pair_id]
        if arm in bucket:
            raise ValueError("duplicate case/arm result")
        bucket[arm] = _check_record(record, plan, actual_sha, cases[pair_id])
        record_sha.setdefault(pair_id, {})[arm] = digest
    matched = []
    for pair_id, pair in cases.items():
        if set(arms_by_case[pair_id]) != set(expected_arms):
            raise ValueError(f"missing control for case {pair_id}")
    for pair_id, pair in cases.items():
        donor_training = arms_by_case[pair["yoke_from"]]["contingent"]["training"]["samples"]
        matched.append(_score_pair(arms_by_case[pair_id], donor_training, plan, pair, expected_arms))
    return {"status": "recorded_controls_passed" if all(row["passed"] for row in matched)
            else "recorded_controls_failed", "scope": "one-axis tilt learning on recorded cases",
            "plan_sha256": actual_sha, "record_sha256": record_sha, "tick_ns": plan["tick_ns"],
            "delay_ns": DELAY_NS, "matched": matched,
            "recall": _recall_coverage(arms_by_case, cases, matched, MOVEMENT_ONLY in expected_arms),
            "producer_authenticated": False, "biological_acceptance": False, "flight_success": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("records", nargs="+", type=Path)
    args = parser.parse_args(argv)
    try:
        result = score(args.plan, args.records, plan_sha256=args.plan_sha256)
        data = json.dumps(result, allow_nan=False, indent=2, sort_keys=True)
        if args.output is None:
            print(data)
        else:
            args.output.write_text(data + "\n", encoding="utf-8")
    except (OSError, ValueError, OverflowError) as error:
        parser.exit(2, f"Invalid lesson evidence: {error}\n")
    return 0 if result["status"] == "recorded_controls_passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
