"""Synthetic recorder inputs only. These tests execute no plant or CNS."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from simplified_flight.learning_gate import (
    ARMS, DELAY_NS, GRAPH_SHA256, MODEL_TICK_NS, MOVEMENT_ARMS, MOVEMENT_PLAN_SCHEMA,
    MOVEMENT_RECORD_SCHEMA, PLAN_SCHEMA, RECORD_SCHEMA, StageRecorder, score,
)


def _write(path, value):
    raw = json.dumps(value, allow_nan=False).encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _stage(tick, start, before, after, samples):
    recorder = StageRecorder(tick, start, before)
    next_tick = tick
    for tilt, heat, temperature, induction, *knee in samples:
        recorder.observe(tick=next_tick, tilt_rad=tilt, heat_on=heat,
                         temperature_c=temperature, induction=induction,
                         knee_opening_rad=knee[0] if knee else None)
        next_tick += 1
    return recorder.finish(runtime_next_tick=next_tick, neural_after_sha256=after)


class LearningGateTest(unittest.TestCase):
    def test_v2_movement_only_controls_exposure_window_and_recall_effect(self):
        with tempfile.TemporaryDirectory() as tmp, patch('simplified_flight.learning_gate.DELAY_NS',
                                                       3 * MODEL_TICK_NS):
            root = Path(tmp)
            identity = {"graph_sha256": GRAPH_SHA256, "plant_sha256": "1" * 64,
                        "runtime_sha256": "2" * 64, "thermal_bridge_sha256": "3" * 64}
            parent, train_digest, delay_digest = "4" * 64, "8" * 64, "9" * 64
            cases = [{"id": case, "yoke_from": "b" if case == "a" else "a", "parent_sha256": parent,
                      "training_start_sha256": train * 64, "probe_start_sha256": probe * 64,
                      "training_ticks": 4, "probe_ticks": 2, "target_rad": 0.0, "knee_match_tick_range": [0, 3]}
                     for case, train, probe in (("a", "5", "6"), ("b", "b", "c"))]
            plan = {"schema": MOVEMENT_PLAN_SCHEMA, **identity, "tick_ns": MODEL_TICK_NS, "heat_error_rad": 0.2,
                    "ambient_c": 20.0, "temperature_tolerance_c": 0.1, "min_improvement_rad": 0.1,
                    "knee_match_atol_rad": 0.005, "pairs": cases}
            plan_path = root / "plan.json"
            plan_sha = _write(plan_path, plan)
            paths = []
            quiet, knees = (0.05, False, 20.0, False), (2.9, 2.87, 2.91, 2.85)
            for index, case in enumerate(cases):
                ts, ps = case["training_start_sha256"], case["probe_start_sha256"]
                for arm in MOVEMENT_ARMS:
                    no_heat = arm == "movement_only"
                    heat_index = 1 - index if arm == "yoked" else index
                    training = [(0.4 if tick == index else 0.05, tick == heat_index and not no_heat,
                                 21.0 if tick == heat_index and not no_heat else 20.0, arm != "induction_off",
                                 2.6 if no_heat and tick == 3 else knees[tick]) for tick in range(4)]
                    stages = {
                        "before": _stage(5, ps, parent, "7" * 64, [(0.4, False, 20.0, False)] * 2),
                        "training": _stage(5, ts, parent, train_digest, training),
                        "delay": _stage(9, ts, train_digest, delay_digest, [quiet] * 3),
                        "after": _stage(12, ps, delay_digest, "a" * 64,
                                        [(0.4, False, 20.0, False), quiet if arm == "contingent"
                                         else (0.39, False, 20.0, False)]),
                    }
                    paths.append(root / f"{case['id']}_{arm}.json")
                    _write(paths[-1], {"schema": MOVEMENT_RECORD_SCHEMA, **identity, "plan_sha256": plan_sha,
                                       "pair_id": case["id"], "arm": arm, "stages": stages})

            passed = score(plan_path, paths, plan_sha256=plan_sha)
            self.assertEqual(passed["status"], "recorded_controls_passed")
            coverage = passed["recall"]
            self.assertFalse(coverage["recorded_bidirectional_controls_passed"])
            self.assertEqual(coverage["cases_by_initial_error"]["positive"], ["a", "b"])
            self.assertIn("matched_memory_erasure", coverage["missing"])
            # Here change the measured tilt, preserving the entire MAE trace.
            for path in paths:
                if path.name.startswith("b_"):
                    row = json.loads(path.read_bytes())
                    for phase in ("before", "after"):
                        for sample in row["stages"][phase]["samples"]:
                            sample[1] *= -1.
                    _write(path, row)
            two = score(plan_path, paths, plan_sha256=plan_sha)["recall"]
            self.assertTrue(two["recorded_bidirectional_controls_passed"])
            self.assertEqual(two["common_recall_parents_covering_both_signs"], [delay_digest])
            self.assertFalse(two["causal_recall_demonstrated"])
            matched = passed["matched"][0]
            self.assertEqual(matched["movement_only_knee_match"]["stop_tick"], 8)
            self.assertEqual(matched["movement_only_knee_match"]["max_delta_rad"], 0.0)
            self.assertAlmostEqual(matched["contingent_minus_control_improvement_rad"]["movement_only"], 0.17)

            off_path = root / "a_induction_off.json"
            original = off_path.read_bytes()
            unequal = json.loads(original)
            unequal["stages"]["training"]["samples"][2][1:4] = [0.4, True, 21.0]
            _write(off_path, unequal)
            with self.assertRaisesRegex(ValueError, "induction-off exposure differs.*tick 7"):
                score(plan_path, paths, plan_sha256=plan_sha)
            off_path.write_bytes(original)

            flat_paths = [root / filename for filename in
                          ("a_contingent.json", "a_yoked.json", "b_contingent.json", "b_yoked.json")]
            originals = [path.read_bytes() for path in flat_paths]
            for path, raw in zip(flat_paths, originals, strict=True):
                flat = json.loads(raw)
                for sample in flat["stages"]["training"]["samples"]:
                    sample[3] = 21.0
                _write(path, flat)
            with self.assertRaisesRegex(ValueError, "indistinguishable applied temperature"):
                score(plan_path, paths, plan_sha256=plan_sha)
            for path, raw in zip(flat_paths, originals, strict=True):
                path.write_bytes(raw)

            warm_delay = json.loads(flat_paths[0].read_bytes())
            warm_delay["stages"]["delay"]["samples"][0][3] = 21.0
            _write(flat_paths[0], warm_delay)
            with self.assertRaisesRegex(ValueError, "ambient range in contingent/delay"):
                score(plan_path, paths, plan_sha256=plan_sha)
            flat_paths[0].write_bytes(originals[0])

            sham_path = root / "a_movement_only.json"
            sham = json.loads(sham_path.read_bytes())
            sham["stages"]["after"]["samples"][1][1] = quiet[0]
            _write(sham_path, sham)
            failed = score(plan_path, paths, plan_sha256=plan_sha)
            self.assertEqual(failed["status"], "recorded_controls_failed")

            sham["stages"]["training"]["samples"][1][5] += 0.01
            _write(sham_path, sham)
            with self.assertRaisesRegex(ValueError, "did not match a nontrivial contingent knee window"):
                score(plan_path, paths, plan_sha256=plan_sha)

    def test_matched_learning_and_truncated_retention_are_distinguished(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            identity = {"graph_sha256": GRAPH_SHA256, "plant_sha256": "1" * 64,
                        "runtime_sha256": "2" * 64, "thermal_bridge_sha256": "3" * 64}
            parent = "4" * 64
            cases = (
                {"id": "a", "yoke_from": "b", "training_start_sha256": "5" * 64, "probe_start_sha256": "6" * 64},
                {"id": "b", "yoke_from": "a", "training_start_sha256": "b" * 64, "probe_start_sha256": "c" * 64},
            )
            plan = {"schema": PLAN_SCHEMA, **identity, "tick_ns": MODEL_TICK_NS,
                    "heat_error_rad": 0.2, "ambient_c": 20.0, "temperature_tolerance_c": 0.1,
                    "min_improvement_rad": 0.1,
                    "pairs": [{**case, "parent_sha256": parent, "target_rad": 0.0,
                               "training_ticks": 4, "probe_ticks": 2} for case in cases]}
            plan_path = root / "plan.json"
            plan_sha = _write(plan_path, plan)
            delay_length = DELAY_NS // MODEL_TICK_NS
            delay_start = 9
            paths = []
            tilt_by_case = ((0.4, 0.05, 0.05, 0.05), (0.05, 0.4, 0.05, 0.05))
            heat_by_case = ((True, False, False, False), (False, True, False, False))
            temperature_by_case = ((20.0, 21.0, 20.0, 20.0), (20.0, 20.0, 21.0, 20.0))
            for index, case in enumerate(cases):
                train_start = case["training_start_sha256"]
                probe_start = case["probe_start_sha256"]
                for arm, probe_last in zip(ARMS, (0.05, 0.38, 0.39)):
                    enabled = arm != "induction_off"
                    heat_index = 1 - index if arm == "yoked" else index
                    training = [(tilt, heat, temperature, enabled) for tilt, heat, temperature in
                                zip(tilt_by_case[index], heat_by_case[heat_index], temperature_by_case[heat_index])]
                    stages = {
                        "before": _stage(5, probe_start, parent, "7" * 64, [(0.4, False, 20.0, False)] * 2),
                        "training": _stage(5, train_start, parent, "8" * 64, training),
                        "delay": _stage(delay_start, train_start, "8" * 64, "9" * 64,
                                        [(0.05, False, 20.0, False)] * delay_length),
                        "after": _stage(delay_start + delay_length, probe_start, "9" * 64, "a" * 64,
                                        [(0.4, False, 20.0, False), (probe_last, False, 20.0, False)]),
                    }
                    record = {"schema": RECORD_SCHEMA, **identity, "plan_sha256": plan_sha,
                              "pair_id": case["id"], "arm": arm, "stages": stages}
                    paths.append(root / f"{case['id']}_{arm}.json")
                    _write(paths[-1], record)
            result = score(plan_path, paths, plan_sha256=plan_sha)
            self.assertEqual(result["status"], "recorded_controls_passed")
            self.assertFalse(result["flight_success"])
            matched = result["matched"][0]
            self.assertEqual(matched["yoke_from"], "b")
            self.assertEqual(matched["arms"]["contingent"]["heater_contingency"], {
                "outside_threshold_ticks": 1, "inside_threshold_ticks": 3,
                "outside_heater_on_ticks": 1, "inside_heater_on_ticks": 0,
                "p_heater_on_given_outside": 1.0, "p_heater_on_given_inside": 0.0,
                "exposure_differential": 1.0,
            })
            self.assertAlmostEqual(matched["arms"]["yoked"]["heater_contingency"]["exposure_differential"], -1 / 3)
            contrasts = matched["contingent_minus_control_heater_exposure_differential"]
            self.assertAlmostEqual(contrasts["yoked"], 4 / 3)
            self.assertEqual(contrasts["induction_off"], 0.0)

            for path, tilt in zip((paths[1], paths[4]), (0.4, 0.05)):
                record = json.loads(path.read_bytes())
                for sample in record["stages"]["training"]["samples"]:
                    sample[1] = tilt
                _write(path, record)
            single_state = score(plan_path, paths, plan_sha256=plan_sha)
            self.assertEqual(single_state["status"], "recorded_controls_passed")
            for matched, absent, observed in zip(single_state["matched"], ("inside", "outside"), ("outside", "inside")):
                contingency = matched["arms"]["yoked"]["heater_contingency"]
                self.assertEqual(contingency[f"{absent}_threshold_ticks"], 0)
                self.assertIsNone(contingency[f"p_heater_on_given_{absent}"])
                self.assertEqual(contingency[f"p_heater_on_given_{observed}"], 0.25)
                self.assertIsNone(contingency["exposure_differential"])
                self.assertIsNone(matched["contingent_minus_control_heater_exposure_differential"]["yoked"])

            paired_record = json.loads(paths[0].read_bytes())
            paired_record["stages"]["after"]["samples"][1][1] = 0.4
            _write(paths[0], paired_record)
            failed = score(plan_path, paths, plan_sha256=plan_sha)
            self.assertEqual(failed["status"], "recorded_controls_failed")

            paired_record["stages"]["delay"]["samples"].pop()
            _write(paths[0], paired_record)
            with self.assertRaisesRegex(ValueError, "exactly 10 seconds"):
                score(plan_path, paths, plan_sha256=plan_sha)
