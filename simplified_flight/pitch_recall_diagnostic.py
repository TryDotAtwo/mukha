"""Compare saved continuous pitch probes, including angular rate at the end."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .pitch_synaptic_memory import _MEMORY_DECAY


ARMS = ("moving", "contingent", "phase_control")
DELAY_TICKS = 100_000
BODY_TICKS_PER_SAMPLE = 50


def reinforcement_controls(timing, training_steps, *, within_window=False):
    duration = training_steps * BODY_TICKS_PER_SAMPLE
    baseline, trained, shifted = (timing[arm] for arm in ARMS)
    for arm, ticks in timing.items():
        if (any(type(tick) is not int or not 0 <= tick < duration for tick in ticks)
                or ticks != sorted(set(ticks))):
            raise ValueError(f"{arm}: invalid reinforcement schedule")
    expected_shift = sorted((tick + duration // 2) % duration for tick in trained)
    if within_window:
        if training_steps % 4:
            raise ValueError("within-window control requires whole quarter windows")
        half = duration // 2
        quarter = duration // 4
        expected_shift = sorted(tick + quarter if tick % half < quarter else tick - quarter
                                for tick in trained)
    exact_shift = bool(trained and shifted == expected_shift and shifted != trained)
    return {
        "matched_induction_off_timing": bool(trained and baseline == trained),
        "matched_shifted_count": bool(trained and len(shifted) == len(trained) and shifted != trained),
        "exact_nontrivial_half_window_shift": exact_shift and not within_window,
        "exact_prespecified_timing_shift": exact_shift,
    }


def lever_reward_ticks(bench, tilt_deg):
    """Reconstruct delivered rewards from the applied physical command."""
    sign = math.copysign(1., tilt_deg)
    travel = -sign * bench[:, 1]
    next_level = travel[0] + .004
    end = int(bench[-1, 0]) + BODY_TICKS_PER_SAMPLE
    rewards = []
    for row, distance in zip(bench[1:], travel[1:], strict=True):
        tick = int(row[0]) + BODY_TICKS_PER_SAMPLE
        if tick < end and distance >= next_level and sign * row[2] > 0. and sign * row[3] < 0.:
            rewards.append(tick)
            next_level = distance + .004
    return rewards


def evaluate(directory):
    result = json.loads((directory / "result.json").read_text(encoding="utf8"))
    recall = result["continuous_recall"]
    recall_tilt = result.get("recall_tilt_deg", result["tilt_deg"])
    arms = {}
    start_frames = set()
    for arm in ARMS:
        state = recall[arm]
        with np.load(directory / f"{arm}_recall.npz") as archive:
            bench = archive["bench"]
            frames = archive["right_eye_sha256"]
            spikes = archive["spikes"]
        if (bench.ndim != 2 or bench.shape[1] != 4 or len(bench) == 0
                or len(frames) == 0 or not np.isfinite(bench).all()
                or bench[0, 0] != 0 or not np.all(np.diff(bench[:, 0]) == BODY_TICKS_PER_SAMPLE)
                or spikes.shape != (len(bench) * BODY_TICKS_PER_SAMPLE, len(result["body_order"]))
                or not np.isin(spikes, (0, 1)).all()):
            raise ValueError(f"{arm}: invalid physical trace")
        start_frames.add(bytes(frames[0]))
        angle = np.degrees(bench[:, 2])
        rate = np.degrees(bench[:, 3])
        directed_command = -math.copysign(1., recall_tilt) * bench[:, 1]
        if not math.isclose(angle[0] - .005 * rate[0], recall_tilt, rel_tol=0., abs_tol=1e-9):
            raise ValueError(f"{arm}: recorded starting angle differs from the recall protocol")
        if not math.isclose(float(np.abs(angle).mean()), state["mean_abs_pitch_deg"], abs_tol=1e-10):
            raise ValueError(f"{arm}: probe metric disagrees with stored trace")
        delay_ticks = state["recall_start_tick"] - state["delay_start_tick"]
        expected_gain = 1. + (state["trained_gain"] - 1.) * _MEMORY_DECAY ** delay_ticks
        if not math.isclose(expected_gain, state["retained_gain"], rel_tol=0., abs_tol=1e-10):
            raise ValueError(f"{arm}: retained gain disagrees with passive decay")
        probe_ticks = len(spikes)
        if "recall_final_tick" in state:
            expected_final = 1. + (state["retained_gain"] - 1.) * _MEMORY_DECAY ** probe_ticks
            if (state["recall_final_tick"] != state["recall_start_tick"] + probe_ticks
                    or not math.isclose(expected_final, state["recall_final_gain"], rel_tol=0., abs_tol=1e-10)):
                raise ValueError(f"{arm}: probe clock or passive gain differs")
        arms[arm] = {
            "delay_ticks": delay_ticks,
            "probe_gain_checked": "recall_final_tick" in state,
            "trained_gain": state["trained_gain"],
            "retained_gain": state["retained_gain"],
            "reinforcement_pulses": len(state["training_reinforcement_ticks"]),
            "probe_samples": len(bench),
            "mean_abs_pitch_deg": float(np.abs(angle).mean()),
            "terminal_pitch_deg": float(angle[-1]),
            "terminal_rate_deg_s": float(rate[-1]),
            "peak_abs_rate_deg_s": float(np.abs(rate).max()),
            "baseline_to_terminal_error_reduction_deg": float(abs(recall_tilt) - abs(angle[-1])),
            "peak_abs_lever_command": float(np.abs(bench[:, 1]).max()),
            "net_initial_correction_command_seconds": float(directed_command.sum() * .005),
            "peak_initial_correction_command": float(directed_command.max()),
            "motor_event_counts_by_body_id": {
                str(body): int(spikes[:, i].sum()) for i, body in enumerate(result["body_order"][:6])
            },
        }
    controls = reinforcement_controls({
        arm: recall[arm]["training_reinforcement_ticks"] for arm in ARMS
    }, result["steps"], within_window=result.get("within_window_reward_control", False))
    with np.load(directory / "contingent.npz") as archive:
        physical_rewards = lever_reward_ticks(archive["bench"], result["tilt_deg"])
    return {
        "scope": "continuous pitch recall diagnostic",
        "training_tilt_deg": result["tilt_deg"],
        "recall_tilt_deg": recall_tilt,
        "same_first_right_eye_frame": len(start_frames) == 1,
        "exact_ten_second_delay": all(arm["delay_ticks"] == DELAY_TICKS for arm in arms.values()),
        "matched_nonzero_reinforcement_controls": (
            controls["matched_induction_off_timing"] and controls["exact_prespecified_timing_shift"]
        ),
        **controls,
        "contingent_pulses_match_physical_lever": (
            physical_rewards == recall["contingent"]["training_reinforcement_ticks"]
        ),
        "arms": arms,
        "contingent_mean_error_advantage_deg": {
            arm: arms[arm]["mean_abs_pitch_deg"] - arms["contingent"]["mean_abs_pitch_deg"]
            for arm in ("moving", "phase_control")
        },
        "contingent_terminal_abs_rate_advantage_deg_s": {
            arm: abs(arms[arm]["terminal_rate_deg_s"]) - abs(arms["contingent"]["terminal_rate_deg_s"])
            for arm in ("moving", "phase_control")
        },
        "contingent_terminal_abs_pitch_advantage_deg": {
            arm: abs(arms[arm]["terminal_pitch_deg"]) - abs(arms["contingent"]["terminal_pitch_deg"])
            for arm in ("moving", "phase_control")
        },
        "contingent_net_initial_correction_advantage_command_seconds": {
            arm: (arms["contingent"]["net_initial_correction_command_seconds"]
                  - arms[arm]["net_initial_correction_command_seconds"])
            for arm in ("moving", "phase_control")
        },
    }


def evaluate_acquisition(directory):
    result = json.loads((directory / "result.json").read_text(encoding="utf8"))
    controls = reinforcement_controls(result["memory_reinforcement_ticks"], result["steps"],
                                       within_window=result.get("within_window_reward_control", False))
    arms = {}
    for arm in ARMS:
        with np.load(directory / f"{arm}.npz") as archive:
            bench = archive["bench"]
            spikes = archive["spikes"]
        if (bench.shape != (result["steps"], 4) or not np.isfinite(bench).all()
                or not np.array_equal(bench[:, 0], BODY_TICKS_PER_SAMPLE * np.arange(len(bench)))
                or spikes.shape != (len(bench) * BODY_TICKS_PER_SAMPLE, len(result["body_order"]))):
            raise ValueError(f"{arm}: acquisition trace disagrees with the recorded clocks or readouts")
        theta = np.degrees(bench[:, 2])
        if arm == "contingent":
            physical_rewards = lever_reward_ticks(bench, result["tilt_deg"])
        arms[arm] = {
            "mean_abs_pitch_deg": float(np.abs(theta).mean()),
            "final_abs_pitch_deg": float(abs(theta[-1])),
            "final_rate_deg_s": float(np.degrees(bench[-1, 3])),
            "motor_events": spikes[:, :6].sum(axis=0).tolist(),
            "final_gain": 1. + result["final_synaptic_memory"][arm]["change"],
        }
    return {
        "scope": "single-start acquisition, without a retention claim",
        **controls,
        "contingent_pulses_match_physical_lever": (
            physical_rewards == result["memory_reinforcement_ticks"]["contingent"]
        ),
        "arms": arms,
        "contingent_mean_error_advantage_deg": {
            arm: arms[arm]["mean_abs_pitch_deg"] - arms["contingent"]["mean_abs_pitch_deg"]
            for arm in ("moving", "phase_control")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--acquisition", action="store_true", help="Compare training behavior before the delay")
    args = parser.parse_args()
    inspect = evaluate_acquisition if args.acquisition else evaluate
    print(json.dumps(inspect(args.directory), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
