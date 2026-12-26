"""Replay physically rendered eye exposures through the pinned local Tm/CT1/T5/VS circuit."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from .cockpit import Cockpit
from .diagnostic import rotation
from .flight_vision import _EyeSampler
from .grating_attitude import GratingAttitudeOptics, GratingDisplay, GratingProgram
from .grating_attitude_live_check import TARGET
from .pitch_bench import PitchBench
from .plant import GRAVITY
from .t5_ct1_local import INPUT_SHA, PREFERRED, T5, drivers, metrics, source_traces, voltage, wiring
from .t5_ct1_vs_replay import HOLD_TICKS, SIGNS, _measure, replay
from .t5_vs_grating_check import PHASES, ROWS, START, STOP, WINDOWS


EXPOSURE_MS = 20
PITCH_DEG = 18.
SOURCE_SHAPE = (96, 192, 3)


def exposures(pose, phase, direction):
    """Hold the craft and eye pose fixed and vary only the painted motion."""
    eyes = (pose.left_eye, pose.right_eye)
    origin = PitchBench(math.radians(PITCH_DEG)).state()
    transform = rotation(origin.quaternion)
    display = GratingDisplay(GratingProgram(phase, direction))
    center = np.mean([eye.position_mm for eye in eyes], axis=0)
    optics = GratingAttitudeOptics(center, pose.right_eye.position_mm, display, placement="front_oblique")
    frames = []
    for ms in range(0, STOP - START, EXPOSURE_MS):
        craft = replace(origin, time=ms / 1000, tick=round(ms / 5))
        display.advance(ms, math.radians(PITCH_DEG), enabled=True)
        frames.append(np.stack([optics.frame(craft=craft, craft_rotation=transform, target_xy=TARGET,
                                             eye_origin_mm=eye.position_mm, eye_rotation=eye.rotation)
                                for eye in eyes]))
    expected_speed = 30. * direction
    if display.state.speed_deg_s != expected_speed:
        raise AssertionError("unexpected physical instrument speed")
    return np.stack(frames)


def direction_assay(contrasts, paths, conductance):
    voltages, downstream = {}, {}
    for condition, tm in contrasts.items():
        t5 = np.column_stack([voltage(*drivers(tm, *path, 5., 20.), conductance) for path in paths])
        probe = np.vstack((np.zeros((START, len(T5))), t5[START:] - t5[START - 1]))
        voltages[condition] = t5
        downstream[condition] = replay(probe, lpi_to_vs=True)[:, 1]
    effects = {key: v - voltages["still"] for key, v in voltages.items() if key != "still"}
    measured = {
        "t5": {body: metrics({key: v[:, idx] for key, v in effects.items()}, PREFERRED[body])
               for idx, body in enumerate(T5)},
        "vs": {key: {label: _measure(v - downstream["still"], window, SIGNS[key])
                     for label, window in WINDOWS.items()}
               for key, v in downstream.items() if key != "still"},
        "t5_stationary_end_drift_mv": np.max(
            np.abs(voltages["still"][START:] - voltages["still"][START - 1]), axis=0).tolist(),
    }
    return measured, {**{f"t5_{name}": v for name, v in voltages.items()},
                      **{f"vs_{name}": v for name, v in downstream.items()}}


def run(body, assets, input_path, out):
    raw = input_path.read_bytes()
    if sha256(raw).hexdigest() != INPUT_SHA:
        raise ValueError("wrong local anatomy and retinal slice")
    data = json.loads(raw)
    sources = data["sources"]
    source_index = {body_id: i for i, body_id in enumerate(sources)}
    mapped = np.array([item["ray_deg"] is not None for item in sources.values()])
    sampler = _EyeSampler(np.asarray([item["ray_deg"] for item in sources.values()
                                    if item["ray_deg"] is not None]), SOURCE_SHAPE)
    families = np.asarray([item["family"] for item in sources.values()])
    paths = [wiring(data, t, source_index) for t in T5]
    cockpit = Cockpit(body, asset_manifest=assets, rest_gravity_mm_s2=-1000 * GRAVITY,
                      right_knee_actuation=True, neck_reference_support=True, stick_contact=False)
    pose = cockpit.observe()
    phases, arrays = [], {}
    changing_sources = set()
    for phase in PHASES:
        physical_up = exposures(pose, phase, 1)
        physical_down = exposures(pose, phase, -1)
        stationary = exposures(pose, phase, 0)
        reverse = np.concatenate((physical_up[:1], physical_up[:0:-1]))
        reverse_error = float(np.max(np.abs(physical_down - reverse)))
        if reverse_error > 1e-7 or not np.array_equal(stationary, np.broadcast_to(physical_up[:1], reverse.shape)):
            raise AssertionError("stationarity or independent physical reversal did not match")
        # Exact frame permutation prevents roundoff in the renderer from changing dose.
        sampled_up = np.stack([1. - 2. * sampler.sample(pair[1]) for pair in physical_up])
        sampled_down = np.concatenate((sampled_up[:1], sampled_up[:0:-1]))
        stationary_sample = np.broadcast_to(sampled_up[:1], sampled_up.shape)
        exposure_error = float(np.max(np.abs(sampled_up.sum(axis=0) - sampled_down.sum(axis=0))))
        if exposure_error > 1e-12 or np.max(np.abs(sampled_up - sampled_down)) < .01:
            raise AssertionError("retinal input lost the matched motion contrast")
        varying = np.ptp(sampled_up, axis=0) > 1e-6
        changing_sources.update(np.asarray(list(sources))[mapped][varying])
        prefix = f"phase_{int(phase)}"
        tm = {}
        for condition, scan in {"up": sampled_up, "down": sampled_down, "still": stationary_sample}.items():
            retinal = np.repeat(scan, EXPOSURE_MS, axis=0)
            contrast = np.zeros((ROWS, len(sources)))
            contrast[:, mapped] = np.concatenate((np.repeat(scan[:1], START, axis=0), retinal,
                                                 np.repeat(scan[:1], ROWS - STOP, axis=0)))
            arrays[f"{prefix}_{condition}_retinal"] = contrast
            tm[condition] = source_traces(contrast, families)
        row = {"initial_phase_deg": phase, "retinal_equal_exposure_sum_absolute_error": exposure_error,
               "physical_reverse_max_pixel_error": reverse_error,
               "nonconstant_sources": int(varying.sum()),
               "up_eye_pair_exposure_sha256": [sha256(pair.tobytes()).hexdigest() for pair in physical_up]}
        for label, g in (("ct1_on", .15), ("ct1_off", 0.)):
            row[label], state = direction_assay(tm, paths, g)
            arrays.update({f"{prefix}_{label}_{name}": v for name, v in state.items()})
        phases.append(row)
    out.mkdir(parents=True, exist_ok=False)
    trace_path = out / "traces.npz"
    np.savez_compressed(trace_path, **arrays)
    report = {
        "schema": "mukha.t5-cabin-grating.v1",
        "scope": "physical RGB camera exposures, local Tm/CT1/T5/VS diagnostic",
        "graph_sha256": data["graph_sha256"], "local_slice_sha256": INPUT_SHA,
        "body_sha256": sha256(body.read_bytes()).hexdigest(),
        "asset_manifest_sha256": sha256(assets.read_bytes()).hexdigest(),
        "traces_sha256": sha256(trace_path.read_bytes()).hexdigest(),
        "exposure_ms": EXPOSURE_MS, "pitch_deg": PITCH_DEG, "grating_speed_deg_s": 30.,
        "wavelength_deg": 30., "time_window_ms": [START, STOP], "source_order": list(sources),
        "right_eye_nonconstant_sources": sorted(map(int, changing_sources)),
        "t5_body_order": list(map(int, T5)), "vs_body": 10112, "vs_ticks_per_ms": HOLD_TICKS,
        "ct1_peak_selectivity_passes": {mode: {body_id: sum(row[mode]["t5"][body_id]["passes_direction"]
                                                            for row in phases) for body_id in T5}
                                       for mode in ("ct1_on", "ct1_off")},
        "vs_both_signs_pass_phases": {mode: {window: sum(
            all(value[window]["expected_mean_sign_above_numerical_floor"] for value in row[mode]["vs"].values())
            for row in phases) for window in WINDOWS} for mode in ("ct1_on", "ct1_off")},
        "full_graph_runtime_tested": False, "biological_acceptance": False, "phases": phases,
    }
    (out / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("body", "assets", "slice", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.body, args.assets, args.slice, args.out)
    print(result["ct1_peak_selectivity_passes"], result["vs_both_signs_pass_phases"])


if __name__ == "__main__":
    main()
