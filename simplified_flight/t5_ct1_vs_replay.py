"""Replay pinned local CT1/T5 voltages through the existing signed VS fixture."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from . import lamina_ort
from . import t5_vs_opponency as vs


SOURCE = (Path(__file__).resolve().parents[1] /
          "remote_work/kaggle_t5_ct1_local_20261130_v1_output")
TRACE_SHA = "b7c169fdd8555d018a11b7934a9720929b67671b7e0a417ed3bec02a37651a47"
REPORT_SHA = "61a3e0d70043fb8fb1d7992f40ce70e2a479e3491194d1d6a87a55ed30163cbd"
T5_IDS = (vs.T5C_TO_LPI[0], vs.T5D_TO_VS[0])
PROFILES = ("active", "half_ct1", "no_ct1")
DIRECTIONS = ("up", "down")
SIGNS = {"up": -1, "down": 1}
SOURCE_DT_MS = 1
SOURCE_ROWS = 921
SCAN_MS = (200, 721)
CONTRAST_FLOOR = 1e-12
VOLTAGE_FLOOR_MV = 1e-10
HOLD_TICKS = 10


def _pinned(path, sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"unexpected SHA-256 for {path.name}")
    return data


def _array(archive, name, shape):
    a = archive[name]
    if a.shape != shape or a.dtype != np.float64 or not np.isfinite(a).all():
        raise ValueError(f"invalid saved CT1 array {name}")
    return a


def read_source(directory):
    report = json.loads(_pinned(directory / "ct1_motion_result.json", REPORT_SHA))
    if (report["graph_sha256"] != vs.GRAPH_ID or report["rate_hz"] != 1000 / SOURCE_DT_MS or
            vs.DT_MS * HOLD_TICKS != SOURCE_DT_MS):
        raise ValueError("CT1, graph or VS clock differs")
    windows, probes = {}, {}
    payload = _pinned(directory / "ct1_motion_traces.npz", TRACE_SHA)
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        for direction in DIRECTIONS:
            contrast = _array(archive, f"contrast_{direction}", (SOURCE_ROWS, len(report["source_order"])))
            lit = np.flatnonzero(np.any(np.abs(contrast) > CONTRAST_FLOOR, axis=1))
            if not len(lit) or lit[0] < SCAN_MS[0] or lit[-1] >= SCAN_MS[1]:
                raise ValueError(f"enrolled optical contrast outside the saved scan for {direction}")
            windows[direction] = (int(lit[0]), int(lit[-1]) + 1)
            for profile in PROFILES:
                a = np.column_stack([_array(archive, f"v_{body}_{profile}_{direction}", (SOURCE_ROWS,))
                                     for body in T5_IDS])
                if np.any(a[:SCAN_MS[0]]) or np.any(a[:lit[0]]):
                    raise ValueError(f"saved T5 traces lack a gray baseline for {direction}, {profile}")
                probes[profile, direction] = a
    return report, windows, probes


def replay(t5_delta_mv, *, lpi_to_vs):
    """Use causal zero-order hold. Source row k is the end of its 1-ms update."""
    step_samples = np.vstack((np.zeros((1, 2)), t5_delta_mv))
    held = np.repeat(vs.REST_MV + step_samples, HOLD_TICKS, axis=0)
    model = vs.T5VsOpponency()
    return np.asarray([model.advance(c, d, lpi_to_vs=lpi_to_vs) for c, d in held]) - vs.REST_MV


def _measure(voltage, window_ms, sign):
    start, stop = window_ms
    segment = voltage[start * HOLD_TICKS:stop * HOLD_TICKS]
    if len(segment) != (stop - start) * HOLD_TICKS or not len(segment):
        raise ValueError(f"incomplete replay measurement window {window_ms}")
    mean = float(segment.mean())
    return {
        "window_ms": window_ms,
        "mean_delta_mv": mean,
        "expected_signed_mean_mv": sign * mean,
        "range_delta_mv": [float(segment.min()), float(segment.max())],
        "expected_mean_sign_above_numerical_floor": sign * mean > VOLTAGE_FLOOR_MV,
    }


def check(directory):
    report, windows, probes = read_source(directory)
    gray = replay(np.zeros((99, 2)), lpi_to_vs=True)
    if np.any(gray):
        raise AssertionError("adapted constant-gray probe moved the VS fixture")
    result = {}
    for profile in PROFILES:
        result[profile] = {}
        for direction in DIRECTIONS:
            onset, end = windows[direction]
            intervals = {
                "50_100ms_after_enrolled_optical_onset": (onset + 50, onset + 100),
                "whole_enrolled_optical_exposure": (onset, end),
                "whole_displayed_scan": SCAN_MS,
            }
            stimulus = probes[profile, direction]
            full = replay(stimulus, lpi_to_vs=True)
            cut = replay(stimulus, lpi_to_vs=False)
            if not np.array_equal(full[:, 0], cut[:, 0]):
                raise AssertionError("LPi cut changed the upstream LPi trace")
            if np.any(full[:onset * HOLD_TICKS]) or np.any(cut[:onset * HOLD_TICKS]):
                raise AssertionError("VS fixture moved before the enrolled optical onset")
            result[profile][direction] = {
                "lpi_max_delta_mv": float(full[:, 0].max()),
                "lpi_cut_max_abs_changes_in_vs_mv": float(np.max(np.abs(full[:, 1] - cut[:, 1]))),
                "lpi_upstream_unchanged_by_cut": True,
                "lpi_on": {k: _measure(full[:, 1], w, SIGNS[direction]) for k, w in intervals.items()},
                "lpi_cut": {k: _measure(cut[:, 1], w, SIGNS[direction]) for k, w in intervals.items()},
            }
    paired = {profile: {
        measurement: all(result[profile][d]["lpi_on"][measurement]["expected_mean_sign_above_numerical_floor"]
                         for d in DIRECTIONS)
        for measurement in result[profile]["up"]["lpi_on"]
    } for profile in PROFILES}
    return {
        "scope": "offline_ct1_local_t5_voltages_to_standalone_vs",
        "ct1_trace_sha256": TRACE_SHA,
        "ct1_report_sha256": REPORT_SHA,
        "model_module_sha256": {module.__name__: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                                for module in (vs, lamina_ort)},
        "graph_sha256": vs.GRAPH_ID,
        "t5_bodies_in_input_order": T5_IDS,
        "ct1_median_profile": {"length_um": 5, "tau_ms": 20, "relative_g_active": 0.15,
                               "relative_g_half": 0.075, "relative_g_off": 0},
        "stimulus": {"kind": "local moving dark horizontal stripe", "width_deg": report["screen_stripe_width_deg"],
                     "speed_deg_per_s": report["speed_deg_per_s"], "displayed_scan_ms": SCAN_MS,
                     "enrolled_optical_exposure_half_open_ms": windows, "contrast_floor": CONTRAST_FLOOR},
        "source_update_ms": SOURCE_DT_MS,
        "vs_tick_ms": vs.DT_MS,
        "timestamp_convention": "after integration at 1 ms, source row k is held in [k+1,k+2) ms",
        "numerical_mean_sign_floor_mv": VOLTAGE_FLOOR_MV,
        "gray_control_duration_ms": len(gray) * vs.DT_MS,
        "gray_control_max_abs_delta_mv": float(np.abs(gray).max()),
        "both_expected_direction_signs_by_profile_and_window": paired,
        "arms": result,
        "biological_acceptance": False,
        "scope_limit": ("The saved stripe differs from the Ammer wide-field grating. "
                        "The four-cell fixture uses the existing engineering parameters. "
                        "The output is a local open-loop numerical result."),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=SOURCE)
    options = parser.parse_args()
    print(json.dumps(check(options.source), indent=2, allow_nan=False))
