"""Replay the verified R1–R6→L3 light step with an independent retinal waveform."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .l3_light_step_check import DT_MS, OFF, ON, reporter_sensitivity, step_response
from .lamina_ort import LaminaOrt
from .resident_lamina_ort_check import PARAMETERS


FIGURE_SHA = "09acf56c0f51cf924649d6762061d4dcaf42ec77238489af7c8ff8f36041cd10"
PARENT_SHA = "4de27761d25f62120e5ad7479d6a7c5840e871e15970c7db033e93184c7e90a9"
EXPERIMENT = "https://doi.org/10.3389/fncir.2016.00019"
REST_MV, MEMBRANE_TAU_MS = -52., 20.


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def bright_wt(bitmap, black_cutoff):
    """Read the black WT mean, excluding the red genotype and the gray envelope."""
    dark = np.asarray(bitmap.convert("RGB")).max(axis=2) < black_cutoff

    def center(x, lo, hi):
        ys = np.flatnonzero(dark[lo:hi, x])
        if not 1 <= ys.size <= 35:
            raise ValueError(f"Unresolved trace at x={x}: {ys.size} dark pixels")
        return lo + float(np.median(ys))

    x = np.arange(1090, 1730)
    y = np.array([center(i, 385 if i < 1245 else 490, 635) for i in x])
    x_on, x_off = 177., 1204.
    t_ms = (x - x_off) * 1000. / (x_off - x_on)
    dark_y = np.mean([center(i, 601, 636) for i in range(81, 168)])
    bright_y = y[(t_ms >= -100.) & (t_ms < 0.)].mean()
    unit_voltage = (dark_y - y) / (dark_y - bright_y)
    return t_ms, unit_voltage, float(dark_y), float(bright_y)


def replay(pre_mv, projection_indices, delay_ticks):
    ort = LaminaOrt(*projection_indices, dt_ms=DT_MS, delay_ticks=delay_ticks,
                    baseline_pre_mv=REST_MV, release_midpoint_mv=REST_MV, **PARAMETERS)
    decay = np.exp(-DT_MS / MEMBRANE_TAU_MS)
    post = np.full(len(ort.target_indices), REST_MV)
    tonic_kick = ort.baseline_delta_mv(post)
    result = np.empty((len(pre_mv), len(post)))
    for tick, sample in enumerate(pre_mv):
        post = REST_MV + (post - REST_MV) * decay
        post += ort.advance(tick, sample, post) - tonic_kick
        result[tick] = post
    return result


def comparisons(voltage, bands):
    values = {}
    for kind, trace in (("point_voltage", voltage), ("ASAP2f_sensitivity", reporter_sensitivity(voltage))):
        early, late = step_response(trace, OFF).mean(axis=1)
        if early <= 0:
            raise ValueError(f"The early step is absent in {kind}")
        ratio = float(late / early)
        values[kind] = {"early_mv_equivalent": float(early), "late_mv_equivalent": float(late),
                        "late_over_early": ratio,
                        "in_l3_data_intervals": {key: lo <= ratio <= hi for key, (lo, hi) in bands.items()}}
    return values


def run(folder, figure):
    parent_path = folder / "result.json"
    if digest(parent_path) != PARENT_SHA or digest(figure) != FIGURE_SHA:
        raise ValueError("The frozen light step or Fig. 4A bytes differ")
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    source = folder / "traces.npz"
    if digest(source) != parent["trace_sha256"]:
        raise ValueError("Light-step traces differ")
    pre_body, post_body, n = np.asarray(parent["l3_r1_r6_projections"], dtype=np.int64).T
    pre_ids, post_ids = np.unique(pre_body), np.unique(post_body)
    columns = np.asarray(parent["readout_bodies"])
    pre_cols = [int(np.flatnonzero(columns == body).item()) for body in pre_ids]
    post_cols = [int(np.flatnonzero(columns == body).item()) for body in post_ids]
    with np.load(source, allow_pickle=False) as trace:
        if (np.any(trace["spikes"][:, pre_cols + post_cols])
                or np.any(trace["point_synapse"][:, post_cols])):
            raise ValueError("The parent has spiking or ordinary current on this isolated path")
        pre = trace["point_voltage"][:, pre_cols]
        post = trace["point_voltage"][:, post_cols]
    model_edges = (np.searchsorted(pre_ids, pre_body), np.searchsorted(post_ids, post_body), n)
    reproduced = replay(pre, model_edges, parent["ort_delay_ticks"])
    max_error = float(np.max(np.abs(post - reproduced)))
    if max_error > 1e-9:
        raise ValueError(f"Archived point trace differs by {max_error:.3g} mV")
    bands = {key: row["bootstrap_95pct"] for key, row in parent["offset_late_over_early_data"].items()}
    model_pre = pre[ON:ON + 10000] - pre[ON - 1000:ON].mean(axis=0)
    retinal_peak = model_pre[:5000].max(axis=0)
    retinal_plateau = model_pre[8000:].mean(axis=0)
    result = {"schema": "mukha.l3-retinal-offset-replay.v1", "reference": EXPERIMENT,
              "source_figure_sha256": FIGURE_SHA, "parent_result_sha256": PARENT_SHA,
              "parent_trace_sha256": parent["trace_sha256"], "graph_sha256": parent["graph_sha256"],
              "program_sha256": digest(Path(__file__)), "exact_path": [len(pre_ids), len(post_ids), len(n)],
              "scope": "isolated conditional replay of the pinned edges, not physiological acceptance",
              "archived_replay_max_abs_mv": max_error,
              "retinal_first_500_ms_peak_mean_mv": float(retinal_peak.mean()),
              "retinal_800_1000_ms_plateau_mean_mv": float(retinal_plateau.mean()),
              "retinal_plateau_over_peak": float(retinal_plateau.mean() / retinal_peak.mean()),
              "dau_wt_group_means_peak_plateau_mv_dim_mid_bright": [[18.62, 12.51], [48.60, 27.28], [51.35, 22.36]],
              "archived_input": comparisons(reproduced, bands), "published_input": {}}
    model_bright = pre[OFF - 1000:OFF].mean(axis=0)
    model_dark = pre[ON - 1000:ON].mean(axis=0)
    t = np.arange(len(pre) - OFF) * DT_MS
    with Image.open(figure) as bitmap:
        for cutoff in (40, 55, 70):
            t_image, relative, dark_y, bright_y = bright_wt(bitmap, cutoff)
            waveform = np.interp(t, t_image, relative)
            changed = pre.copy()
            changed[OFF:] = model_dark[None, :] + waveform[:, None] * (model_bright - model_dark)[None, :]
            response = replay(changed, model_edges, parent["ort_delay_ticks"])
            if reproduced[:OFF].tobytes() != response[:OFF].tobytes():
                raise AssertionError("The source substitution changed the held stimulus before offset")
            result["published_input"][str(cutoff)] = {
                "digitized_time_ms": t_image.tolist(), "digitized_relative_voltage": relative.tolist(),
                "dark_pixel_y": dark_y, "bright_pixel_y": bright_y,
                "comparisons": comparisons(response, bands),
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("figure", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = run(args.parent, args.figure)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
