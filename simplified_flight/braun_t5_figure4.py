"""Rebuild Braun Figure 4 T5c angular endpoints from the pinned Edmond files."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "remote_work/braun_t5_figure4_protocol_20261201.md"
PROTOCOL_SHA = "eea831e92a2b50a5fc3355926f7a69ac859c44e4d6757b37d30de4aaa08c9b96"
EDMOND = "https://edmond.mpg.de/api/access/datafile/"
SOURCES = {
    "ct1": (211436, 2831466, "1c4e290d091b4dbc4d6eb73dc5d59981e0375c6ce1ca6e569018241139461b2a", "data"),
    "rdl": (211434, 2013518, "efaf397c6983795d29343255abca009ce771549d8f72098de9f8260f05138f81", "data"),
    "ct1_author_peaks": (211437, 67710, "9c3eaa764564c59a90490b87db0b991b15b65e132173e5f3dff5009fbafd98a9", "d_norm_eval"),
}
DIRECTION = "rotation [deg]"
ANGLES = np.arange(0, 360, 30)
FLY_KEY = ["genotype", "fly_id"]
METRICS = ("ldir", "nd_normalized", "dsi", "pd_normalized", "pd_deposited", "nd_deposited")


def read_source(spec):
    file_id, size, digest, hdf_key = spec
    with requests.get(EDMOND + str(file_id), timeout=(10, 20), stream=True) as response:
        response.raise_for_status()
        blob = response.raw.read(size + 1)
    if len(blob) != size or sha256(blob).hexdigest() != digest:
        raise ValueError(f"Unexpected Edmond source bytes for {file_id}")

    # Decode only primitive arrays. Pandas fixed-format HDF can contain pickle nodes.
    with h5py.File(BytesIO(blob), "r") as archive:
        group = archive[hdf_key]
        block = group["block0_values"]
        if group["block0_items"][:].tolist() != [b"value"] or block.dtype.kind != "f" or block.shape[1:] != (1,):
            raise ValueError(f"Unexpected deposited response format in {file_id}")
        axes = {}
        for number in range(int(group.attrs["axis1_nlevels"])):
            level = group[f"axis1_level{number}"]
            labels = group[f"axis1_label{number}"][:]
            name = level.attrs["name"].decode("ascii")
            if level.dtype.kind not in "Sfi" or labels.shape != (block.shape[0],):
                raise ValueError(f"Invalid response index {name} in {file_id}")
            if labels.dtype.kind != "i" or np.any(labels < 0) or np.any(labels >= level.size):
                raise ValueError(f"Missing/invalid class codes for {name} in {file_id}")
            values = level[:]
            if values.dtype.kind == "S":
                values = values.astype(str)
            axes[name] = values[labels]
        subset = (
            (axes["roi_id"] == "lo") & (axes["edge_intensity"] == 10)
            & (axes["bg_intensity"] == 200) & (axes["velocity [deg/s]"] == 50)
            & np.isin(axes[DIRECTION], ANGLES)
        )
        selected = {name: values[subset] for name, values in axes.items()}
        selected["value"] = block[:, 0][subset]
        if np.any(np.isinf(selected["value"])) or not np.any(subset):
            raise ValueError(f"Invalid or empty response subset in {file_id}")
        return pd.DataFrame(selected)


def fly_peaks(rows):
    roi_keys = FLY_KEY + [DIRECTION, "time", "roi_index"]
    if rows.duplicated(roi_keys + ["trial"]).any():
        raise ValueError("Ambiguous trial index after stimulus selection")
    per_roi = rows.groupby(roi_keys, sort=False)["value"].mean()
    per_fly = per_roi.groupby(level=roi_keys[:-1], sort=False).mean()
    time = per_fly.index.get_level_values("time")
    return per_fly[(time >= 0.0) & (time <= 6.0)].groupby(
        level=FLY_KEY + [DIRECTION], sort=False
    ).max().unstack(DIRECTION)


def per_fly_metrics(peaks, expected):
    values = peaks.reindex(columns=ANGLES).to_numpy()
    maxima = values.max(axis=1)
    counts = peaks.groupby(level="genotype").size().to_dict()
    if counts != expected or not np.isfinite(values).all() or np.any(maxima <= 0):
        raise ValueError(f"Missing fly, angle, or response peak: {counts}, expected {expected}")
    normalized = values / maxima[:, None]
    pd_index, nd_index = 3, 9
    pd_response, nd_response = normalized[:, pd_index], normalized[:, nd_index]
    if np.any(pd_response + nd_response <= 0):
        raise ValueError("PD + ND nonpositive for a fly")
    ldir = np.abs(normalized @ np.exp(1j * np.deg2rad(ANGLES))) / np.abs(normalized).sum(axis=1)
    return pd.DataFrame({
        "ldir": ldir,
        "nd_normalized": nd_response,
        "dsi": (pd_response - nd_response) / (pd_response + nd_response),
        "pd_normalized": pd_response,
        "pd_deposited": values[:, pd_index],
        "nd_deposited": values[:, nd_index],
        "angular_normalized_peaks": normalized.tolist(),
    }, index=peaks.index).sort_index()


def summarize(scores, treatment, seed):
    ctrl = scores.xs("ctrl").loc[:, list(METRICS)].to_numpy()
    pert = scores.xs(treatment).loc[:, list(METRICS)].to_numpy()
    rng = np.random.Generator(np.random.PCG64(seed))
    ctrl_sample = ctrl[rng.integers(len(ctrl), size=(20000, len(ctrl)))].mean(axis=1)
    pert_sample = pert[rng.integers(len(pert), size=(20000, len(pert)))].mean(axis=1)
    intervals = np.quantile(pert_sample - ctrl_sample, [0.025, 0.975], axis=0).T
    expected_signs = {"ldir": -1, "nd_normalized": 1}
    summary = {}
    for index, metric in enumerate(METRICS):
        control = ctrl[:, index]
        altered = pert[:, index]
        lower, upper = intervals[index]
        row = {
            "ctrl": {"mean": control.mean(), "median": np.median(control), "sd": control.std(ddof=1)},
            treatment: {"mean": altered.mean(), "median": np.median(altered), "sd": altered.std(ddof=1)},
            "treatment_minus_control": altered.mean() - control.mean(),
            "bootstrap_95ci": [lower, upper],
        }
        if metric in expected_signs:
            sign = expected_signs[metric]
            row["expected_direction_supported"] = bool(upper < 0 if sign < 0 else lower > 0)
        summary[metric] = row
    return summary


def assay(name, treatment, control_flies, seed):
    rows = read_source(SOURCES[name])
    peaks = fly_peaks(rows)
    scores = per_fly_metrics(peaks, {"ctrl": control_flies, treatment: 10})
    times = np.sort(rows["time"].unique())
    steps = np.diff(times)
    result = {
        "treatment": treatment, "n_control": control_flies, "n_treatment": 10,
        "recorded_index_seconds": [times.min(), times.max()],
        "median_recorded_time_step_seconds": np.median(steps),
        "response_rows": len(rows),
        "missing_response_samples": int(rows["value"].isna().sum()),
        "contrast": summarize(scores, treatment, seed),
        "per_fly": scores.reset_index().to_dict(orient="records"),
    }
    if name == "ct1":
        source_rows = read_source(SOURCES["ct1_author_peaks"])
        reference = source_rows.pivot(index=FLY_KEY, columns=DIRECTION, values="value")
        recomputed = peaks.div(peaks.max(axis=1), axis=0)
        difference = (reference - recomputed).to_numpy()
        if not np.isfinite(difference).all():
            raise ValueError("The author's CT1 result is missing required fly-angle entries")
        maximum = np.max(np.abs(difference))
        result["ct1_author_peak_crosscheck"] = {
            "fly_angles": difference.size, "max_abs_delta": maximum, "within_1e_8": bool(maximum <= 1e-8)
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sha256(PROTOCOL.read_bytes()).hexdigest() != PROTOCOL_SHA:
        raise ValueError("Read rejected because the frozen protocol changed")
    result = {
        "protocol_sha256": PROTOCOL_SHA,
        "scorer_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "dataset": "10.17617/3.QE3MFT", "dataset_id": 211400, "dataset_version": "1.0",
        "sources": {name: {"url": EDMOND + str(file_id), "size": size, "sha256": digest}
                    for name, (file_id, size, digest, _) in SOURCES.items()},
        "direction_degrees": ANGLES.tolist(), "pd_degrees": 90, "nd_degrees": 270,
        "peak_window_seconds": [0, 6], "speed_degrees_per_second": 50,
        "ct1": assay("ct1", "CT1_hid", 8, 20261201),
        "rdl": assay("rdl", "RNAi", 13, 20261202),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
