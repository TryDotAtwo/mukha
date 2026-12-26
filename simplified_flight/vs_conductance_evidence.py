"""Summarize the author arrays for Fig. 7's measured VS responses."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.stats import wilcoxon

from simplified_flight.vs_evidence import ARCHIVE, ARCHIVE_SIZE, DOI, ETAG, ArchiveRanges


ROOT = "Figure_7/VS ephys/"
WINDOW = slice(300, 600)
NOTEBOOKS = {
    "conductance": ("Conductance analysis", "VS_cells_ephys_conductance.ipynb",
                    "a610e47d6931942a206c706fbbdf4657749a21e517e0a127680af81b3812953a"),
    "voltage": ("Voltage analysis", "VS_cells_ephys_voltages.ipynb",
                "8404bfb86fb14795128acd492cd2fc8d7bd2037d52ff68a1831f3fb0a39033fb"),
}
TM = {"local_TM": "TM_all", "global_TM": "TM_Split12_all"}
PURE_CONDUCTANCE = {"local_PM": "PM_all", "global_PM": "PM_Split12_all",
                    "global_PM_swapped": "PM_Split12_all_sw1"}
PURE_VOLTAGE = {"local_PM": "PM_all", "global_PM": "PM_Split12_all"}
CONTRASTS = {
    "global_TM_minus_local_TM": ("global_TM", "local_TM"),
    "local_PD_plus_ND_minus_local_TM": ("local_PD_plus_ND", "local_TM"),
    "global_PD_plus_ND_minus_global_TM": ("global_PD_plus_ND", "global_TM"),
    "local_ND_minus_local_PD": ("local_ND", "local_PD"),
    "global_ND_minus_global_PD": ("global_ND", "global_PD"),
}


def summarize(archive, kind, prefix, points, end, units):
    directory, filename, digest = NOTEBOOKS[kind]
    path = f"{ROOT}{directory}/"
    notebook = archive.read(path + filename)
    if hashlib.sha256(notebook).hexdigest() != digest:
        raise ValueError(f"author notebook changed: {filename}")
    code = "\n".join(
        "".join(cell.get("source", []))
        for cell in json.loads(notebook)["cells"]
        if cell["cell_type"] == "code"
    )
    if "[300:600" not in code or "axvspan(3, 6" not in code:
        raise ValueError(f"author window changed: {filename}")
    conductance = kind == "conductance"
    if conductance and ("[0, 0.0002, 0.0004]" not in code or "[0.0, 0.2, 0.4]" not in code):
        raise ValueError("author conductance display conversion changed")
    names = {**TM, **(PURE_CONDUCTANCE if conductance else PURE_VOLTAGE)}
    read_members = {path + filename: {"bytes": len(notebook), "sha256": digest}}
    arrays = {}
    for name, stem in names.items():
        member = f"{path}{prefix}_{stem}_sub.npy"
        raw = archive.read(member)
        array = np.load(io.BytesIO(raw), allow_pickle=False)
        shape = (points, 16, 2) if "PM" in name else (points, 16)
        if array.shape != shape or array.dtype != np.dtype("<f8") or not np.isfinite(array[WINDOW]).all():
            raise ValueError(f"unexpected shape, dtype or nonfinite author window: {member}")
        arrays[name] = array
        read_members[member] = {
            "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(), "shape": list(shape),
            "nonfinite_count_outside_author_window": int(np.count_nonzero(~np.isfinite(array))),
        }
    if conductance:
        arrays["global_PM"] = (arrays["global_PM"] + arrays.pop("global_PM_swapped")) / 2
    for scheme in ("local", "global"):
        pure = arrays.pop(f"{scheme}_PM")
        arrays[f"{scheme}_ND"] = pure[:, :, 0]
        arrays[f"{scheme}_PD"] = pure[:, :, 1]
        if conductance:
            arrays[f"{scheme}_PD_plus_ND"] = pure[:, :, 0] + pure[:, :, 1]
    raw_to_display = 1000 if conductance else 1
    values = {key: trace[WINDOW].mean(axis=0) * raw_to_display for key, trace in arrays.items()}
    report = {
        "units": units,
        "raw_to_display_scale": raw_to_display,
        "display_linspace_time_s": {"start": 0, "end": end, "samples": points},
        "conditions": {name: {"mean": float(cells.mean()), "per_cell": cells.tolist()}
                       for name, cells in values.items()},
        "within_cell_contrasts": {
            name: {"mean": float((values[a] - values[b]).mean()),
                   "n_cells_positive": int(np.count_nonzero(values[a] > values[b])),
                   "paired_wilcoxon_two_sided_p": float(wilcoxon(values[a], values[b]).pvalue)}
            for name, (a, b) in CONTRASTS.items() if a in values and b in values
        },
    }
    return read_members, report


def read_fig7():
    source = ArchiveRanges()
    with zipfile.ZipFile(source) as archive:
        g_members, g = summarize(archive, "conductance", "Rinput", 799, 7.99, "nS")
        v_members, v = summarize(archive, "voltage", "voltage", 795, 7.95, "mV")
    mean = {key: stats["mean"] for key, stats in g["conditions"].items()}
    total_ratio_local = mean["local_ND"] / mean["local_PD"]
    total_ratio_global = mean["global_ND"] / mean["global_PD"]
    contact_ratio = 2065 / 239
    return {
        "schema": "ammer_fig7_vs_somatic_input_conductance_v1",
        "article_doi": "10.1038/s41593-023-01443-z", "data_doi": DOI,
        "archive": {"url": ARCHIVE, "size_bytes": ARCHIVE_SIZE, "etag": ETAG,
                    "bytes_read_in_ranges": source.transferred},
        "members": {**g_members, **v_members},
        "author_window_samples_zero_based_half_open": [WINDOW.start, WINDOW.stop],
        "author_plot_shaded_seconds": [3, 6],
        "stimulus": {
            "velocity_deg_per_s": 30, "duration_s_in_article": 5, "gaussian_dots": 300,
            "dot_sigma_deg": 4, "michelson_contrast": 0.92,
            "local_TM": "Half the dots move in PD and half in ND throughout the screen.",
            "global_TM": "Upper and lower halves move in opposing directions; average of complementary layouts.",
            "PM": "Column 0 ND, column 1 PD. Only half the dots move for pure direction. Average the two split layouts.",
        },
        "cohort": {"n_VS_cells": 16, "n_flies": None, "cell_to_fly": None,
                   "paired_within_observable": True, "recorded_intervention": None},
        "measurement": {"conductance": "Baseline-subtracted total somatic input conductance from the inverse slope of voltage versus injected holding current.",
                        "holding_currents_pA": [-200, -150, -100, -50, 0]},
        "observables": {"conductance": g, "voltage": v},
        "ratios_of_population_means": {
            "global_TM_over_local_TM": mean["global_TM"] / mean["local_TM"],
            "local_TM_over_local_sum_PD_ND": mean["local_TM"] / mean["local_PD_plus_ND"],
            "global_TM_over_global_sum_PD_ND": mean["global_TM"] / mean["global_PD_plus_ND"],
            "local_ND_over_PD": total_ratio_local, "global_ND_over_PD": total_ratio_global,
        },
        "author_ext_data_fig3c_model_based_unitary_ratio": {
            "assumed_VS_contact_count_exc": 2065, "assumed_VS_contact_count_inh": 239,
            "local_gi_over_ge": total_ratio_local * contact_ratio,
            "global_gi_over_ge": total_ratio_global * contact_ratio,
            "interpretation": "Two population point estimates using the hemibrain contact ratio and pure-direction separation. They do not identify effective pre-to-post rates or a per-pair gi/ge range in MaleCNS.",
        },
        "held_out": "Figure 2 numerical data not read.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(read_fig7(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
