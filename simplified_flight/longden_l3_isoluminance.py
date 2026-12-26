"""Read the frozen Longden Figure 5 lamina benchmark from the official workbook."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter


PROJECT = Path(__file__).resolve().parents[1]
PROTOCOL = PROJECT / "remote_work/longden_l3_isoluminance_protocol_20261201.md"
PROTOCOL_SHA256 = "40881e0d42fa135ec810df8672af2df4afb88e52eebab15c082f78b8ad17304a"
WORKBOOK = PROJECT / "remote_work/longden_l3_official_workbook_20261201.xlsx"
SOURCE_URL = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-023-43566-8/"
    "MediaObjects/41467_2023_43566_MOESM4_ESM.xlsx"
)
SOURCE_SHA256 = "25e99529e2f4a7961c29bcb9962bf886b68b74d50a8def0cd2a81ece7d493d68"
SOURCE_BYTES = 8_710_127
SEED = 20261201
REPLICATES = 20_000
GROUPS = (
    ("L1", slice(0, 7), 10, 40),
    ("L2", slice(10, 18), 10, 39),
    ("L3", slice(19, 25), 9, 25),
)


def source_bytes(path):
    """Bound each read and verify exact publisher bytes before opening cells."""
    if path is None:
        stream = urlopen(SOURCE_URL, timeout=30)
    else:
        stream = path.open("rb")
    with stream:
        data = stream.read(SOURCE_BYTES + 1)
    if len(data) != SOURCE_BYTES or sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("Longden workbook size or SHA-256 differs from the frozen protocol")
    return data


def specimen_groups(sheet):
    """Read the complete plotted cohorts, with ROIs linked to workbook fly labels."""
    title, headers, *rows = sheet.values
    cohorts = {}
    for name, columns, expected_flies, expected_rois in GROUPS:
        if name not in title or headers[columns][:2] != ("Fly #", "Mean ROI UV isoluminance"):
            raise ValueError(f"Unexpected {name} Figure 5f header")
        mean_column = get_column_letter(columns.start + 2)
        flies = []
        for row_number, row in enumerate(rows, 3):
            fly, mean, *roi_cells = row[columns]
            rois = [value for value in roi_cells if value is not None]
            if fly is None and mean is None and not rois:
                continue
            values = np.array([mean, *rois], dtype=float)
            if (
                type(fly) is not int or not rois
                or not np.all(np.isfinite(values) & (values >= 0) & (values <= 15))
                or not np.isclose(mean, np.mean(rois), rtol=0, atol=1e-12)
            ):
                raise ValueError(f"Malformed {name} group or inconsistent ROI mean on row {row_number}")
            flies.append({
                "fly_number_within_group": fly,
                "mean_source_cell": f"{mean_column}{row_number}",
                "mean_roi_isoluminance_uv_step": mean,
                "roi_isoluminance_uv_steps": rois,
            })
        n_rois = sum(len(fly["roi_isoluminance_uv_steps"]) for fly in flies)
        if [fly["fly_number_within_group"] for fly in flies] != list(range(1, expected_flies + 1)):
            raise ValueError(f"Missing or repeated {name} fly numbers")
        if n_rois != expected_rois:
            raise ValueError(f"Unexpected {name} ROI count: {n_rois}")
        response = np.array([fly["mean_roi_isoluminance_uv_step"] for fly in flies])
        sd = float(response.std(ddof=1))
        cohorts[name] = {
            "flies": flies,
            "n_flies": len(flies),
            "n_rois": n_rois,
            "mean_uv_step": float(response.mean()),
            "sd_uv_steps": sd,
            "sem_uv_steps": sd / np.sqrt(len(flies)),
        }
    return cohorts


def response_curves(workbook):
    title, units, headers, *rows = workbook["Figure 5e"].values
    if headers[0] != "UV Intensity" or [row[0] for row in rows] != list(range(16)):
        raise ValueError("Unexpected Figure 5e UV intensity grid")
    curves = {}
    for index, (name, *_expected) in enumerate(GROUPS):
        column = 1 + 2 * index
        if (title[column], units[column], headers[column:column + 2]) != (name, "DF/F0", ("Mean", "S.E.M.")):
            raise ValueError(f"Unexpected Figure 5e header for {name}")
        curve = np.array([row[column:column + 2] for row in rows], dtype=float)
        if not np.all(np.isfinite(curve)) or np.any(curve[:, 1] < 0):
            raise ValueError(f"Invalid Figure 5e data for {name}")
        curves[name] = {"mean": curve[:, 0].tolist(), "fly_sem": curve[:, 1].tolist()}
    return {"uv_projector_steps": list(range(16)), "normalized_delta_f_over_f0": curves}


def observation_frames(workbook):
    common_time = None
    results = {}
    for name, *_expected in GROUPS:
        title, levels, units, headers, *rows = workbook[f"Figure 5d {name}"].values
        if (title[0], title[1], headers[0]) != ("Figure 5d", name, "Time (s)"):
            raise ValueError(f"Unexpected Figure 5d header for {name}")
        if [level.strip().upper() for level in levels[1::2]] != [f"UV = {step}" for step in range(16)]:
            raise ValueError(f"Unexpected Figure 5d UV steps for {name}")
        if any(unit != "DF/F0" for unit in units[1::2]):
            raise ValueError(f"Unexpected Figure 5d response units for {name}")
        table = np.array(rows, dtype=float)
        time = table[:, 0]
        intervals = np.diff(time)
        if not np.all(np.isfinite(table)) or not np.allclose(intervals, 1 / 6.147, rtol=0, atol=1e-12):
            raise ValueError(f"Incomplete or incorrectly sampled Figure 5d time courses for {name}")
        if common_time is not None and not np.array_equal(time, common_time):
            raise ValueError("Figure 5d time grid differs across genotypes")
        common_time = time
        two_frames = table[time >= 1.0][:2]
        results[name] = {
            "delta_f_over_f0_fly_mean_by_frame_and_uv_step": two_frames[:, 1::2].tolist(),
            "delta_f_over_f0_fly_sem_by_frame_and_uv_step": two_frames[:, 2::2].tolist(),
        }
    return {
        "display_onset_s": 0,
        "expansion_end_s": 1,
        "fixed_green_returns_s": 2,
        "fly_baseline_window_s": [-1.5, 0],
        "all_plotted_frame_times_s": common_time.tolist(),
        "two_post_expansion_frame_times_s": common_time[common_time >= 1.0][:2].tolist(),
        "response_at_both_frames": results,
    }


def contrast_result(groups):
    rng = np.random.Generator(np.random.PCG64(SEED))
    sampling = {}
    for name, group in groups.items():
        values = [fly["mean_roi_isoluminance_uv_step"] for fly in group["flies"]]
        sampling[name] = rng.choice(values, (REPLICATES, len(values)), replace=True).mean(axis=1)
    results = {}
    for comparator in ("L1", "L2"):
        interval = np.percentile(sampling["L3"] - sampling[comparator], [2.5, 97.5])
        results[f"L3_minus_{comparator}"] = {
            "mean_difference_uv_steps": groups["L3"]["mean_uv_step"] - groups[comparator]["mean_uv_step"],
            "marginal_bootstrap_95_percent_uv_steps": interval.tolist(),
            "interval_below_zero": bool(interval[1] < 0),
        }
    return results


def analyze(data):
    workbook = load_workbook(BytesIO(data), read_only=True, data_only=True, keep_links=False)
    try:
        groups = specimen_groups(workbook["Figure 5f"])
        return {
            "article_doi": "10.1038/s41467-023-43566-8",
            "source_url": SOURCE_URL,
            "source_sha256": SOURCE_SHA256,
            "source_bytes": SOURCE_BYTES,
            "protocol_sha256": PROTOCOL_SHA256,
            "analysis_code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "statistical_unit": "fly (within-genotype workbook label; no global specimen ID)",
            "primary_contrast": "L3_minus_L1",
            "bootstrap": {"rng": "PCG64", "seed": SEED, "replicates": REPLICATES},
            "figure_5f": {"groups": groups, "contrasts": contrast_result(groups)},
            "figure_5e": response_curves(workbook),
            "figure_5d": observation_frames(workbook),
            "observation": {
                "indicator": "jRGECO1a",
                "indicator_source": "Longden et al. 2023, Table 2, Figure 5b/d-f genotypes",
                "flylight_drivers": {"L1": "SS03696", "L2": "SS00801", "L3": "SS00695"},
                "protocol_erratum": "The frozen plan misnamed the calcium indicator as GCaMP. Its estimands and inclusion are unchanged.",
            },
            "scope": "adult female typed population jRGECO1a assay; no native fit, mV, site sign or blue determination",
        }
    finally:
        workbook.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=WORKBOOK if WORKBOOK.is_file() else None)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if sha256(PROTOCOL.read_bytes()).hexdigest() != PROTOCOL_SHA256:
        raise ValueError("Longden analysis plan differs from the pre-response freeze")
    output = json.dumps(analyze(source_bytes(args.source)), indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
