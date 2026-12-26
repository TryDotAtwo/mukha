"""Score the deposited L3 axon calcium traces on the achromatic staircase."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.stats import spearmanr


SOURCE_SHA = "6c75c0a0d72b57214cc2b1e9ae4a25821b7d09492b84ef1d5c7ebd5b750cd4c7"
AUTHOR_REVISION = "392160a9f7e1336be1cb375cac53055f07620ddf"
SOURCE_DOI = "10.5281/zenodo.6335347"
LEVEL_FRACTION = np.array([0, .25, .50, .75, 1, .75, .50, .25, 0])
SEED = 20261201
EQUIVALENCE_TOLERANCE = .10


def read_source(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("unexpected Ketkar staircase source bytes")
    source = loadmat(BytesIO(raw), simplify_cells=True)["data"]
    traces, ids, stimulus = (source[name] for name in ("responses", "flyIDs", "stimulus"))
    if (source["gen_str"] != "L3" or traces.shape != (140, 901)
            or ids.shape != (140,) or len(np.unique(ids)) != 12
            or stimulus.shape != (901,) or not np.isfinite(traces).all()):
        raise ValueError("unexpected L3, frame or animal layout")
    return traces, ids, stimulus


def observation_windows(stimulus):
    changes = np.r_[0, 1 + np.flatnonzero(np.diff(stimulus)), len(stimulus)]
    if not np.array_equal(stimulus[changes[:-1]], [8, *range(9)]) or changes[1] != 1:
        raise ValueError("unexpected staircase order or leading dark sample")
    recorded_ends = changes[2:]
    nominal_ends = 100 * np.arange(1, 10)
    result = {}
    for name, ends in (("author_nominal", nominal_ends), ("recorded_transitions", recorded_ends)):
        windows = np.column_stack((ends - 22, ends - 1))
        for level, (first, stop) in enumerate(windows):
            if not np.all(stimulus[first:stop] == level):
                raise ValueError("a score window crosses recorded stimulus levels")
        result[name] = windows
    return result


def score(traces, ids, windows):
    rois = np.column_stack([traces[:, first:stop].mean(axis=1) for first, stop in windows])
    animals = np.unique(ids)
    plateaus = np.asarray([rois[ids == animal].mean(axis=0) for animal in animals])
    means = plateaus.mean(axis=0)
    rng = np.random.default_rng(SEED)
    draws = plateaus[rng.integers(0, len(plateaus), (20_000, len(plateaus)))].mean(axis=1)
    full_range = means[[0, 8]].mean() - means[4]
    draw_ranges = draws[:, [0, 8]].mean(axis=1) - draws[:, 4]
    ci_range = np.quantile(draw_ranges, [.025, .975]).tolist()
    # Keep the 0.25, 0.50 and 0.75 comparisons paired within each animal.
    matched_ascending = [1, 2, 3]
    matched_descending = [7, 6, 5]
    history = means[matched_descending] - means[matched_ascending]
    history_boot = draws[:, matched_descending] - draws[:, matched_ascending]
    if full_range > 0 and np.all(draw_ranges > 0):
        scaled = history / full_range
        scaled_boot = history_boot / draw_ranges[:, None]
        simultaneous_radius = np.quantile(np.max(np.abs(scaled_boot - scaled), axis=1), .95)
        band = np.column_stack((scaled - simultaneous_radius, scaled + simultaneous_radius))
        verdict = "unresolved"
        if np.all(np.abs(band) <= EQUIVALENCE_TOLERANCE):
            verdict = "within_tolerance"
        elif np.any((band[:, 0] > EQUIVALENCE_TOLERANCE) | (band[:, 1] < -EQUIVALENCE_TOLERANCE)):
            verdict = "persistent_history_above_tolerance"
        scaled, band = scaled.tolist(), band.tolist()
    else:
        verdict, scaled, band = "no_resolved_reference_range", None, None
    return {
        "fly_count": len(animals),
        "roi_count": len(ids),
        "flies": [{"source_fly_id": int(animal), "roi_count": int(np.sum(ids == animal)),
                   "plateau_delta_f_over_f0": row.tolist()}
                  for animal, row in zip(animals, plateaus, strict=True)],
        "windows_start_and_exclusive_stop": windows.tolist(),
        "mean_plateau_delta_f_over_f0": means.tolist(),
        "sem_plateau_delta_f_over_f0": (plateaus.std(axis=0, ddof=1) / np.sqrt(len(animals))).tolist(),
        "dark_mean_minus_max_irradiance": {"mean": float(full_range), "bootstrap_95_percent": ci_range},
        "matched_plateaus_descending_minus_ascending": {
            "level_fractions": [.25, .50, .75],
            "mean_delta_f_over_f0": history.tolist(),
            "mean_fraction_of_dark_to_bright_range": scaled,
            "simultaneous_bootstrap_95_percent_fractions": band,
            "tolerance_fraction": EQUIVALENCE_TOLERANCE,
            "verdict": verdict,
        },
    }


def analyze(path):
    traces, ids, stimulus = read_source(path)
    windows = observation_windows(stimulus)
    # The author's MATLAB maps the descending labels 5..8 to levels 3..0,
    # then selects negative Spearman correlations in its final analysis block.
    level_index = np.where(stimulus > 4, 8 - stimulus, stimulus)
    author_selected = np.asarray([spearmanr(level_index, trace).statistic < 0 for trace in traces])
    if np.count_nonzero(author_selected) != 103 or len(np.unique(ids[author_selected])) != 12:
        raise ValueError("author selected cohort does not reproduce the Figure 2A counts")
    return {
        "schema": "mukha.ketkar-l3-achromatic-staircase.v1",
        "source_data_doi": SOURCE_DOI,
        "source_member": "Fig2/data/L3_staircaseStim.mat",
        "source_sha256": SOURCE_SHA,
        "author_code_revision": AUTHOR_REVISION,
        "analysis_source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "observation": "processed terminal calcium dF/F at 10 Hz interpolation",
        "maximum_photons_per_photoreceptor_per_second": 217_000,
        "stimulus_level_fraction": LEVEL_FRACTION.tolist(),
        "bootstrap": {"unit": "fly", "replicates": 20_000, "seed": SEED},
        "all_rois_author_windows": score(traces, ids, windows["author_nominal"]),
        "all_rois_recorded_windows": score(traces, ids, windows["recorded_transitions"]),
        "author_negative_correlation_rois": score(traces[author_selected], ids[author_selected],
                                                 windows["author_nominal"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.source)
    args.out.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
