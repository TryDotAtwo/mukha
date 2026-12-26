"""Read the published Ammer Extended Data Fig. 1 VS patch-clamp calibration.

Use only the two pinned members of the DOI ZIP. The author's notebook is read
as a source record, never executed. Figure 2 intervention data are held out.
"""

import argparse
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import loadmat


DOI = "10.12751/g-node.7v3pe6"
ARCHIVE = f"https://doi.gin.g-node.org/{DOI}/10.12751_g-node.7v3pe6.zip"
ARCHIVE_SIZE = 325_606_291
ETAG = '"13685b93-603d12178f587"'
RANGE_BUDGET = 16_000_000
ROOT = "Ext_Data_Fig_1/"
NOTEBOOK = "Analysis_SING_R24E09_ArcLight_Ephys.ipynb"
MAT = "R24E09_ArcLight_SING.mat"
MEMBERS = {
    NOTEBOOK: (127_689, "b032951b5444f015251366f09d31e15ac108de4e20f5a8190144ed5ceec26d56"),
    MAT: (14_899_797, "1c1cbe0c1ddf996f82dfc22a41d9aadd6a27324c6c15b4f01a585328783b9db0"),
}
DT_MS = 0.1
ONSET_INDEX = 10_000
OFFSET_INDEX = 20_000
ANGLES = tuple(range(0, 360, 45))
SOURCE_COLUMNS = (6, 5, 4, 3, 2, 1, 0, 7)
WINDOWS_MS = (
    (0, 25), (25, 50), (50, 100), (100, 200), (200, 500), (500, 1000),
    (0, 1000), (1000, 1100), (1100, 1250), (1250, 1500), (1500, 2000),
)


class ArchiveRanges(io.RawIOBase):
    """Minimal seekable view of the exact published ZIP."""

    def __init__(self):
        self.pos = 0
        self.transferred = 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        origins = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: ARCHIVE_SIZE}
        position = origins[whence] + offset
        if not 0 <= position <= ARCHIVE_SIZE:
            raise OSError("ZIP seek outside pinned object")
        self.pos = position
        return position

    def read(self, count=-1):
        remaining = ARCHIVE_SIZE - self.pos
        count = remaining if count < 0 else min(count, remaining)
        if self.transferred + count > RANGE_BUDGET:
            raise OSError("range budget exceeded")
        if count == 0:
            return b""
        span = f"{self.pos}-{self.pos + count - 1}"
        req = urllib.request.Request(ARCHIVE, headers={"Range": f"bytes={span}", "If-Range": ETAG})
        with urllib.request.urlopen(req, timeout=60) as response:
            if (response.status != 206 or response.headers.get("ETag") != ETAG
                    or response.headers.get("Content-Range") != f"bytes {span}/{ARCHIVE_SIZE}"):
                raise OSError("server did not return the pinned archive range")
            content = response.read(count + 1)
        if len(content) != count:
            raise OSError("incomplete archive range")
        self.pos += count
        self.transferred += count
        return content


def read_source():
    ranged = ArchiveRanges()
    selected = {}
    with zipfile.ZipFile(ranged) as archive:
        for name, (size, digest) in MEMBERS.items():
            member = archive.getinfo(ROOT + name)
            if member.file_size != size:
                raise ValueError(f"size changed for {name}")
            data = archive.read(member)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"SHA-256 changed for {name}")
            selected[name] = data
    notebook = json.loads(selected[NOTEBOOK])
    cells = ["".join(cell["source"]) for cell in notebook["cells"]]
    if any(missing not in cells[cell] for cell, missing in (
        (1, "loadmat('R24E09_ArcLight_SING.mat')"),
        (4, "np.linspace(-1,4,50001)"),
        (4, "[10000:20000,:,:]"),
        (4, "np.roll(R24E09_ArcLight_alldata[:,:,i],+1, axis=1)"),
        (9, "plt.axvspan(0, 1"),
    )):
        raise ValueError("author axis or stimulus window differs")

    fields = loadmat(io.BytesIO(selected[MAT]), verify_compressed_data_integrity=True)
    variables = tuple(sorted(key for key in fields if not key.startswith("__")))
    if variables != ("alldata",):
        raise ValueError(f"unexpected MAT variables {variables}")
    values = fields["alldata"]
    if values.shape != (50_001, 8, 10) or values.dtype != np.float64 or not np.isfinite(values).all():
        raise ValueError("author trace must be finite double with axes time, direction, and cell")
    return values, ranged.transferred


def _time_slice(start_ms, stop_ms):
    return slice(ONSET_INDEX + round(start_ms / DT_MS), ONSET_INDEX + round(stop_ms / DT_MS))


def _vertical_timing(data, sign):
    """Descriptive timing from the cohort-mean stimulus response."""
    bins = sign * data.reshape(-1, 100).mean(axis=1)
    crossed = np.flatnonzero(bins >= 0.5)
    half = np.flatnonzero(bins >= 0.5 * bins.max()) if bins.max() > 0 else []
    peak = int(np.argmax(sign * data))
    return {
        "first_10ms_mean_at_least_0p5mv_bin_start_ms": int(crossed[0] * 10) if len(crossed) else None,
        "first_half_height_10ms_bin_start_ms": int(half[0] * 10) if len(half) else None,
        "native_peak_time_ms": round(peak * DT_MS, 1),
        "native_peak_mv": float(data[peak]),
    }


def calibration_result(values, transferred):
    stimulus = slice(ONSET_INDEX, OFFSET_INDEX)
    aligned = values[:, SOURCE_COLUMNS, :]
    author_mean = values[stimulus].mean(axis=0)
    # Reproduce both source indexing expressions, including the tuning plot's
    # duplicate 360-degree point, and compare the eight unique angles.
    rolled = np.roll(author_mean, 2, axis=0)
    tuning = np.concatenate((rolled, rolled[:1]), axis=0)[::-1][:-1]
    trace = np.roll(values, 1, axis=1)[:, ::-1, :]
    np.testing.assert_array_equal(aligned, trace)
    np.testing.assert_array_equal(author_mean[list(SOURCE_COLUMNS)], tuning)

    baseline = aligned[:ONSET_INDEX].mean(axis=0)
    delta = aligned - baseline
    window_means = {
        f"{start}_{stop}": delta[_time_slice(start, stop)].mean(axis=0)
        for start, stop in WINDOWS_MS
    }
    population = delta[stimulus].mean(axis=2)
    vertical = {}
    for direction, angle, sign in (("up", 90, -1), ("down", 270, 1)):
        index = ANGLES.index(angle)
        cell_means = window_means["0_1000"][index]
        vertical[direction] = {
            "angle_deg": angle,
            "source_column_zero_based": SOURCE_COLUMNS[index],
            "cell_stimulus_means_delta_mv": cell_means.tolist(),
            "cells_with_expected_sign_by_window": {
                name: int(np.count_nonzero(sign * means[index] > 0))
                for name, means in window_means.items()
            },
            "cell_mean_range_delta_mv": [float(cell_means.min()), float(cell_means.max())],
            "timing": _vertical_timing(population[:, index], sign),
        }

    return {
        "schema": "ammer_ext_data_fig1_vs_ephys_calibration_v1",
        "doi": DOI,
        "archive": {"url": ARCHIVE, "bytes": ARCHIVE_SIZE, "etag": ETAG,
                    "range_bytes_read": transferred},
        "members": {ROOT + name: {"bytes": size, "sha256": digest}
                    for name, (size, digest) in MEMBERS.items()},
        "raw_mat_variables": ["alldata"],
        "axes": ["time", "stimulus_direction", "cell"],
        "shape": list(values.shape),
        "time_ms": {"first": -1000, "last": 4000, "dt": DT_MS, "onset": 0, "offset": 1000,
                    "baseline_half_open": [-1000, 0], "stimulus_half_open": [0, 1000]},
        "stimulus": {"kind": "full contrast sine-wave grating", "wavelength_deg": 30,
                     "velocity_deg_per_second": 30, "temporal_frequency_hz": 1},
        "authors_reported_fly_count": 5,
        "cell_count": values.shape[2],
        "animal_id_by_cell": None,
        "analysis_unit": "descriptive cell means; no animal confidence interval",
        "angles_deg": ANGLES,
        "source_columns_zero_based": SOURCE_COLUMNS,
        "direction_alignment_verified": True,
        "baseline_cell_mean_range_mv": [float(baseline.min()), float(baseline.max())],
        "author_stimulus_population_mean_mv": tuning.mean(axis=1).tolist(),
        "baseline_subtracted_population_cell_mean_delta_mv_by_half_open_window_ms": {
            name: means.mean(axis=1).tolist() for name, means in window_means.items()
        },
        "vertical": vertical,
        "figure2_intervention_members_read": [],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.dumps(calibration_result(*read_source()), indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(payload, end="")
    else:
        args.output.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
