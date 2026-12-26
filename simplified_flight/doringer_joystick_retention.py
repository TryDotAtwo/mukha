"""Replay the Döringer Fig. 8B2 baseline and early dark joystick windows.

Source DOI 10.5281/zenodo.21822309, a single versioned public ZIP.
The reader requires HTTP 206, bounds traffic, and uses ZIP CRC validation.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import shlex
from urllib.request import Request, urlopen
import zipfile

import numpy as np


ARCHIVE_URL = (
    "https://zenodo.org/records/21822309/files/Pain%20is%20so%20close%20to%20pleasure%20"
    "the%20same%20%20dopamine%20neurons%20can%20mediate%20%20approach%20and%20avoidance%20"
    "in%20Drosophila.zip?download=1"
)
ARCHIVE_SIZE = 6_661_897_080
PREFIX = "/Figure 8/B_JoyStick/TH_C_AD;TH_D_DBD/Yellow/"
GROUP_FILE = "yellow_results.txt"
AUTHOR_CODE = "THCADTHCDBD_Yellow.R"
AUTHOR_SHA = "e7e298d08d2580729179944c50ca95c9b4dafd595dd6bec9aed380b1974e3149"
COHORT = "vs-DAN"
N = 12_000
PERIOD = N // 10
WINDOWS = {
    "0_to_10_s": ((-20_000, -10_000), (0, 10_000)),
    "10_to_20_s": ((-10_000, 0), (10_000, 20_000)),
}


class ZipRanges(io.RawIOBase):
    def __init__(self):
        self.position = 0
        self.cache = []
        self.transferred = 0
        self.segments = []

    def seek(self, offset, whence=io.SEEK_SET):
        bases = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: ARCHIVE_SIZE}
        self.position = bases[whence] + offset
        return self.position

    def tell(self):
        return self.position

    def read(self, size=-1):
        first = self.position
        if not 0 <= first <= ARCHIVE_SIZE:
            raise ValueError("ZIP position outside source object")
        remaining = ARCHIVE_SIZE - first
        count = remaining if size < 0 else min(remaining, size)
        if count <= 0:
            return b""
        end = first + count
        for offset, data in self.cache:
            if offset <= first and end <= offset + len(data):
                self.position = end
                return data[first - offset : end - offset]
        if self.transferred + count > 16 * 1024**2:
            raise ValueError("Range budget exceeded")
        expected = f"bytes {first}-{end - 1}/{ARCHIVE_SIZE}"
        headers = {"Range": f"bytes={first}-{end - 1}", "Accept-Encoding": "identity"}
        with urlopen(Request(ARCHIVE_URL, headers=headers), timeout=35) as response:
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise ValueError(f"Expected {expected}, received {response.status} {response.headers.get('Content-Range')}")
            data = response.read(count + 1)
        if len(data) != count:
            raise ValueError("Wrong range length")
        self.cache.append((first, data))
        self.segments.append([first, end - 1])
        self.transferred += count
        self.position = end
        return data


def manifest_groups(data):
    groups = defaultdict(list)
    for line in data.decode("utf-8-sig").splitlines():
        fields = shlex.split(line, comments=True)
        if fields:
            name, group = fields
            groups[group].append(name)
    if len(set(groups[COHORT])) != len(groups[COHORT]):
        raise ValueError("Duplicate target session")
    return dict(groups)


def trace(raw):
    lines = raw.decode("utf-8-sig").splitlines()
    header = lines[:37]
    values = np.loadtxt(io.StringIO("\n".join(lines[37:])), delimiter="\t")
    if values.shape != (N, 5) or not np.isfinite(values).all():
        raise ValueError("Unexpected samples or position columns")
    if not np.array_equal(values[:, 0], np.arange(1, N + 1)):
        raise ValueError("Missing or duplicate sample index")
    time_ms = values[:, 1]
    if np.any(np.diff(time_ms) < 0) or time_ms[-1] < 500_000:
        raise ValueError("Unexpected wall-clock timestamp")
    durations = next(line for line in header if line.startswith("duration [s]:")).split()[2:]
    if durations != ["60"] * 10 or not any(re.fullmatch(r"sampling frequency \[Hz\] =\s+20", line) for line in header):
        raise ValueError("Unexpected header schedule")
    modes = [line.split()[1:] for line in header if line.startswith("ExpType:")]
    sides = [line.split()[2:] for line in header if line.startswith("heated side:")]
    header_pi = [[float(item) for item in line.split()[1:]] for line in header if line.startswith("PIs:")]
    if len(modes) != 3 or len(sides) != 3 or len(header_pi) != 3:
        raise ValueError("Missing platform metadata")
    return time_ms, values[:, 2:], list(zip(modes, sides, header_pi, strict=True))


def reconstructed_position_state(position, polarity):
    """Author R script zero hysteresis retains state through a sample of zero."""
    nonzero = np.flatnonzero(position)
    if len(nonzero) == 0:
        return np.full(len(position), polarity < 0)
    last_nonzero_indices = np.maximum.accumulate(np.where(position != 0, np.arange(len(position)), 0))
    right = position[last_nonzero_indices] > 0
    return right if polarity > 0 else ~right


def active(position):
    """Author all_false() requires activity in every sliding 4801-point window."""
    activity = np.abs(position[20:] - position[:-20]) > 0.9
    active_indices = np.flatnonzero(activity)
    latest_left_index = len(position) - 4801
    if not len(active_indices) or active_indices[0] > 4800 or active_indices[-1] < latest_left_index:
        return False
    return bool((np.diff(active_indices) <= 4801).all())


def sign_windows(t, sign, bounds):
    result = {}
    for label, (pre_bounds, post_bounds) in bounds.items():
        pre_times = t[:PERIOD] - t[PERIOD]
        pre = sign[:PERIOD][(pre_times >= pre_bounds[0]) & (pre_times < pre_bounds[1])]
        post_times = t[9 * PERIOD:] - t[9 * PERIOD]
        post = sign[9 * PERIOD:][(post_times >= post_bounds[0]) & (post_times < post_bounds[1])]
        if len(pre) < 100 or len(post) < 100:
            raise ValueError("Too few samples for requested window")
        result[label] = {
            "pre_n": len(pre), "post_n": len(post),
            "pre": float(pre.mean()), "post": float(post.mean()),
            "post_minus_pre": float(post.mean() - pre.mean()),
        }
    return result


def one_platform(time_ms, position, modes, sides, saved_pi):
    if len(sides) != 10 or len(set(sides[1:-1])) != 1 or sides[1] not in ("left", "right"):
        return {"skip_reason": "No fixed source-tagged training stimulation side", "side_labels": sides, "mode_labels": modes}
    if len(modes) != 10 or modes[0] != "Te" or modes[-1] != "Te" or len(set(modes[1:-1])) != 1:
        return {"skip_reason": "Unexpected source-tagged stimulation phases", "side_labels": sides, "mode_labels": modes}
    polarity = 1 if sides[1] == "right" else -1
    state = reconstructed_position_state(position, polarity)
    phase_sample_slices = [slice(max(0, first - 1), first + PERIOD) for first in range(0, N, PERIOD)]
    author_pi = [float(2 * state[window].mean() - 1) for window in phase_sample_slices]
    training = state[PERIOD - 1 : 2 * PERIOD]
    first_switches = int(np.count_nonzero(np.diff(training)))
    exposure_s = float(np.dot(state[PERIOD : 9 * PERIOD - 1], np.diff(time_ms[PERIOD : 9 * PERIOD])) / 1000)
    accepted_before_activity = abs(author_pi[0]) < 1 and first_switches > 1
    signed_position = polarity * np.sign(position)
    return {
        "side": sides[1], "training_mode_label": modes[1],
        "author_qc_included": bool(accepted_before_activity and active(position)),
        "pre_and_training_only_qc_included": bool(accepted_before_activity and active(position[: 9 * PERIOD])),
        "first_training_switches": first_switches,
        "author_full_minute_pi": author_pi,
        "controller_logged_full_minute_pi": saved_pi,
        "reconstructed_stimulated_side_during_training_s": exposure_s,
        "elapsed_to_first_post_sample_s": float((time_ms[9 * PERIOD] - time_ms[0]) / 1000),
        "measured_clock": sign_windows(time_ms, signed_position, WINDOWS),
        "nominal_20hz": sign_windows(np.arange(N) * 50, signed_position, WINDOWS),
    }


def summary(records):
    if not records:
        return {"n_flies": 0, "n_sessions": 0}
    sessions = defaultdict(list)
    for record in records:
        sessions[record["file"]].append(record)
    means = {}
    for clock in ("measured_clock", "nominal_20hz"):
        means[clock] = {}
        for window in WINDOWS:
            vectors = [
                np.array([[fly[clock][window][k] for k in ("pre", "post", "post_minus_pre")] for fly in flies])
                for flies in sessions.values()
            ]
            observed = np.concatenate(vectors).mean(axis=0)
            rng = np.random.default_rng(21822309)
            if len(sessions) > 1:
                draws = rng.integers(0, len(sessions), size=(10_000, len(sessions)))
                counts = np.array([len(group) for group in vectors])
                sums = np.array([group[:, 2].sum() for group in vectors])
                quantiles = np.quantile(sums[draws].sum(axis=1) / counts[draws].sum(axis=1), [0.025, 0.975]).tolist()
            else:
                quantiles = None
            means[clock][window] = {
                "pre_mean": float(observed[0]), "post_mean": float(observed[1]),
                "post_minus_pre_mean": float(observed[2]), "session_bootstrap_95pct": quantiles,
            }
    controller_train = np.array([row["controller_logged_full_minute_pi"][1:-1] for row in records])
    source_train = np.array([row["author_full_minute_pi"][1:-1] for row in records])
    return {
        "n_flies": len(records), "n_sessions": len(sessions), "side_counts": dict(Counter(row["side"] for row in records)),
        "mode_counts": dict(Counter(row["training_mode_label"] for row in records)),
        "exposure_median_s_proxy_only": float(np.median([row["reconstructed_stimulated_side_during_training_s"] for row in records])),
        "median_full_minute_author_pi_pre_and_post": np.median(
            [[row["author_full_minute_pi"][i] for i in (0, -1)] for row in records], axis=0
        ).tolist(),
        "training_pi_controller_vs_author_convention": {
            "median_abs_direct_error": float(np.median(np.abs(controller_train - source_train))),
            "median_abs_error_after_flipping_controller_sign": float(np.median(np.abs(controller_train + source_train))),
        },
        "elapsed_to_first_post_sample_s_minmax": [float(fun([row["elapsed_to_first_post_sample_s"] for row in records])) for fun in (min, max)],
        **means,
    }


def assay():
    reader = ZipRanges()
    records = []
    with zipfile.ZipFile(reader) as archive:
        entries = {x.filename.rsplit("/", 1)[-1]: x for x in archive.infolist() if PREFIX in x.filename}
        groups_raw = archive.read(entries[GROUP_FILE])
        source_raw = archive.read(entries[AUTHOR_CODE])
        if sha256(source_raw).hexdigest() != AUTHOR_SHA:
            raise ValueError("Wrong analysis source")
        groups = manifest_groups(groups_raw)
        names = sorted(groups[COHORT])
        targets = [entries[name] for name in names]
        begin = min(info.header_offset for info in targets)
        last = max(targets, key=lambda info: info.header_offset)
        following = min(info.header_offset for info in archive.infolist() if info.header_offset > last.header_offset)
        reader.seek(begin)
        reader.read(following - begin)
        for name in names:
            raw = archive.read(entries[name])
            time, positions, by_platform = trace(raw)
            for index, (modes, sides, saved_pi) in enumerate(by_platform):
                records.append({
                    "file": name, "platform": index + 1, "sha256": sha256(raw).hexdigest(),
                    **one_platform(time, positions[:, index], modes, sides, saved_pi),
                })
    full_qc = [row for row in records if row.get("author_qc_included")]
    pre_training_qc = [row for row in records if row.get("pre_and_training_only_qc_included")]
    return {
        "scope": "Doringer et al. Fig. 8B2 yellow-light vs-DAN cohort, within-fly behavioral reanalysis",
        "source": {
            "article": "10.7554/eLife.112880.1", "archive": "10.5281/zenodo.21822309",
            "archive_member_prefix": PREFIX, "archive_size": ARCHIVE_SIZE,
            "archive_transferred": reader.transferred, "archive_byte_ranges": reader.segments,
            "group_file": GROUP_FILE, "groups_sha256": sha256(groups_raw).hexdigest(),
            "analysis_source_file": AUTHOR_CODE, "analysis_source_sha256": AUTHOR_SHA,
            "raw_session_counts_from_group_file": {name: len(files) for name, files in groups.items()},
        },
        "timing": "First post sample 10801, after eight training epochs of 1200 samples as assigned by author code and file header. During training controller PI and reconstructed R PI use opposite sign conventions; sign-aligned epoch agreement checks phase indexing. Primary windows from recorded timestamp in milliseconds. Nominal 20 Hz sensitivity computed separately. No independent photodiode channel.",
        "exposure": "A thresholded position-derived estimate within scheduled training epochs. Actual optical pulse delivery not recorded in raw position data. M/M_S are verbatim software mode labels without documented routing in this archive.",
        "controls": "No matched vs-DAN minus ATR latent condition in yellow_results.txt. Other two named groups are heat-sensory genotype. Prior within-fly dark position is the available comparator.",
        "inference_limit": "This estimates early dark target-side posture after an optogenetic population intervention. No DA recording, motor cell recording, dose-matched yoke, localization to PPM2 or any motor synapse, or native thermal conditioning inference.",
        "summaries": {
            "uninterpretable_mode_or_side": [row for row in records if "skip_reason" in row],
            "author_full_trace_qc": summary(full_qc),
            "pre_and_training_only_qc": summary(pre_training_qc),
            "by_mode_author_qc": {
                mode: summary([row for row in full_qc if row["training_mode_label"] == mode])
                for mode in sorted({row["training_mode_label"] for row in full_qc})
            },
        },
        "diagnostic_platform_rows": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = assay()
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summaries"], indent=2))


if __name__ == "__main__":
    main()

