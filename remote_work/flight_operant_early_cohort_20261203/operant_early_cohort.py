"""Duration-weighted early no-heat probes in the public Berlin WT cohort."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
from http.client import HTTPException
import json
import math
from pathlib import Path
import random
import re
from statistics import fmean, median
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

import yaml


SOURCE = "https://epub.uni-regensburg.de/54804/1/"
YAML_NAME = "torquetest_twogroups.yml"
YAML_SHA256 = "27e25c27269fd4ec993cb18fc025c80a43ff646936ccddef903ddad91abf8d8b"
SIDES = {"left": 22, "right": 21}
FILENAME = re.compile(r"wtb-(\d+)\.xml\Z")
PERIODS = (5, 6, 12)
WINDOW_START_MS, WINDOW_END_MS = 10_000, 40_000
DURATION_MS = WINDOW_END_MS - WINDOW_START_MS
LONG_GAP_MS = 100
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 20_000, 20261203


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fetch(filename, max_bytes):
    url = SOURCE + filename
    request = Request(url, headers={"User-Agent": "Mukha-Berlin-WT-cohort/1.0"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=25) as response:
                require(response.status == 200 and response.url == url, f"unexpected response {response.status} {response.url}")
                raw = response.read(max_bytes + 1)
                require(0 < len(raw) <= max_bytes, f"invalid response length {len(raw)}")
                advertised = response.headers.get("Content-Length")
                if advertised is not None:
                    require(len(raw) == int(advertised), "truncated HTTP payload")
                return raw
        except HTTPError as error:
            if attempt == 2 or error.code not in (429, 500, 502, 503, 504):
                raise
        except (TimeoutError, URLError, ConnectionError, HTTPException):
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def cohort(raw):
    require(sha256(raw) == YAML_SHA256, "YAML SHA-256 differs from the pinned source")
    source_text = raw.decode("utf-8")
    document = yaml.safe_load(source_text)
    require(document["experiment"]["name"] == "torquelearning_left_right_comparison", "wrong experiment")
    require(document["statistics"]["learning-score"]["data"] == 12, "wrong first final test")
    resources = document["resources"]
    require([group["name"] for group in resources] == list(SIDES), "unexpected resource groups")
    accepted = {}
    for group in resources:
        side = group["name"]
        require(group["description"] == f"punished on {side} turning torque", "wrong side definition")
        require(len(group["data"]) == SIDES[side], f"wrong number of {side} files")
        for filename in group["data"]:
            require(FILENAME.fullmatch(filename) and filename not in accepted, "invalid or duplicate filename")
            accepted[filename] = side

    # YAML comments record excluded runs and acquisition annotations.
    active = {}
    omitted = []
    side = None
    for line in source_text.splitlines():
        if match := re.fullmatch(r"- name: (left|right)", line):
            side = match[1]
        if match := re.fullmatch(r"(\s*#)?\s*- (wtb-\d+\.xml)\s*(?:#\s*(.*))?\s*", line):
            commented, filename, note = match.groups()
            require(side in SIDES, "file annotation outside a declared group")
            if commented:
                omitted.append({"filename": filename, "side": side, "comment": (note or "").strip()})
            else:
                require(accepted.get(filename) == side, "annotation contradicts active YAML")
                active[filename] = (note or "").strip()
    require(active.keys() == accepted.keys(), "active annotations do not cover the YAML resources")
    require(len({item["filename"] for item in omitted}) == len(omitted), "duplicate omitted run")
    require(all(item["filename"] not in active for item in omitted), "run both accepted and omitted")
    return [(name, side, active[name]) for name, side in accepted.items()], omitted


def read_xml(raw, filename, side):
    require(b"<!DOCTYPE" not in raw and b"<!ENTITY" not in raw, "unexpected XML declaration")
    root = ET.fromstring(raw)
    require(root.tag == "DTS_xml", "wrong XML root")
    fly = root.findtext("metadata/fly/name")
    expected_fly = f"wtb-{int(FILENAME.fullmatch(filename)[1]):02d}"
    require(fly == expected_fly, f"metadata fly {fly!r} does not match {expected_fly}")
    require(root.findtext("metadata/fly/description").casefold() == "wild type berlin", "wrong fly strain")
    timestamp = root.findtext("metadata/experiment/dateTime")
    datetime.fromisoformat(timestamp)
    experiment = root.find("metadata/experiment")
    require(experiment.get("type") == "torquemeter", "wrong experiment type")
    require(int(experiment.findtext("sample_rate")) == 60, "unexpected nominal sample rate")

    seq = root.find("sequence")
    sequence = seq.findall("period")
    require(int(seq.get("periods")) == len(sequence) == 17, "invalid period count")
    require([int(period.get("number")) for period in sequence] == list(range(1, 18)), "invalid period IDs")
    for number in range(5, 14):
        period = sequence[number - 1]
        expected_outcome = "1" if number in (7, 8, 10, 11) else "0"
        require(period.findtext("type") == "yt" and period.findtext("duration") == "120", f"wrong period {number} protocol")
        require(period.findtext("outcome") == expected_outcome, f"wrong outcome in period {number}")
        require(period.findtext("contingency") == f"{side}_torque", f"YAML/XML side disagreement in period {number}")

    series = root.find("timeseries")
    descriptor = series.find("CSV_descriptor")
    require([descriptor.findtext(key) for key in ("delimiter", "header", "nullSequence")] == ["tab", "0", "NaN"], "invalid data descriptor")
    columns = [(int(v.get("number")), v.findtext("type"), v.findtext("unit")) for v in series.findall("variables/variable")]
    require(columns == [(1, "time", "ms"), (2, "a_pos", "arb_unit"), (3, "torque", "arb_unit"), (4, "period", "number")], "wrong timeseries columns or units")
    data = series.find("csv_data")
    require(len(data) == 0 and data.text, "missing timeseries table")
    return fly, timestamp, data.text


def measure(series, side):
    starts = {}
    windows = {p: {"covered_ms": 0, "safe_ms": 0, "punished_ms": 0,
                   "nan_torque_ms": 0, "long_gap_ms": 0, "long_gap_signed_ms": 0,
                   "long_gap_known_ms": 0, "max_sample_interval_ms": 0,
                   "n_contributing_intervals": 0} for p in PERIODS}
    previous = None
    terminal_sample = None
    lines = series.strip().splitlines()
    for line_number, line in enumerate(lines, 1):
        try:
            tick, position, torque, index = line.split("\t")
            tick, number = int(tick), int(index) + 1
            if position != "NaN":
                int(position)
            torque = None if torque == "NaN" else int(torque)
        except ValueError as error:
            raise ValueError(f"malformed timeseries row {line_number}") from error
        # Some files log one last sample after the zero-based period counter reaches 17.
        # Only the final row, immediately after the last real phase and with forward time,
        # is accepted outside the declared sequence. It contributes to no window.
        if (line_number == len(lines) and previous is not None and previous[1] == 17
                and number == 18 and tick > previous[0]):
            terminal_sample = {"row": line_number, "time_ms": tick, "xml_period_index": number - 1,
                               "previous_time_ms": previous[0]}
            break
        if previous is None:
            require(tick >= 0 and number == 1, "invalid first time/period")
        elif not (tick > previous[0] and previous[1] <= number <= previous[1] + 1 and number <= 17):
            raise ValueError(f"invalid chronology at timeseries row {line_number}")
        if number not in starts:
            starts[number] = tick
        if previous is not None and number == previous[1] and number in windows:
            left_tick, _, left_torque = previous
            duration = min(tick, starts[number] + WINDOW_END_MS) - max(left_tick, starts[number] + WINDOW_START_MS)
            if duration > 0:
                w = windows[number]
                interval = tick - left_tick
                w["covered_ms"] += duration
                w["n_contributing_intervals"] += 1
                w["max_sample_interval_ms"] = max(w["max_sample_interval_ms"], interval)
                if interval > LONG_GAP_MS:
                    w["long_gap_ms"] += duration
                if left_torque is None:
                    w["nan_torque_ms"] += duration
                else:
                    safe = (left_torque >= 0) == (side == "left")
                    w["safe_ms" if safe else "punished_ms"] += duration
                    if interval > LONG_GAP_MS:
                        w["long_gap_known_ms"] += duration
                        w["long_gap_signed_ms"] += duration if safe else -duration
        previous = tick, number, torque

    for number, w in windows.items():
        w["period_start_ms"] = starts.get(number)
        w["next_period_start_ms"] = starts.get(number + 1)
        w["missing_bracketing_ms"] = DURATION_MS - w["covered_ms"]
        unknown = w["missing_bracketing_ms"] + w["nan_torque_ms"]
        signed = w["safe_ms"] - w["punished_ms"]
        w["pi"] = signed / DURATION_MS if unknown == 0 else None
        signed_without_gaps = signed - w["long_gap_signed_ms"]
        uncertain = unknown + w["long_gap_known_ms"]
        w["pi_bounds_unknown_sign_in_gaps"] = [(signed_without_gaps - uncertain) / DURATION_MS,
                                              (signed_without_gaps + uncertain) / DURATION_MS]
    return windows, terminal_sample


def check_terminal_sample():
    rows = []
    for index in range(17):
        start = index * 120_000
        rows.append(f"{start}\t0\t1\t{index}")
        if index + 1 in PERIODS:
            rows.append(f"{start + WINDOW_END_MS}\t0\t1\t{index}")
    terminal = f"{17 * 120_000}\t0\t-1\t17"
    reference, absent = measure("\n".join(rows), "left")
    with_tail, observed = measure("\n".join([*rows, terminal]), "left")
    require(absent is None and observed["xml_period_index"] == 17 and with_tail == reference
            and with_tail[12]["pi"] == 1, "terminal row changed a scored window")
    conflicting = rows.copy()
    at_probe = conflicting.index(f"{11 * 120_000}\t0\t1\t11")
    conflicting.insert(at_probe + 1, conflicting[at_probe])
    try:
        measure("\n".join([*conflicting, terminal]), "left")
    except ValueError as error:
        require(str(error) == f"invalid chronology at timeseries row {at_probe + 2}", "wrong failing row in core")
    else:
        raise ValueError("terminal row masked conflicting core chronology")


def analyze_record(spec):
    filename, side, author_comment = spec
    row = {"filename": filename, "url": SOURCE + filename, "side": side, "author_comment": author_comment}
    try:
        raw = fetch(filename, 4_000_000)
        row.update({"sha256": sha256(raw), "byte_count": len(raw)})
        fly, timestamp, series = read_xml(raw, filename, side)
        by_period, terminal_sample = measure(series, side)
        row.update({"fly": fly, "experiment_datetime": timestamp, "windows": by_period,
                    "terminal_out_of_sequence_sample": terminal_sample})
        pre, post = by_period[6], by_period[12]
        if pre["pi"] is None or post["pi"] is None:
            row["error"] = "incomplete known-torque duration in period 6 or 12"
        else:
            row["delta_pi"] = post["pi"] - pre["pi"]
            pre_bounds = pre["pi_bounds_unknown_sign_in_gaps"]
            post_bounds = post["pi_bounds_unknown_sign_in_gaps"]
            row["delta_pi_bounds_unknown_sign_in_gaps"] = [post_bounds[0] - pre_bounds[1], post_bounds[1] - pre_bounds[0]]
            period_5 = by_period[5]["pi"]
            row["baseline_delta_pi_5_to_6"] = pre["pi"] - period_5 if period_5 is not None else None
    except (ValueError, OSError, TypeError, AttributeError, HTTPException, ET.ParseError) as error:
        row["error"] = f"{type(error).__name__}: {error}"
    print(filename, side, row.get("error", "paired"), flush=True)
    return row


def describe(rows):
    if not rows:
        return {"n": 0}
    pre = [row["windows"][6]["pi"] for row in rows]
    post = [row["windows"][12]["pi"] for row in rows]
    gain = [row["delta_pi"] for row in rows]
    baseline = [row["baseline_delta_pi_5_to_6"] for row in rows if row["baseline_delta_pi_5_to_6"] is not None]
    n = len(rows)

    def leave_one_out(values):
        if n < 2:
            return None
        total = math.fsum(values)
        missed = [(total - value) / (n - 1) for value in values]
        return [min(missed), max(missed)]

    return {"n": n, "mean_pre_pi": fmean(pre), "mean_post_pi": fmean(post), "mean_delta_pi": fmean(gain),
            "median_delta_pi": median(gain), "n_positive_delta": sum(value > 0 for value in gain),
            "n_negative_delta": sum(value < 0 for value in gain), "n_zero_delta": sum(value == 0 for value in gain),
            "mean_post_pi_leave_one_out_range": leave_one_out(post), "mean_delta_pi_leave_one_out_range": leave_one_out(gain),
            "mean_post_pi_bounds_unknown_sign_in_gaps": [fmean(row["windows"][12]["pi_bounds_unknown_sign_in_gaps"][i] for row in rows) for i in range(2)],
            "mean_delta_pi_bounds_unknown_sign_in_gaps": [fmean(row["delta_pi_bounds_unknown_sign_in_gaps"][i] for row in rows) for i in range(2)],
            "n_baseline_5_to_6": len(baseline), "mean_baseline_delta_pi_5_to_6": fmean(baseline) if baseline else None}


def bootstrap(groups):
    if any(len(rows) < 2 for rows in groups.values()):
        return None
    rng = random.Random(BOOTSTRAP_SEED)
    columns = {side: [(row["windows"][12]["pi"], row["delta_pi"]) for row in rows] for side, rows in groups.items()}
    distributions = {name: [] for name in (*groups, "equal_side_weight", "left_minus_right")}
    for _ in range(BOOTSTRAP_DRAWS):
        estimates = {}
        for side, values in columns.items():
            paired_draw = rng.choices(values, k=len(values))
            post, gain = zip(*paired_draw)
            estimates[side] = fmean(post), fmean(gain)
            distributions[side].append(estimates[side])
        paired_estimates = list(zip(estimates["left"], estimates["right"]))
        distributions["equal_side_weight"].append(tuple((left + right) / 2 for left, right in paired_estimates))
        distributions["left_minus_right"].append(tuple(left - right for left, right in paired_estimates))

    def interval(samples):
        ordered = sorted(samples)
        lo, hi = ((len(ordered) - 1) * p for p in (0.025, 0.975))
        return [ordered[math.floor(lo)], ordered[math.ceil(hi)]]

    return {name: {metric: interval(series) for metric, series in zip(("mean_post_pi", "mean_delta_pi"), zip(*values))}
            for name, values in distributions.items()}


def decision(rows):
    groups = {side: [row for row in rows if row["side"] == side and "error" not in row] for side in SIDES}
    stats = {side: describe(values) for side, values in groups.items()}
    complete = all(len(groups[side]) == expected for side, expected in SIDES.items())
    stats["all_flies"] = describe(groups["left"] + groups["right"])
    if all(groups.values()):
        metrics = ("mean_pre_pi", "mean_post_pi", "mean_delta_pi", "mean_baseline_delta_pi_5_to_6")
        by_metric = {metric: [stats[side][metric] for side in SIDES] for metric in metrics}
        stats["equal_side_weight"] = {metric: fmean(values) if None not in values else None for metric, values in by_metric.items()}
        stats["common_drift_in_signed_raw_torque_pi"] = {metric: (values[0] - values[1]) / 2 if None not in values else None
                                                        for metric, values in by_metric.items()}
    uncertainty = bootstrap(groups)
    gates = {"complete_author_cohort": complete}
    for metric in ("mean_post_pi", "mean_delta_pi"):
        gates[f"{metric}_positive_both_sides"] = all(stats[side].get(metric, 0) > 0 for side in SIDES)
        gates[f"{metric}_equal_side_bootstrap_lower_positive"] = uncertainty is not None and uncertainty["equal_side_weight"][metric][0] > 0
        gates[f"{metric}_positive_each_side_leave_one_out"] = all((stats[side].get(f"{metric}_leave_one_out_range") or [0])[0] > 0 for side in SIDES)
        gates[f"{metric}_positive_each_side_unknown_gap_sign"] = all(stats[side].get(f"{metric}_bounds_unknown_sign_in_gaps", [0])[0] > 0 for side in SIDES)
    verdict = "incomplete_cohort"
    if complete:
        verdict = "side_consistent_early_retention_supported" if all(gates.values()) else "side_consistent_early_retention_not_established"
    return {"verdict": verdict, "criteria": gates, "estimates": stats, "bootstrap_95_percent": uncertainty}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    kaggle_working = Path("/kaggle/working")
    parser.add_argument("--out", required=not kaggle_working.is_dir(), type=Path,
                        default=kaggle_working / "operant_early_cohort.json")
    args = parser.parse_args()
    result = {"schema": "mukha.berlin-wt-operant-early-cohort.v1", "worker_sha256": sha256(Path(__file__).read_bytes()),
              "protocol": {"window_ms_from_first_period_sample": [WINDOW_START_MS, WINDOW_END_MS],
                           "reference_period": 6, "probe_period": 12, "both_outcome_flags": 0,
                           "long_gap_threshold_ms_exclusive": LONG_GAP_MS, "bootstrap_seed": BOOTSTRAP_SEED,
                           "bootstrap_draws": BOOTSTRAP_DRAWS, "nominal_sample_rate_hz": 60},
              "cohort_yaml": {"url": SOURCE + YAML_NAME, "expected_sha256": YAML_SHA256}, "expected_by_side": SIDES}
    started = time.perf_counter()
    try:
        check_terminal_sample()
        raw = fetch(YAML_NAME, 32_000)
        result["cohort_yaml"]["actual_sha256"] = sha256(raw)
        accepted, omitted = cohort(raw)
        result["author_omissions"] = omitted
        with ThreadPoolExecutor(max_workers=8) as pool:
            rows = list(pool.map(analyze_record, accepted))
        result["records"] = rows
        result.update(decision(rows))
    except (ValueError, OSError, HTTPException, yaml.YAMLError) as error:
        result.update({"verdict": "input_error", "error": f"{type(error).__name__}: {error}"})
    result["elapsed_s"] = time.perf_counter() - started
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["verdict"], args.out, flush=True)
    return 2 if result["verdict"] in ("input_error", "incomplete_cohort") else 0


if __name__ == "__main__":
    raise SystemExit(main())
