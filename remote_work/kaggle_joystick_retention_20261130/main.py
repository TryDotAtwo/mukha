"""Read and score the two complete predeclared Döringer Joystick cohorts."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import SEEK_CUR, SEEK_END
import json
from pathlib import Path
import re
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np


FILENAME = "Pain is so close to pleasure the same  dopamine neurons can mediate  approach and avoidance in Drosophila"
URL = f"https://zenodo.org/api/records/21822309/files/{quote(FILENAME + '.zip', safe='')}/content"
SIZE = 6_661_897_080
REGIONS = ((6_661_478_126, SIZE - 1), (5_049_845_705, 5_049_846_776),
           (5_023_318_039, 5_026_632_326), (5_045_721_954, 5_049_387_372))
PREFIX = FILENAME + "/Figure 6/B_joystick_rescreen/"
GROUPS = {"Gr28bd;TrpA1": (19, 2_892_840), "Gr28bd;TrpA1(Co)": (18, 2_846_394)}
MANIFEST_SHA = "069fbd45b77694a6c21d6657af6d529b5796c811bf76e59a965811e9978715a7"
RELATIVE_WINDOW = (10., 40.)
NEUTRAL_BAND = 0.2


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def get_range(pair):
    start, end = pair
    count = end - start + 1
    request = Request(URL, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity",
                                    "User-Agent": "Mukha Joystick Evidence/1.0"})
    with urlopen(request, timeout=25) as response:
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
            raise ValueError(f"Zenodo did not serve exact HTTP 206 for {start}-{end}")
        data = response.read(count + 1)
        if len(data) != count:
            raise ValueError(f"Wrong byte count for {start}-{end}: {len(data)}")
    print(f"HTTP 206 bytes {start}-{end}/{SIZE}", flush=True)
    return start, data


class SparseZip:
    """Allow ZipFile to seek over the archive, and read only the fixed ranges."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.pos = 0

    def seek(self, offset, whence=0):
        base = {0: 0, SEEK_CUR: self.pos, SEEK_END: SIZE}[whence]
        target = base + offset
        if not 0 <= target <= SIZE:
            raise OSError(f"Invalid seek: {target}")
        self.pos = target
        return target

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def read(self, count=-1):
        end = SIZE if count < 0 else min(SIZE, self.pos + count)
        if end == self.pos:
            return b""
        for start, chunk in self.chunks:
            if start <= self.pos and end <= start + len(chunk):
                data = chunk[self.pos-start:end-start]
                self.pos = end
                return data
        raise OSError(f"Requested unapproved range {self.pos}-{end - 1}")


def member_manifest(archive):
    raw = archive.read(PREFIX + "rescreen.txt")
    if digest(raw) != MANIFEST_SHA:
        raise ValueError("Group manifest differs")
    selected = {key: [] for key in GROUPS}
    for line in raw.decode().splitlines():
        fields = line.split("#", 1)[0].split()
        if len(fields) != 2 or fields[1] not in selected:
            continue
        file, group = fields
        if Path(file).name != file or not file.endswith(".dat"):
            raise ValueError(f"Unexpected filename {file}")
        selected[group].append(archive.getinfo(PREFIX + file))
    for group, infos in selected.items():
        actual = len({i.filename for i in infos}), sum(i.compress_size for i in infos)
        if len(infos) != actual[0] or actual != GROUPS[group]:
            raise ValueError(f"Archive group mismatch for {group}: {actual}, {len(infos)} rows")
    return selected


def read_trace(raw):
    header, body = [], []
    for line in raw.decode("latin-1").splitlines():
        values = line.split()
        if values and values[0].isdigit():
            if len(values) != 5:
                raise ValueError("Trace row does not have five columns")
            body.append(values)
        elif not body:
            header.append(line)
    if not body:
        raise ValueError("No numeric trace data")
    declared = {}
    channel = None
    for line in header:
        platform = re.match(r"Platform\s+([123]):", line)
        if platform:
            channel = int(platform[1])
            declared[channel] = {}
        if line.startswith("ExpType:"):
            declared[channel]["phases"] = line.split()[1:]
        if line.startswith("heated side:"):
            declared[channel]["sides"] = line.split()[2:]
    duration = next((line.split(":", 1)[1].split() for line in header if line.startswith("duration [s]:")), [])
    if [float(value) for value in duration] != [60.] * 10:
        raise ValueError("Unexpected phase duration")
    declared_rate = next((float(line.split("=", 1)[1]) for line in header if line.startswith("sampling frequency")), None)
    trace = np.asarray(body, dtype=np.float64)
    frame, time = trace[:, 0], trace[:, 1] / 1000.
    if np.any(~np.isfinite(time)) or np.any(np.diff(time) <= 0.) or np.any(np.diff(frame) != 1):
        raise ValueError("Trace clock or frame index is discontinuous")
    if declared_rate != 20.:
        raise ValueError(f"Unexpected programmed frame rate: {declared_rate}")
    return declared, time, trace[:, 2:], declared_rate


def select_window(time, anchor):
    start, stop = (anchor + lag for lag in RELATIVE_WINDOW)
    left, right = time.searchsorted([start, stop])
    if not 0 < left < right - 1 < len(time) - 1:
        raise ValueError(f"Window [{start}, {stop}) not fully recorded")
    if time[left]-start > .25 or stop-time[right-1] > .25:
        raise ValueError(f"Window [{start}, {stop}) only partially covered")
    if np.any(np.diff(time[left:right]) > 1.):
        raise ValueError(f"Gap in window [{start}, {stop})")
    return slice(left, right)


def observe(values, time):
    delta = np.diff(values)
    sign = np.sign(values).astype(np.int8)
    zones = np.where(abs(values) <= NEUTRAL_BAND, 0, sign)
    leave_neutral = np.flatnonzero((zones[:-1] == 0) & (zones[1:] != 0))
    return {
        "samples": len(values), "start_v_away_aligned": float(values[0]),
        "max_sample_gap_s": float(np.diff(time).max()),
        "away_minus_stimulated_occupancy": float(sign.mean()),
        "active_frame_fraction": float(np.count_nonzero(delta)/len(delta)),
        "absolute_path_v_per_s": float(abs(delta).sum()/(time[-1]-time[0])),
        "crossings": int(np.count_nonzero(np.diff(sign[sign != 0]))),
        "neutral_exit_count": len(leave_neutral),
        "fresh_direction": int(zones[leave_neutral[0] + 1]) if len(leave_neutral) else None,
    }


def changes(pre, post):
    before, after = (reading["fresh_direction"] for reading in (pre, post))
    return {
        "occupation_change": post["away_minus_stimulated_occupancy"]-pre["away_minus_stimulated_occupancy"],
        "fresh_direction_change": None if before is None or after is None else after-before,
    }


def score_record(raw, name, group):
    structure = {"group": group, "file": name, "member_sha256": digest(raw)}
    try:
        declared, time, signals, declared_rate = read_trace(raw)
        cadence = float(np.median(np.diff(time)))
        last_phase = 9 * len(time) // 10
        pre_window, post_window = (select_window(time, time[index]) for index in (0, last_phase))
    except ValueError as error:
        return [{**structure, "channel": i, "available": False, "reason": str(error)} for i in range(1, 4)]
    programmed_phase = round(540 * declared_rate)
    alternate_window = None
    alternate_issue = None
    try:
        alternate_window = select_window(time, time[programmed_phase])
    except (IndexError, ValueError) as error:
        alternate_issue = f"Programmed-post window not recorded: {error}"
    result = []
    for channel, values in enumerate(signals.T, 1):
        data = {**structure, "channel": channel, "available": False,
                "declared_hz": declared_rate, "median_clock_hz": 1./cadence, "recorded_frames": len(time),
                "phase_off_s": float(time[last_phase] - time[0]), "phase_off_index": last_phase}
        result.append(data)
        metadata = declared.get(channel, {})
        sides, phases = metadata.get("sides", []), metadata.get("phases", [])
        if len(phases) != 10 or phases[0] != "Te" or phases[-1] != "Te" or set(phases[1:-1]) - {"M", "M_S"}:
            data["reason"] = "unrecognized phase schedule"
            continue
        if len(sides) != 10 or len(set(sides)) != 1 or sides[0] not in ("left", "right"):
            data["reason"] = "unknown or variable assigned side"
            continue
        before_training = values[:len(time)//10]
        required_windows = (pre_window, post_window)
        if np.any(~np.isfinite(before_training)) or any(np.any(~np.isfinite(values[w])) for w in required_windows):
            data["reason"] = "non-finite position in required windows or baseline"
            continue
        pre_active = bool(np.any(abs(before_training[20:]-before_training[:-20]) > .9))
        orientation = -1 if sides[0] == "right" else 1
        pre, post = [observe(orientation * values[w], time[w]) for w in required_windows]
        data.update(available=True, assigned_side=sides[0], pre_active=pre_active, pre=pre, post=post,
                    **changes(pre, post))
        if alternate_window is not None and np.all(np.isfinite(values[alternate_window])):
            post_alternate = observe(orientation * values[alternate_window], time[alternate_window])
            data.update(alternate_post=post_alternate, programmed_off_s=float(time[programmed_phase] - time[0]),
                        **{f"{name}_timing_alt": value for name, value in changes(pre, post_alternate).items()})
        elif alternate_issue is not None:
            data["timing_alt_reason"] = alternate_issue
        else:
            data["timing_alt_reason"] = "non-finite position in programmed-post window"
    return result


def group_difference(rows, measure):
    rng = np.random.default_rng(41230311)
    per_group = []
    samples = []
    for group in GROUPS:
        per_file = {}
        for row in rows:
            if row["group"] == group and row.get(measure) is not None:
                per_file.setdefault(row["file"], []).append(row[measure])
        if not per_file:
            per_group.append({"group": group, "channels": 0, "files": 0, "mean": None})
            continue
        total = np.array([sum(x) for x in per_file.values()])
        count = np.array([len(x) for x in per_file.values()])
        draw = rng.integers(0, len(per_file), size=(10_000, len(per_file)))
        samples.append(total[draw].sum(axis=1)/count[draw].sum(axis=1))
        per_group.append({"group": group, "channels": int(count.sum()), "files": len(per_file),
                          "mean": float(total.sum()/count.sum())})
    if len(samples) != 2:
        return {"groups": per_group, "contrast": None, "cluster_bootstrap_95": None}
    return {"groups": per_group, "contrast": per_group[0]["mean"] - per_group[1]["mean"],
            "cluster_bootstrap_95": np.quantile(samples[0] - samples[1], [0.025, 0.975]).tolist()}


def analyze(rows):
    available = [r for r in rows if r["available"]]
    live = [r for r in available if r["pre_active"]]
    cohorts = {"pre_active": live, "all_decodable": available}
    cohorts.update({f"pre_active_{side}": [r for r in live if r["assigned_side"] == side]
                    for side in ("left", "right")})
    measures = ("occupation_change", "fresh_direction_change", "occupation_change_timing_alt",
                "fresh_direction_change_timing_alt")
    return {key: {measure: group_difference(chunk, measure) for measure in measures}
            for key, chunk in cohorts.items()}


def run(output):
    if sum(end - start + 1 for start, end in REGIONS) > 8_000_000:
        raise ValueError("Archive slice exceeds declared byte budget")
    with ThreadPoolExecutor(max_workers=len(REGIONS)) as pool:
        chunks = list(pool.map(get_range, REGIONS))
    with ZipFile(SparseZip(chunks)) as archive:
        if len(archive.infolist()) != 1712:
            raise ValueError("Unexpected ZIP directory count")
        records = member_manifest(archive)
        selected = []
        for group, members in records.items():
            for item in members:
                raw = archive.read(item)
                rows = score_record(raw, Path(item.filename).name, group)
                selected.extend(rows)
                print(item.filename.split("/")[-1], [r.get("reason", "ok") for r in rows], flush=True)
    reasons = Counter(row["reason"] for row in selected if not row["available"])
    result = {"schema": "mukha.joystick_retention.fig6b.v1", "source_sha256": digest(Path(__file__).read_bytes()),
              "zenodo_record": 21822309, "archive_size": SIZE, "ranges": REGIONS,
              "range_sha256": [digest(raw) for _, raw in chunks], "group_manifest_sha256": MANIFEST_SHA,
              "window_s_relative_to_phase_start": RELATIVE_WINDOW,
              "primary_phase_off": "zero-based floor(9*frame_count/10)",
              "alternate_phase_off": "zero-based round(540*header_sample_rate)",
              "unavailable_channels_by_reason": reasons,
              "summary": analyze(selected), "channels": selected}
    print(json.dumps(result["summary"], allow_nan=False), flush=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def preflight():
    """Exercise the actual parser and opposite orientation on a known nonzero trace."""
    lines = []
    for channel, side in enumerate(("left", "right", "right"), 1):
        lines += [f"Platform {channel}:", "ExpType: Te " + "M "*8 + "Te",
                  "heated side: " + " ".join([side]*10)]
    lines += ["duration [s]: " + "60 "*10, "sampling frequency [Hz] = 20"]
    for index in range(12001):
        t = index/20
        position = (0.1 if index % 40 < 20 else 1.3) if t >= 540 else (0. if index % 40 < 20 else -1.2)
        lines.append(f"{index}\t{index*50}\t{position}\t{position}\t0")
    result = score_record("\n".join(lines).encode("ascii"), "fixture.dat", next(iter(GROUPS)))
    assert [r["pre_active"] for r in result] == [True, True, False]
    assert result[0]["pre"]["samples"] == result[1]["post"]["samples"] == 600
    assert result[0]["occupation_change"] == -result[1]["occupation_change"] == 1.5
    assert result[0]["fresh_direction_change"] == -result[1]["fresh_direction_change"] == 2
    assert result[0]["phase_off_s"] == result[0]["programmed_off_s"] == 540.
    print("Real parser and polarity preflight passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/joystick_retention.json"))
    args = parser.parse_args()
    preflight() if args.preflight else run(args.output)
