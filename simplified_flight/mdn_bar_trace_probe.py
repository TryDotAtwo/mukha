"""Measure peak-spacing sensitivity in the complete S2 G–H expanding-bar windows."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen
import zlib

import numpy as np
import scipy
from scipy.signal import find_peaks


ARCHIVE_URL = "https://ndownloader.figshare.com/files/62284990"
ARCHIVE_SIZE = 13_152_124_249
MEMBER = "Figure S2/FigureS2/G-H/visual_stimulation_2.csv"
RANGE_START = 544_198_587
RANGE_SIZE = 8 * 1024 * 1024
RANGE_END = RANGE_START + RANGE_SIZE - 1
RANGE_SHA256 = "36cccdaba03f751dedb3b63178fea771eeb31d7a1058b7e8eeb8d1e1ee76599a"
SAMPLE_RATE_HZ = 20_000
MIN_PEAK_DISTANCE_SAMPLES = 10
ISI_LIMIT_SAMPLES = 78
PROMINENCE_MV = (4, 5, 6, 8, 10)


def fetch_prefix():
    with urlopen(Request(ARCHIVE_URL, method="HEAD"), timeout=15) as response:
        signed_url = response.url
    byte_span = f"{RANGE_START}-{RANGE_END}"
    request = Request(signed_url, headers={
        "Range": f"bytes={byte_span}",
        "Accept-Encoding": "identity",
    })
    with urlopen(request, timeout=25) as response:
        expected_range = f"bytes {byte_span}/{ARCHIVE_SIZE}"
        if response.status != 206 or response.headers.get("Content-Range") != expected_range:
            raise ValueError("Figshare did not serve the pinned compressed byte range")
        compressed = response.read(RANGE_SIZE + 1)
    if len(compressed) != RANGE_SIZE or hashlib.sha256(compressed).hexdigest() != RANGE_SHA256:
        raise ValueError("Pinned prefix length or SHA-256 does not match")
    return compressed


def probe(compressed):
    # The range starts after this ZIP member's local header. Only its prefix is available.
    prefix = zlib.decompressobj(-zlib.MAX_WBITS).decompress(compressed)
    if not prefix.startswith(b"FlyID,VM,LED\r\n"):
        raise ValueError("Unexpected raw CSV header")
    complete_rows = prefix[:prefix.rfind(b"\n") + 1]
    rows = np.loadtxt(io.BytesIO(complete_rows), delimiter=",", skiprows=1)
    fly_ids = np.unique(rows[:, 0]).tolist()
    if fly_ids != [1] or not np.all(np.isfinite(rows)):
        raise ValueError("Expected finite voltage and LED for one recorded fly")
    voltage, led = rows[:, 1], rows[:, 2]
    selected = (7 < led) & (led < 8)
    edges = np.flatnonzero(np.diff(np.r_[False, selected, False])).reshape(-1, 2)
    windows = []
    for start, stop in edges:
        if start == 0 or stop == len(rows):
            continue
        trace = voltage[start:stop]
        sensitivity = []
        for prominence in PROMINENCE_MV:
            peaks, _ = find_peaks(trace, prominence=prominence, distance=MIN_PEAK_DISTANCE_SAMPLES)
            intervals = np.diff(peaks)
            minimum = int(intervals.min()) if len(intervals) else None
            sensitivity.append({
                "prominence_mv": prominence,
                "peaks": len(peaks),
                "minimum_interval_samples": minimum,
                "minimum_interval_ms": None if minimum is None else minimum * 1000 / SAMPLE_RATE_HZ,
                "intervals_shorter_than_limit": int(np.count_nonzero(intervals < ISI_LIMIT_SAMPLES)),
            })
        windows.append({
            "start_index_inclusive": int(start),
            "stop_index_exclusive": int(stop),
            "duration_s": int(stop - start) / SAMPLE_RATE_HZ,
            "sensitivity": sensitivity,
        })
    return {
        "source": {
            "paper_doi": "10.1016/j.cub.2026.06.045",
            "data_doi": "10.6084/m9.figshare.29625239",
            "archive_url": ARCHIVE_URL,
            "member": MEMBER,
            "compressed_byte_range_inclusive": [RANGE_START, RANGE_END],
            "compressed_range_sha256": RANGE_SHA256,
            "complete_csv_rows": len(rows),
        },
        "selection": {
            "fly_id": 1,
            "recorded_voltage_channels": 1,
            "led": "7 < LED < 8",
            "requires_both_observed_edges": True,
            "excluded_edge_truncated_windows": len(edges) - len(windows),
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "sample_rate_basis": "20 kHz in the companion electrophysiology code, consistent with the nominal six-second windows.",
            "peak_distance_samples": MIN_PEAK_DISTANCE_SAMPLES,
            "strict_interval_limit_ms": ISI_LIMIT_SAMPLES * 1000 / SAMPLE_RATE_HZ,
        },
        "windows": windows,
        "scope": "Raw voltage peak candidates from one channel in one fly. "
                 "The prominence sensitivity cannot establish a physiological minimum ISI or synchrony among MDNs.",
        "software": {"numpy": np.__version__, "scipy": scipy.__version__},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = probe(fetch_prefix())
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
