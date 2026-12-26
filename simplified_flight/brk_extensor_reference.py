"""Recover the Sapkal Fig. 4k front-leg muscle contrast from bounded source reads.

The author script identifies four muscle ROIs and a background ROI. Preserve
its four stimulus epochs, per-epoch F0 and nesting of epochs within flies.
For each muscle and fly, compare mean ΔF/F in [0, 1.6) s with [-1.6, 0) s.
The posture interaction is (BRK minus control in flexion) minus the same
contrast in extension. This is a muscle calcium comparison.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import re
import struct
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZIP_DEFLATED, ZipFile
import zlib

import numpy as np


URL = "https://edmond.mpg.de/api/access/datafile/251803"
ARCHIVE_SIZE = 32_964_808_631
ARCHIVE_METADATA_MD5 = "8d256bd626a396f3f1cc133ee11f2906"
AUTHOR_REVISION = "9393c33bc573000a4446cfc7ae1eb41885773aab"
MATCH = re.compile(
    r"Figure-4/k-n_MHC-BRK/BRK_1P_glue_FL/(BRK|Control)/"
    r"((flexed|extended)[0-9]+)/Fe/([^/]+)/ROI[.]csv\Z"
)
MUSCLES = ("extensor", "flexor", "accessory_b", "accessory_a")
STARTS = (500, 1080, 1660, 2240)


def range_bytes(start, length):
    end = start + length - 1
    if not (0 <= start <= end < ARCHIVE_SIZE and length <= 200_000):
        raise ValueError("range outside the pinned archive or request limit")
    request = Request(URL, headers={"Range": f"bytes={start}-{end}", "User-Agent": "Fig4-reference/1"})
    for attempt in range(2):
        try:
            with urlopen(request, timeout=20) as response:
                if (response.status != 206
                        or response.headers.get("Content-Range") != f"bytes {start}-{end}/{ARCHIVE_SIZE}"
                        or int(response.headers.get("Content-Length", 0)) != length):
                    raise ValueError("published archive returned a different range")
                content = response.read(length)
            if len(content) != length:
                raise ValueError("incomplete source range")
            return content
        except (TimeoutError, URLError) as error:
            retryable = not isinstance(error, HTTPError) or error.code in {429, 502, 503, 504}
            if attempt or not retryable:
                raise RuntimeError(f"could not read archive range {start}-{end}") from error


class ArchiveIndex(io.RawIOBase):
    """Give the standard ZIP64 parser a seekable view of the directory."""

    position = 0

    def tell(self):
        return self.position

    def seekable(self):
        return True

    def seek(self, offset, whence=os.SEEK_SET):
        self.position = (0, self.position, ARCHIVE_SIZE)[whence] + offset
        return self.position

    def read(self, size=-1):
        available = max(0, ARCHIVE_SIZE - self.position)
        size = available if size < 0 else min(size, available)
        if not size:
            return b""
        data = range_bytes(self.position, size)
        self.position += size
        return data


def score_member(member):
    if member.compress_type != ZIP_DEFLATED or member.compress_size > 150_000 or member.file_size > 350_000:
        raise ValueError(f"unexpected ROI member size/compression: {member.filename}")
    raw = range_bytes(member.header_offset, member.compress_size + 512)
    if raw[:4] != b"PK\x03\x04":
        raise ValueError(f"wrong local ZIP header: {member.filename}")
    name_len, extra_len = struct.unpack_from("<HH", raw, 26)
    if raw[30:30 + name_len] != member.filename.encode():
        raise ValueError(f"wrong local ZIP member: {member.filename}")
    start = 30 + name_len + extra_len
    data = zlib.decompress(raw[start:start + member.compress_size], -zlib.MAX_WBITS)
    if len(data) != member.file_size or zlib.crc32(data) != member.CRC:
        raise ValueError(f"source member failed size/CRC: {member.filename}")
    values = np.loadtxt(io.BytesIO(data), delimiter=",", skiprows=1, ndmin=2)
    if values.shape[0] < STARTS[-1] + 80 or values.shape[1] != 6 or not np.isfinite(values).all():
        raise ValueError(f"invalid ImageJ ROI table: {member.filename}")
    if not np.array_equal(values[:, 0], np.arange(1, len(values) + 1)):
        raise ValueError(f"nonconsecutive imaging frames: {member.filename}")
    fluorescence = values[:, 1:5]
    epochs = []
    for on in STARTS:
        baseline = np.percentile(fluorescence[on - 100:on], 10, axis=0, method="hazen")
        if np.any(baseline <= 0):
            raise ValueError(f"nonpositive F0: {member.filename}")
        pre = fluorescence[on - 80:on].mean(axis=0)
        during = fluorescence[on:on + 80].mean(axis=0)
        epochs.append((during - pre) / baseline)
    return np.stack(epochs), hashlib.sha256(data).hexdigest()


def analyze():
    with ZipFile(ArchiveIndex()) as source:
        members = [entry for entry in source.infolist() if MATCH.fullmatch(entry.filename)]
    if len(members) != 66 or len({entry.filename for entry in members}) != 66:
        raise ValueError("Fig. 4k source ROI inventory differs")
    member_bytes = sum(entry.compress_size + 512 for entry in members)
    if member_bytes > 5_000_000:
        raise ValueError("ROI member requests exceed byte budget")
    flies, source_members = {}, []
    with ThreadPoolExecutor(max_workers=4) as workers:
        for entry, (epochs, digest) in zip(members, workers.map(score_member, members), strict=True):
            genotype, fly, posture, _ = MATCH.fullmatch(entry.filename).groups()
            flies.setdefault((genotype, posture, fly), []).append(epochs)
            source_members.append({"name": entry.filename, "sha256": digest})
    by_group = {}
    for (genotype, posture, fly), trials in sorted(flies.items()):
        epochs = np.concatenate(trials)
        by_group.setdefault(f"{genotype}_{posture}", []).append(
            {"fly": fly, "epochs": len(epochs), "muscle_delta_dff": epochs.mean(axis=0).tolist()}
        )
    means = {group: np.mean([row["muscle_delta_dff"] for row in rows], axis=0) for group, rows in by_group.items()}
    flexed = means["BRK_flexed"] - means["Control_flexed"]
    extended = means["BRK_extended"] - means["Control_extended"]
    return {
        "source": URL, "archive_metadata_md5": ARCHIVE_METADATA_MD5, "members_verified_by_zip_crc": source_members,
        "member_range_bytes": member_bytes,
        "author_code_revision": AUTHOR_REVISION,
        "scope": "front_leg_muscle_dff_fig4k", "fps": 50, "time_intervals_s": [[-1.6, 0.0], [0.0, 1.6]],
        "muscle_order": MUSCLES, "fly_level": by_group, "group_means": {key: val.tolist() for key, val in means.items()},
        "brk_minus_control_flexed": flexed.tolist(), "brk_minus_control_extended": extended.tolist(),
        "posture_interaction_flexed_minus_extended": (flexed - extended).tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze()
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, allow_nan=False, indent=2)
        output.write("\n")
