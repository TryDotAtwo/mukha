"""Extract exact adult cluster probabilities from selected members of the GEO XLSX."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile


URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE142nnn/GSE142787/suppl/"
    "GSE142787_Mixture_modeling.xlsx"
)
WORKBOOK_BYTES = 48_796_225
ADULT_SHEET = "Adult_MM_final"
ADULT_MEMBER = "xl/worksheets/sheet6.xml"
SHARED_MEMBER = "xl/sharedStrings.xml"
ADULT_RANGE = (16_589_894, 24_967_184)
SHARED_RANGE = (32_802_975, 32_864_902)
GENES = (
    "VGlut", "Gad1", "VGAT", "ChAT", "VAChT", "GluClalpha",
    *(f"nAChRalpha{i}" for i in range(1, 8)),
    *(f"nAChRbeta{i}" for i in range(1, 4)),
    "Rdl", "Grd", "Lcch3", "svp", "scro", "Vsx2", "ap", "elav",
)
SOURCE_SYMBOLS = {("Cha" if gene == "ChAT" else gene): gene for gene in GENES}
CLUSTERS = {"124": "Dm15", "37": "MeTu comparator, Malin Fig. S4"}
N = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def fetch(start, end):
    """Fetch the half-open range, failing before reading if the server ignores it."""
    expected = f"bytes {start}-{end - 1}/{WORKBOOK_BYTES}"
    request = Request(URL, headers={"Range": f"bytes={start}-{end-1}", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=35) as response:
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise ValueError(f"Unexpected range response for {expected}")
        data = response.read(end - start + 1)
    if len(data) != end - start:
        raise ValueError(f"Unexpected byte count for {expected}")
    return start, data


class SparseWorkbook:
    """Provide only the downloaded ZIP spans to the workbook reader."""

    def __init__(self, spans):
        self.spans = sorted(spans)
        self.position = 0

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = [0, self.position, WORKBOOK_BYTES][whence] + offset
        return self.position

    def seekable(self):
        return True

    def read(self, length=-1):
        end = self.position + length if length >= 0 else WORKBOOK_BYTES
        end = min(end, WORKBOOK_BYTES)
        start = self.position
        if start >= end:
            return b""
        chunks = []
        for offset, data in self.spans:
            if offset <= start < offset + len(data):
                stop = min(end, offset + len(data))
                chunks.append(data[start - offset:stop - offset])
                start = stop
                if start == end:
                    self.position = end
                    return b"".join(chunks)
        raise ValueError(f"ZIP read requests an unfetched range at {start}")


def cell_value(cell, strings):
    value = cell.findtext(f"{N}v")
    if cell.attrib.get("t") == "s":
        return strings[int(value)]
    return value


def extract():
    first, last = ADULT_RANGE
    boundary = (first + last) // 2
    ranges = [
        (1747, 3320), (first, boundary), (boundary, last), SHARED_RANGE,
        (WORKBOOK_BYTES - 65_557, WORKBOOK_BYTES),
    ]
    with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
        spans = list(pool.map(lambda span: fetch(*span), ranges))
    with ZipFile(SparseWorkbook(spans)) as book:
        workbook = ET.fromstring(book.read("xl/workbook.xml"))
        sheet = next(node for node in workbook.iter(f"{N}sheet") if node.get("name") == ADULT_SHEET)
        relationships = ET.fromstring(book.read("xl/_rels/workbook.xml.rels"))
        target = next(node.get("Target") for node in relationships if node.get("Id") == sheet.get(f"{R}id"))
        if f"xl/{target}" != ADULT_MEMBER:
            raise ValueError(f"Unexpected adult worksheet mapping {target}")
        shared = book.read(SHARED_MEMBER)
        strings = ["".join(t.text or "" for t in si.iter(f"{N}t")) for si in ET.fromstring(shared)]
        xml = book.read(ADULT_MEMBER)
        members = []
        for name, data in [(ADULT_MEMBER, xml), (SHARED_MEMBER, shared)]:
            info = book.getinfo(name)
            members.append({
                "name": name, "zip_crc32": f"{info.CRC:08x}", "header_offset": info.header_offset,
                "compressed_bytes": info.compress_size, "xml_bytes": info.file_size,
                "xml_sha256": hashlib.sha256(data).hexdigest(),
            })
    columns, rows = {}, {}
    for _, row in ET.iterparse(io.BytesIO(xml), events=("end",)):
        if row.tag != f"{N}row":
            continue
        row_number = row.get("r")
        if row_number == "1":
            for cell in row:
                value = cell_value(cell, strings)
                if value in CLUSTERS:
                    if value in columns:
                        raise ValueError(f"Duplicate cluster {value}")
                    columns[value] = cell.attrib["r"].removesuffix("1")
        elif len(row) and row[0].attrib.get("r") == f"A{row_number}":
            source_symbol = cell_value(row[0], strings)
            gene = SOURCE_SYMBOLS.get(source_symbol)
            if gene is not None:
                if gene in rows:
                    raise ValueError(f"Duplicate gene {gene}")
                source = {cell.attrib["r"]: cell for cell in row}
                values = {}
                for cluster, column in columns.items():
                    address = f"{column}{row_number}"
                    value = float(cell_value(source[address], strings))
                    if not 0 <= value <= 1:
                        raise ValueError(f"Invalid mixture probability at {address}: {value}")
                    values[cluster] = {"cell": address, "probability": value}
                rows[gene] = {
                    "source_symbol": source_symbol, "source_gene_cell": f"A{row_number}",
                    "clusters": values,
                }
        row.clear()
    if columns.keys() != CLUSTERS.keys() or not rows:
        raise ValueError("Focal cluster headers or gene rows not found")
    return {
        "geo": "GSE142787", "url": URL, "workbook_bytes": WORKBOOK_BYTES,
        "sheet": ADULT_SHEET, "members": members, "retrieved_http_206_spans": ranges,
        "retrieved_total_bytes": sum(end - start for start, end in ranges),
        "adult_reference": {
            "organism": "Drosophila melanogaster Canton-S",
            "age": "adult, dissected within three days of eclosion",
            "sex": "female reference. Two libraries included males, whose MSL-marked barcodes were removed; the separate Adult_male dataset is not used",
            "libraries": 15,
            "methods": "https://pmc.ncbi.nlm.nih.gov/articles/PMC7790857/",
        },
        "cluster_headers": {c: {"label": label, "cell": columns[c] + "1"} for c, label in CLUSTERS.items()},
        "type_identity_source": "https://pmc.ncbi.nlm.nih.gov/articles/PMC11078608/",
        "gene_symbol_aliases": {
            "ChAT": {"source_symbol": "Cha", "flybase": "https://flybase.org/reports/FBgn0000303"},
        },
        "unidentified_in_this_reference": ["Dm6", "Dm17", "Dm19"],
        "readout": "Published mixture-model probabilities of cluster transcript expression; neither synapse-localized receptor assignment, measured protein, nor electrophysiological sign, conductance or kinetics.",
        "genes_missing_under_exact_source_symbols": sorted(set(GENES) - rows.keys()),
        "genes": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = extract()
    with args.output.open("w", encoding="utf-8") as output:
        json.dump(report, output, sort_keys=True, indent=2, allow_nan=False)
        output.write("\n")
