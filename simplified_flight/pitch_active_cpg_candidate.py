"""Four-cell candidate assay for a source-bound active foreleg context."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from math import tanh
from pathlib import Path
from statistics import median
from urllib.parse import quote
from urllib.request import Request, urlopen


REVISION = "10e7661bf414ba7b4c2edf795cd36d0f878c17c0"
AUTHOR_BASE = f"https://raw.githubusercontent.com/smpuglie/Pugliese_2026/{REVISION}/"
MATRIX = "data/manc t1 connectome data/W_20250813_DNtoMN_unsorted.csv"
AUTHOR_INDICES = (31, 277, 617, 1167)
MANC = (10093, 10707, 11751, 13905)
AUTHOR_ROWS = (
    (597919, 18536, "0510023e539a1a2404d63b400b53dd2eb051e31de2de19b4a86e8effa903a191"),
    (5165562, 18546, "953b8fd82e2d0c0db1967074474693c872b446fa85a02e4e2cd6ff0c1471d394"),
    (11456955, 18495, "de71ce6c9116810e6a7b68d02901068620776d72a938b556fd27f5e22248e0f8"),
    (21625817, 18600, "d1bd8b735b1b5b1df96e36b806e9a98dd2d98a20528ba76974ac49907fa792b2"),
)
# Entries in this matrix are [presynaptic, postsynaptic].
AUTHOR_COUNTS = (
    (0, 187, 0, 0),
    (0, 0, 539, 17),
    (0, 19, 0, 71),
    (0, -531, -172, 0),
)
MALECNS_LEFT = (10056, 800173, 800863, 801884)
MALECNS_RIGHT = (10045, 800288, 903216, 803183)
# Body IDs, contact count and fixed global CSR pair index.
LEFT_EDGES = (
    (10056, 800173, 155, 22319352),
    (10056, 800863, 1, 22573430),
    (800173, 10056, 1, 80004),
    (800173, 800863, 465, 22573473),
    (800173, 801884, 6, 22880646),
    (800863, 800173, 11, 22319527),
    (800863, 801884, 38, 22880664),
    (801884, 800173, 526, 22319570),
    (801884, 800863, 121, 22573507),
)
RIGHT_EDGES = (
    (10045, 800288, 100, 22367818),
    (800288, 903216, 328, 24922233),
    (800288, 803183, 1, 23190209),
    (903216, 800288, 5, 22368165),
    (903216, 803183, 27, 23190325),
    (803183, 800288, 439, 22368019),
    (803183, 903216, 96, 24922271),
)
OUTPUT_EDGES = (
    (800863, 815344, 105, 24650362),
    (10045, 800549, 27, 22464281),
    (903216, 804257, 23, 23412855),
    (903216, 815678, 51, 24667022),
    (903216, 810098, 3, 24258928),
)


def verify_author_rows():
    def extract(row):
        body, (offset, length, digest) = row
        end = offset + length - 1
        req = Request(AUTHOR_BASE + quote(MATRIX) + f"?cpg_row={offset}", headers={
            "Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity",
        })
        with urlopen(req, timeout=12) as source:
            if source.status != 206 or source.headers.get("Content-Range") != f"bytes {offset}-{end}/85037890":
                raise ValueError("Author matrix did not return the pinned byte range")
            raw = source.read(length + 1)
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Author matrix row for body {body} differs from the pinned source")
        fields = next(csv.reader(raw.decode("ascii").splitlines()))
        if int(fields[0]) != body or len(fields) != 4605:
            raise ValueError("Author matrix row identity or width mismatch")
        return tuple(float(fields[index + 1]) for index in AUTHOR_INDICES)

    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = tuple(pool.map(extract, zip(MANC, AUTHOR_ROWS, strict=True)))
    if counts != AUTHOR_COUNTS:
        raise ValueError("Embedded author matrix differs from the retrieved counts")


def verify_graph(graph, pairs):
    import numpy as np

    from .descending_point_closure import GRAPH_FILES, GRAPH_ID, MANIFEST_SHA, PAIRS_SHA, require

    manifest = json.loads(require(graph / "manifest.json", MANIFEST_SHA).read_bytes())
    if any(manifest["files"][name]["sha256"] != digest for name, digest in GRAPH_FILES.items()):
        raise ValueError("MaleCNS manifest does not identify the pinned runner inputs")
    ids, ptr, cols, counts = (
        np.load(graph / name, mmap_mode="r", allow_pickle=False) for name in GRAPH_FILES
    )
    if tuple(len(arr) for arr in (ids, ptr, cols, counts)) != (167216, 167217, 25587572, 25587572):
        raise ValueError("MaleCNS CSR dimensions differ")
    edges = LEFT_EDGES + RIGHT_EDGES + OUTPUT_EDGES
    wanted = set(MALECNS_LEFT + MALECNS_RIGHT) | {post for _, post, _, _ in edges}
    positions = {int(body): i for i, body in enumerate(ids) if body in wanted}
    if len(positions) != len(wanted):
        raise ValueError("Missing MaleCNS body")
    for bodies, expected in ((MALECNS_LEFT, LEFT_EDGES), (MALECNS_RIGHT, RIGHT_EDGES)):
        got = set()
        for post in bodies:
            start, end = map(int, ptr[positions[post]:positions[post] + 2])
            got.update((int(ids[cols[edge]]), post, int(counts[edge]), edge)
                       for edge in range(start, end) if int(ids[cols[edge]]) in bodies)
        if got != set(expected):
            raise ValueError("Pinned MaleCNS intrinsic matrix differs, including zero entries")
    for pre, post, count, edge in OUTPUT_EDGES:
        target = positions[post]
        if not ptr[target] <= edge < ptr[target + 1] or ids[cols[edge]] != pre or counts[edge] != count:
            raise ValueError(f"Right/left motor boundary differs at CSR pair {edge}")
    with np.load(require(pairs, PAIRS_SHA), allow_pickle=False) as bound:
        if np.intersect1d(bound["edge_ids"], [edge for _, _, _, edge in edges]).size:
            raise ValueError("Walking candidate overlaps the resident learning partition")
    return GRAPH_ID


def male_matrix(bodies, edges, *, inhibitory):
    pre_post = {(pre, post): count for pre, post, count, _ in edges}
    return tuple(
        tuple(pre_post.get((pre, post), 0) * (-1 if inhibitory and pre == bodies[-1] else 1)
              for post in bodies)
        for pre in bodies
    )


def solve(counts, step_ms, stimulus=250.):
    """Use the authors' deterministic means and integrate on aligned pulse edges."""
    step = step_ms / 1000
    weighted = tuple(tuple(.03 * v for v in row) for row in zip(*counts, strict=True))

    def derivative(rate, direct):
        return tuple(
            (max(0., 200 * tanh((sum(w * r for w, r in zip(row, rate, strict=True)) + current - 7.5)
                                / 200)) - value) / .02
            for row, current, value in zip(weighted, (direct, 0., 0., 0.), rate, strict=True)
        )

    def between(value, slope, delta):
        return tuple(v + delta * k for v, k in zip(value, slope, strict=True))

    rates = (0.,) * 4
    sample = []
    stimulus_start, stimulus_end, sample_start, sample_end, final_tick = (
        round(ms / step_ms) for ms in (20, 1999, 250, 1900, 2000)
    )
    for tick in range(final_tick):
        # Piecewise-constant input held up to each exact pulse boundary.
        current = stimulus if stimulus_start <= tick < stimulus_end else 0.
        a = derivative(rates, current)
        b = derivative(between(rates, a, step / 2), current)
        c = derivative(between(rates, b, step / 2), current)
        d = derivative(between(rates, c, step), current)
        rates = tuple(v + step * (x + 2 * y + 2 * z + w) / 6
                      for v, x, y, z, w in zip(rates, a, b, c, d, strict=True))
        if sample_start <= tick + 1 < sample_end:
            sample.append(rates)
    return tuple(summarize(values, step_ms) for values in zip(*sample, strict=True))


def summarize(values, step_ms):
    span = max(values) - min(values)
    midpoint = (max(values) + min(values)) / 2
    crossings = [i for i in range(1, len(values)) if values[i - 1] < midpoint <= values[i]] if span >= 1 else []
    periods = [(end - begin) * step_ms for begin, end in zip(crossings, crossings[1:])]
    return {
        "min_hz": min(values),
        "max_hz": max(values),
        "span_hz": span,
        "upward_cycles": len(periods),
        "median_period_ms": median(periods) if periods else None,
    }


def assay():
    from .descending_point_closure import envelope

    author_cut = (*AUTHOR_COUNTS[:-1], (0, 0, 0, 0))
    author = solve(AUTHOR_COUNTS, 1.)
    fine = solve(AUTHOR_COUNTS, .5)
    cut = solve(author_cut, 1.)
    unforced = solve(AUTHOR_COUNTS, 1., stimulus=0.)
    if not all(row["upward_cycles"] >= 5 for row in (*author[1:], *fine[1:])):
        raise RuntimeError("Author topology did not sustain repeated nonzero intrinsic rate oscillations")
    if (any(row["upward_cycles"] >= 5 for row in cut[1:])
            or any(row["max_hz"] != 0 for row in unforced)):
        raise RuntimeError("A rhythm control did not distinguish the recruited circuit")
    if any(abs(a["median_period_ms"] - b["median_period_ms"]) > 1.
           or abs(a["span_hz"] - b["span_hz"]) > .25 for a, b in zip(author[1:], fine[1:], strict=True)):
        raise RuntimeError("Author rhythm metrics did not converge under step halving")
    right = male_matrix(MALECNS_RIGHT, RIGHT_EDGES, inhibitory=True)
    left = male_matrix(MALECNS_LEFT, LEFT_EDGES, inhibitory=True)
    unsigned_right = male_matrix(MALECNS_RIGHT, RIGHT_EDGES, inhibitory=False)
    signed_right_rates = solve(right, .5)
    unsigned_right_rates = solve(unsigned_right, .5)
    if (not all(row["upward_cycles"] >= 5 for row in signed_right_rates[1:])
            or any(row["upward_cycles"] >= 5 for row in unsigned_right_rates[1:])):
        raise RuntimeError("The right MaleCNS sign alternatives did not separate")
    # One preexisting bound at conservative 22-tick source spacing. The right DN
    # reaches only one core recipient. The others are silent until it spikes.
    point = envelope()
    upper = right[0][1] * point["peak_mv_per_contact"]
    if any(right[0][2:]) or upper >= 7:
        raise RuntimeError("The right first-step isolation or no-first-event criterion changed")
    return {
        "author_case": "four fixed means, zero initial rate, no noise, ordinary RK4",
        "author_revision": REVISION,
        "author_bodies": MANC,
        "author_rates": author,
        "author_half_step_rates": fine,
        "author_inhibition_cut": cut,
        "author_no_stimulus": unforced,
        "male_cns_body_order": {"left": MALECNS_LEFT, "right": MALECNS_RIGHT},
        "male_cns_pairs": {"left": LEFT_EDGES, "right": RIGHT_EDGES, "outputs": OUTPUT_EDGES},
        "male_cns_rate_substitution": {
            "left_glutamate_inhibitory": solve(left, .5),
            "right_glutamate_inhibitory": signed_right_rates,
            "right_glutamate_excitatory": unsigned_right_rates,
        },
        "rate_window_ms": [250, 1900],
        "point_bound": {"right_first_recipient": MALECNS_RIGHT[1],
                        "independent_source_isi_ticks_min": point["min_isi_ticks"],
                        "contacts_for_strict_eligibility": point["contacts_for_strict_eligibility"],
                        "depolarization_upper_mv": upper, "spike_requires_more_than_mv": 7.,
                        "minimum_unexplained_headroom_mv": 7. - upper},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-author", action="store_true", help="Verify four pinned public CSV byte ranges")
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--pairs", type=Path)
    args = parser.parse_args()
    if (args.graph is None) != (args.pairs is None):
        parser.error("--graph and --pairs must be provided together")
    if args.verify_author:
        verify_author_rows()
    graph_id = verify_graph(args.graph, args.pairs) if args.graph is not None else None
    result = assay()
    result.update(author_rows_reverified=args.verify_author, male_cns_csr_rows_reverified=graph_id)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
