"""Which right leg relays can landing DNs recruit at the current point scale?"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.feather as feather

from .descending_point_closure import GRAPH_FILES, GRAPH_ID, MANIFEST_SHA, MOTORS, PAIRS_SHA, require
from .premotor_phase_check import A, B, C, CONTACT_WEIGHT, DELAY, DT_MS, REFRACTORY, REST, THRESHOLD


DNP07 = (11513, 11704)
DNP10 = (10433, 10425)
SOURCES = (*DNP07, *DNP10)
RELAYS = (800073, 800147, 903573, 904246, 16616)
BODIES = (*SOURCES, *RELAYS, *MOTORS)
PERIODS = (110, 31, 22)
COUNT = 8
TICKS = 1200


def load_slice(graph, pairs):
    manifest = json.loads(require(graph / "manifest.json", MANIFEST_SHA).read_bytes())
    receptor_sha = manifest["files"]["neurotransmitters.feather"]["sha256"]
    nt = feather.read_table(require(graph / "neurotransmitters.feather", receptor_sha), memory_map=True,
                            columns=["body", "cell_type", "consensus_nt"])
    entries = {row["body"]: row for row in nt.filter(pc.is_in(nt["body"], value_set=pa.array(BODIES))).to_pylist()}
    for ids, expected in ((DNP07, "DNp07"), (DNP10, "DNp10")):
        if any(entries[body]["cell_type"] != expected for body in ids):
            raise ValueError(f"Unexpected identity for {expected}")
    ids, rows, cols, counts = (np.load(require(graph / filename, digest), mmap_mode="r", allow_pickle=False)
                              for filename, digest in GRAPH_FILES.items())
    positions = np.searchsorted(ids, BODIES)
    np.testing.assert_array_equal(ids[positions], BODIES)
    with np.load(require(pairs, PAIRS_SHA), allow_pickle=False) as data:
        selected = set(data["edge_ids"].tolist())
    edges = []
    weights = np.zeros((len(BODIES), len(BODIES)))
    for j, target in enumerate(positions[len(SOURCES):], start=len(SOURCES)):
        start, stop = map(int, rows[target:target + 2])
        row = cols[start:stop]
        # Seed neurons are forced to the declared inputs and motors are readouts.
        for i, source in enumerate(positions[:len(SOURCES) + len(RELAYS)]):
            offset = int(np.searchsorted(row, source))
            if offset == len(row) or row[offset] != source:
                continue
            edge = start + offset
            if edge in selected:
                raise ValueError(f"Unexpected overlap with local plasticity at {edge}")
            weights[i, j] = int(counts[edge]) * CONTACT_WEIGHT
            edges.append([BODIES[i], BODIES[j], int(counts[edge]), edge])
    return entries, receptor_sha, edges, weights


def replay(weights, source_events):
    voltage, trace = np.full(len(BODIES), REST), np.zeros(len(BODIES))
    prepared_peak = voltage.copy()
    ready = np.zeros(len(BODIES), dtype=np.int64)
    events = np.zeros((TICKS, len(BODIES)), dtype=bool)
    internal = np.arange(len(BODIES)) >= len(SOURCES)
    for tick in range(TICKS):
        allowed = internal & (tick >= ready)
        voltage[allowed] = REST + A * (voltage[allowed] - REST) + C * trace[allowed]
        trace[allowed] *= B
        prepared_peak = np.maximum(prepared_peak, voltage)
        fired = allowed & (voltage > THRESHOLD)
        if tick >= DELAY:
            trace[allowed] += (events[tick - DELAY] @ weights)[allowed]
        events[tick] = fired
        events[tick, :len(SOURCES)] = source_events[tick]
        voltage[fired], trace[fired], ready[fired] = REST, 0., tick + REFRACTORY
    return {"event_ticks": {str(body): np.flatnonzero(events[:, i]).tolist() for i, body in enumerate(BODIES)},
            "peak_prepared_mv": dict(zip(map(str, BODIES[len(SOURCES):]),
                                         prepared_peak[len(SOURCES):].tolist(), strict=True))}


def run(graph, pairs):
    entries, nt_sha, edges, unsigned = load_slice(graph, pairs)
    signed = unsigned.copy()
    for i, source in enumerate(BODIES[:len(SOURCES) + len(RELAYS)]):
        if not unsigned[i].any():
            continue
        nt = entries[source]["consensus_nt"]
        if nt not in ("acetylcholine", "gaba"):
            raise ValueError(f"Signed diagnostic needs a supported consensus NT for {source}: {nt}")
        if nt == "gaba":
            signed[i] *= -1
    empty = np.zeros((TICKS, len(SOURCES)), dtype=bool)
    sham = replay(signed, empty)
    if any(sham["event_ticks"].values()) or any(v != REST for v in sham["peak_prepared_mv"].values()):
        raise AssertionError("Quiescent control did not remain at rest")
    cases, direct_limits = {}, {}
    direct_contacts = unsigned[:len(SOURCES)].sum(0) / CONTACT_WEIGHT
    for period in PERIODS:
        # Before the first local spike, only the positive DN input remains.
        # The unimodal impulse sum is maximized by packed events and an
        # optimal youngest phase, as in descending_point_closure.envelope.
        peak = max(CONTACT_WEIGHT / 3 * (A**age / (1 - A**period) - B**age / (1 - B**period))
                   for age in range(1, period + 1))
        direct_limits[str(period)] = {
            str(body): float(peak * direct_contacts[i]) for i, body in enumerate(BODIES)
            if i >= len(SOURCES)
        }
        seq = np.arange(COUNT) * period
        supplied = {}
        for label, active, phase in (("p07", DNP07, 0), ("p10", DNP10, 0),
                                     ("both_sync", SOURCES, 0), ("both_shifted", SOURCES, period // 2)):
            source_events = empty.copy()
            for body in active:
                source_events[seq + (phase if body in DNP10 else 0), SOURCES.index(body)] = True
            if (source_events.sum(axis=0) != [COUNT if body in active else 0 for body in SOURCES]).any():
                raise AssertionError("Source schedules do not preserve event counts")
            supplied[label] = {"ordinary_unsigned": replay(unsigned, source_events),
                               "gaba_inhibitory": replay(signed, source_events)}
        cases[str(period)] = supplied
    return {
        "scope": "Selected DN/pre-motor CSR slice; fixed diagnostic binary DN schedules. "
                 "No other cells, visual input, muscle feedback or induction. GABA sign is a sensitivity case.",
        "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "graph_sha256": GRAPH_ID, "pair_sha256": PAIRS_SHA, "neurotransmitters_sha256": nt_sha,
        "nodes": entries, "edges": edges, "dt_ms": DT_MS, "delay_ticks": DELAY, "window_ticks": TICKS,
        "source_pulses_per_active_neuron": COUNT, "sham": sham, "cases_by_source_period_ticks": cases,
        "direct_first_spike_upper_mv_above_rest_by_minimum_source_isi_ticks": direct_limits,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph", "pairs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.graph, args.pairs)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
