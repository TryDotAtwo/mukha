"""Predict the first DNg100 event change from an isolated LPT60 arrival."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def check(folder):
    report = json.loads((folder / "live_optical_relay_result.json").read_bytes())
    trace = folder / "live_optical_relay_traces.npz"
    digest = sha256(trace.read_bytes()).hexdigest()
    if digest != report["trace_sha256"] or report["clocks"]["neural_tick_ms"] != .1:
        raise ValueError("Unexpected source trace")
    col = report["body_order"].index(10045)
    with np.load(trace, allow_pickle=False) as data:
        voltage = data["moving_prepared_mv"][:, col]
        ready = data["moving_ready"][:, col]
        events = np.flatnonzero(data["moving_spikes"][:, col])
    prior, baseline = events[events >= 1000][:2]
    if not ready[baseline] or voltage[baseline] <= -45:
        raise ValueError("The baseline event must follow the point threshold rule")
    outcomes = {}
    for contacts in (0, 58, 80, 138):
        advances = []
        for emit in range(int(prior) + 1, int(baseline) + 1):
            arrival = emit + 18
            first = baseline
            if arrival < baseline and ready[arrival]:
                ticks = np.arange(arrival + 1, baseline)
                time = (ticks - arrival) * .1
                delta = (.02 * contacts / 3) * (np.exp(-time / 20) - np.exp(-time / 5))
                hits = ticks[ready[ticks] & (voltage[ticks] + delta > -45)]
                if hits.size:
                    first = hits[0]
            advances.append(int(baseline - first))
        outcomes[contacts] = {"phases": len(advances), "advanced_phases": sum(x > 0 for x in advances),
                              "maximum_advance_ticks": max(advances), "delay_by_emission_phase": advances}
    return {"source_trace_sha256": digest, "prior_dn_tick": int(prior), "baseline_dn_tick": int(baseline),
            "scope": "One imposed relay event per source, or a coincident pair, on the archived baseline. Only the first DNg100 departure is predicted.",
            "contacts": outcomes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = check(args.source)
    with args.output.open("x", encoding="utf8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
    for contacts, row in result["contacts"].items():
        print(contacts, row["advanced_phases"], row["phases"], row["maximum_advance_ticks"])
