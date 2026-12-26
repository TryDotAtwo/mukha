"""Check the published five-cell spiking example and transfer its solver to pinned CSR slices."""
import argparse
import ast
import csv
from hashlib import sha1, sha256
import io
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np

from .descending_point_closure import GRAPH_FILES, MOTORS, PAIRS_SHA, require
from .pitch_active_cpg_candidate import AUTHOR_BASE, MANC, MALECNS_LEFT, MALECNS_RIGHT, REVISION, verify_graph
from .premotor_phase_check import A, B, C, DELAY, REFRACTORY, REST, THRESHOLD


DATA = "data/manc t1l minicircuit/"
AUTHOR_FILES = {
    "lif": ("src/lif_model/lif_dynamics.py", "9ceb3b2741afa63e7e419bd42448ea414c10b5df"),
    "table": (DATA + "wTable_20241118_T1Lminicircuit.csv", "6f8dcdb6c96eedcb42226447db60a234fbf6c91d"),
    "matrix": (DATA + "W_20241118_T1Lminicircuit.npy", "0a978006660a8e8e0c0008af390ac0d730e4b9e7"),
}
AUTHOR_BODIES = (*MANC, 12686)
LEFT_BODIES = (*MALECNS_LEFT, 800061, 815344)
RIGHT_BODIES = (*MALECNS_RIGHT, *MOTORS)


def author_input():
    blobs = {}
    for name, (source, git_hash) in AUTHOR_FILES.items():
        with urlopen(AUTHOR_BASE + quote(source), timeout=15) as response:
            raw = response.read(512 * 1024 + 1)
        if len(raw) > 512 * 1024 or sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != git_hash:
            raise ValueError(f"Unexpected author bytes for {name}")
        blobs[name] = raw
    original = ast.parse(blobs["lif"])
    function, = [node for node in original.body if isinstance(node, ast.FunctionDef) and
                 node.name == "run_LIF_network"]
    namespace = {"np": np}
    exec(compile(ast.Module(body=[function], type_ignores=[]), AUTHOR_FILES["lif"][0], "exec"), namespace)
    table = list(csv.DictReader(io.StringIO(blobs["table"].decode())))
    full = np.load(io.BytesIO(blobs["matrix"]), allow_pickle=False)
    if full.shape != (len(table), len(table)) or any(int(row["minimalWidx"]) != i for i, row in enumerate(table)):
        raise ValueError("Author matrix indices disagree with the cell table")
    rows = {int(row["bodyId"]): i for i, row in enumerate(table)}
    indices = [rows[body] for body in AUTHOR_BODIES]
    if ([table[i]["class"] for i in indices] != ["descending neuron"] + ["intrinsic neuron"] * 3 +
            ["motor neuron"] or table[rows[12686]]["motor module"] != "coxa swing"):
        raise ValueError("Unexpected author stimulation or readout cell")
    return namespace["run_LIF_network"], full[np.ix_(indices, indices)].copy(), {
        name: sha256(raw).hexdigest() for name, raw in blobs.items()
    }


def transfer_matrices(graph, pairs):
    graph_id = verify_graph(graph, pairs)
    ids, ptr, cols, count = (np.load(graph / path, mmap_mode="r", allow_pickle=False) for path in GRAPH_FILES)
    with np.load(require(pairs, PAIRS_SHA), allow_pickle=False) as data:
        selected = set(data["edge_ids"].tolist())

    def extract(bodies):
        inc = np.searchsorted(ids, bodies)
        np.testing.assert_array_equal(ids[inc], bodies)
        matrix = np.zeros((len(inc), len(inc)), dtype=np.float64)
        edges = []
        for j, target in enumerate(inc):
            start, stop = map(int, ptr[target:target + 2])
            row = cols[start:stop]
            for i, source in enumerate(inc):
                pos = int(np.searchsorted(row, source))
                if pos < len(row) and row[pos] == source:
                    edge = start + pos
                    if edge in selected:
                        raise ValueError("The spiking candidate touches a learned pair")
                    matrix[i, j] = int(count[edge]) * (-1 if i == 3 else 1)
                    edges.append([bodies[i], bodies[j], int(count[edge]), edge])
        return matrix, edges

    return graph_id, extract(LEFT_BODIES), extract(RIGHT_BODIES)


def simulate(solver, matrix, *, synaptic_mv=.275, current_na=.15):
    weights = matrix.copy()
    weights[4:] = 0.  # match the notebook's output-only motors
    params = {"V_rest": -.052, "V_reset": -.052, "V_thresh": -.045, "V_init": -.052,
              "t_refractory": .0022, "tau_membrane": .020, "tau_synaptic": .005, "t_delay": .0018,
              "membrane_conductance": 10e-9, "w_synaptic": synaptic_mv * 1e-3, "dt": 1e-5,
              "simulation_time": .3, "network_input": current_na * 1e-9, "network_size": len(matrix),
              "network_weights": weights.T}
    drive = np.zeros(len(matrix))
    drive[0] = 1.
    voltage, spikes = solver(params, drive)
    if not np.isfinite(voltage).all():
        raise ValueError("The LIF example returned nonfinite voltage")
    return {"voltage_peak_mv": (voltage.max(axis=0) * 1000).tolist(),
            "spike_ticks_at_10us": [np.flatnonzero(trace).tolist() for trace in spikes.T]}


def resident_point_reference(matrix, synaptic_mv, *, current_na=.15):
    """Mirror the ordinary CPU phases on the isolated microcircuit."""
    weights = matrix.copy() * synaptic_mv
    weights[4:] = 0.
    n = len(weights)
    history = np.zeros((3000, n), dtype=bool)
    voltage = np.full(n, REST)
    peak = voltage.copy()
    trace = np.zeros(n)
    ready_at = np.zeros(n, dtype=np.int64)
    drive = np.zeros(n)
    # Convert 0.15 nA / 10 nS to the exact 0.1 ms per-tick increment.
    drive[0] = (1 - A) * current_na * 100.
    for tick, row in enumerate(history):
        allowed = tick >= ready_at
        voltage[allowed] = REST + A * (voltage[allowed] - REST) + C * trace[allowed]
        trace[allowed] *= B
        row[:] = allowed & (voltage > THRESHOLD)
        if tick >= DELAY:
            arrived = history[tick - DELAY] @ weights
            trace[allowed] += arrived[allowed]
        voltage[allowed] += drive[allowed]
        peak = np.maximum(peak, voltage)
        voltage[row] = REST
        trace[row] = 0.
        ready_at[row] = tick + REFRACTORY
    return {"voltage_peak_before_reset_mv": peak.tolist(),
            "spike_ticks_at_100us": [np.flatnonzero(trace).tolist() for trace in history.T]}


def run(graph, pairs):
    solver, author, hashes = author_input()
    graph_id, (left, left_edges), (right, right_edges) = transfer_matrices(graph, pairs)
    cut = right.copy()
    cut[3] = 0.
    cases = {
        "author": simulate(solver, author),
        "author_no_stimulus": simulate(solver, author, current_na=0.),
        "left_signed_fixed_author_parameters": simulate(solver, left),
        "right_signed_fixed_author_parameters": simulate(solver, right),
        "right_at_current_weight_scale_author_equation": simulate(solver, right, synaptic_mv=.02),
        "right_all_positive_fixed_author_parameters": simulate(solver, np.abs(right)),
        "right_inhibitory_cell_output_cut": simulate(solver, cut),
    }
    if (not all(cases["author"]["spike_ticks_at_10us"]) or
            any(cases["author_no_stimulus"]["spike_ticks_at_10us"])):
        raise RuntimeError("The source-pinned spiking example or its zero-drive control did not discriminate")
    resident = {name: resident_point_reference(matrix, scale)
                for name, matrix, scale in (("left_same_scale_as_author", left, .275),
                                            ("right_same_scale_as_author", right, .275),
                                            ("right_current_scale", right, .02))}
    if any(resident_point_reference(right, .275, current_na=0.)["spike_ticks_at_100us"]):
        raise RuntimeError("The reference produced spikes with zero input from rest")
    return {"scope": "Author's pruned Euler LIF example and bounded CSR substitution, external 0.15 nA only on DN. "
                     "Motor outputs do not feed back. No sensor, body motion, learning or unforced control.",
            "author_revision": REVISION, "author_sources_sha256": hashes, "graph_id": graph_id,
            "tick_s": 1e-5, "bodies_by_group": {"author": AUTHOR_BODIES, "left": LEFT_BODIES, "right": RIGHT_BODIES},
            "author_matrix_pre_post": author.tolist(), "left_matrix_pre_post": left.tolist(),
            "right_matrix_pre_post": right.tolist(), "left_exact_csr_edges": left_edges, "right_exact_csr_edges": right_edges,
            "author_solver_runs": cases, "isolated_resident_point_reference_runs": resident}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.graph, args.pairs)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")

