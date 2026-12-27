"""Advance the unmodified full graph from a small, diagnostic displacement.

Read the two previously *predicted* frequencies from the earlier linear job.
Recover spatial voltage shapes by inverse iteration on the reduced characteristic
equation. The advancing implementation never sees q or an expected voltage.
"""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from scipy.sparse import diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigs, spsolve

from .flight_vision import FlightVision
from .graded_equilibrium import tangent
from .live_signed_point import Topology, LivePoint
from .pitch_response import assign
from .point_frontier import chemistry
from .retinal_vertical import published, GRAPH_ID
from .thermal_escape_replay import A, REST, THRESHOLD, DT_MS, DELAY


def recurrent(w):
    _, label = connected_components(w, directed=True, connection="strong")
    size = np.bincount(label)
    cycle = np.union1d(np.flatnonzero(size > 1), label[w.diagonal() != 0])
    return [np.flatnonzero(label == j) for j in cycle[np.argsort(-size[cycle])]]


def shape(d, w, p, r, q):
    filter_gain = q**(-DELAY) * (1-p)/(1-p/q) * (1-r)/(1-r/q)
    residual = diags(q-d) - filter_gain*w
    # Inverse iteration with the numerical root as shift. The previous
    # artifact stores roots only. Check the reconstructed shape explicitly.
    v = spsolve(residual.tocsc(), np.ones(len(d)))
    v /= v[np.argmax(abs(v))]
    if not np.isfinite(v).all():
        raise ArithmeticError("no finite shifted solution")
    return v, float(abs(residual@v).max())


def seed(point, v, q, p, r):
    before = point.checkpoint()
    layers = []
    for (owner, _), op, state in zip(point.owners, point.topology.operators,
                                    before.graded, strict=True):
        src, dst, count, config = op
        ids = owner.source_indices
        z = q[ids]
        release = A*v[ids]/(4*config["rise_mv"]) * (1-p)/(1-p/z)
        # Relative time -1 is the last completed update at the boundary.
        history = state.history.copy()
        for j in range(-len(history), 0):
            history[j % len(history)] += (release*z**j).real
        filtered = (release*z**(-1-DELAY)*(1-r)/(1-r/z)).real
        rate = count*config["max_rate_per_contact_ms"]
        delta = np.bincount(dst, rate*filtered[np.searchsorted(ids, src)],
                            minlength=len(before.v))
        layers.append(replace(state, release=history[-1].copy(), history=history,
                              conductance=state.conductance+delta[owner.target_indices]))
    point.restore(replace(before, v=before.v+v.real, graded=tuple(layers)))


def dc_bounds(w, d):
    # For |z|>=1, the release and receptor filters have gain <=1.
    # Work SCC by SCC. Each positive vector gives a two-sided
    # Collatz-Wielandt bound for the *absolute* zero-frequency gain.
    bounds = []
    expanding = False
    k = diags(1/(1-d)) @ abs(w)
    for ix in recurrent(k):
        sub = k[ix][:, ix]
        if len(ix) < 3:  # scipy's k=1 requires k < N-1
            roots, vec = np.linalg.eig(sub.toarray())
            weight = abs(vec[:, np.argmax(roots.real)])
        else:
            _, vec = eigs(sub, k=1, which="LR", v0=np.ones(len(ix)))
            weight = abs(vec[:, 0])
        if not (np.all(weight > 0) and np.isfinite(weight).all()):
            return dict(outcome="unresolved")
        ratio = (sub@weight)/weight
        bounds.append((float(ratio.min()), float(ratio.max())))
        # Feedforward inhibition outside this SCC does not change its poles.
        expanding |= bool(np.all(w[ix][:, ix].data >= 0) and ratio.min() > 1)
    lo = max((x for x, _ in bounds), default=0.)
    hi = max((x for _, x in bounds), default=0.)
    result = ("contracting" if hi < 1 else
              "positive_growth" if expanding else
              "inconclusive_for_signed_map")
    return dict(lower=lo, upper=hi, outcome=result, cycles=len(bounds))


def routes(graph, rows, kinds, w, d):
    # Entries are destination by source. Freeze only the increment, with
    # the original tonic shunt and resting voltage held fixed everywhere.
    contact = Counter()
    seen = np.full(len(graph.ids), -1, np.intp)
    seen[rows] = np.arange(len(rows))
    for src, dst, count, _ in graph.operators:
        take = (seen[src] >= 0) & (seen[dst] >= 0)
        for x, y, n in zip(seen[src[take]], seen[dst[take]], count[take], strict=True):
            contact[str(kinds[x])+"->"+str(kinds[y])] += int(n)
    pairs = Counter()
    mat = w.tocoo()
    for x, y in zip(kinds[mat.col], kinds[mat.row], strict=True):
        pairs[str(x)+"->"+str(y)] += 1
    print("DARK_PAIRS", dict(pairs), dict(contact), flush=True)
    results = {}
    pre = kinds[mat.col]
    post = kinds[mat.row]
    for name, freeze in (("feedback_to_L1", post == "L1"),
                         ("within_and_between_relays", (pre != "L1") & (post != "L1"))):
        cut = mat.copy()
        cut.data[freeze] = 0.
        cut.eliminate_zeros()
        results[name] = dict(frozen_pairs=int(freeze.sum()), **dc_bounds(cut.tocsr(), d))
    print("DARK_DC", results, flush=True)
    return dict(pairs=dict(pairs), contacts=dict(contact), freeze_at_tonic=results)


def run():
    root, out = Path("resources"), Path("vertical")
    root.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    ref = json.loads(Path("prediction/linear.json").read_text())
    a, _, paths, _ = published(root)
    spec, labels, lock = chemistry(a, root)
    gain, _ = assign(a, root, spec, labels, lock, "no_current")
    vision = FlightVision.from_files(root/"status.csv", root/"body_ids.npy", ray_profile="mcns")
    graph = Topology(a, paths, vision, labels, on_path="relay")
    if (ref["graph"], ref["dt_ms"], ref["delay"], ref["graded"], ref["rest"],
        ref["point_threshold"]) != (GRAPH_ID, DT_MS, DELAY, graph.owned, REST, THRESHOLD):
        raise ValueError("the archived prediction describes another physical system")
    d, w, p, r = tangent(graph)
    blocks = recurrent(w)
    rows = np.concatenate(blocks)
    # No graded path between excited blocks, including via feedforward cells.
    from scipy.sparse.csgraph import breadth_first_order
    for block in blocks:
        reached = breadth_first_order(w.T.tocsr(), int(block[0]), directed=True, return_predecessors=False)
        if len(np.intersect1d(rows, reached)) != len(block):
            raise ValueError("independent block initialization would be invalid")
    amplitude = np.sqrt(np.finfo(float).eps)*(THRESHOLD-REST)
    v = np.zeros(len(a.ids), complex)
    z = np.ones_like(v)
    info = []
    longest = 0
    for block, item in zip(blocks, ref["components"], strict=True):
        kinds = np.array([a.kind[int(a.ids[i])] for i in block])
        sub = w[block][:, block]
        if dict(Counter(kinds)) != item["types"] or sub.nnz != item["internal_edges"]:
            raise ValueError("recurrent component differs from prediction")
        candidate = item["candidate"]
        q = complex(candidate["real"], candidate["imag"])
        period = round(candidate["period_ms"]/DT_MS)
        longest = max(longest, period)
        basis, residual = shape(d[block], sub, p, r, q)
        v[block], z[block] = amplitude*basis, q
        info.append(dict(types=item["types"], root=candidate, ticks=period,
                         characteristic_residual=residual,
                         **routes(graph, block, kinds, sub, d[block])))
    point = LivePoint(graph, gain, rows)
    # One unperturbed step checks the fixed point, including all targets.
    point.advance(0, np.zeros((1, len(a.ids))), induction=0, observe_nodes=rows[:0])
    if point.journal or np.any(point.v != REST) or point.g.any():
        raise ArithmeticError("zero input already moved the dark baseline")
    original = LivePoint(graph, gain, rows)
    seed(original, v, z, p, r)
    initial = original.v[rows]-REST
    # Input is identically zero; no mode is applied after restore.
    drive = np.broadcast_to(np.zeros(len(a.ids)), (longest, len(a.ids)))
    original.advance(0, drive, induction=0, observe_nodes=rows[:0])
    events, observed = original.evidence()
    observed = np.vstack((initial, observed-REST))
    if not np.isfinite(observed).all():
        raise ArithmeticError("nonfinite response")
    t = np.arange(longest+1)
    arrays = {}
    base = 0
    for j, (block, item) in enumerate(zip(blocks, info, strict=True)):
        stop = item["ticks"]
        actual = observed[:stop+1, base:base+len(block)]
        base += len(block)
        prediction = (v[block][None, :]*(z[block[0]]**t[:stop+1])[:, None]).real
        error = abs(actual-prediction)
        scale = np.linalg.norm(actual[0])
        frac = float(np.linalg.norm(actual[-1])/scale)
        pred = float(np.linalg.norm(prediction[-1])/np.linalg.norm(prediction[0]))
        item.update(l2_growth=frac, predicted_l2_growth=pred,
                    max_abs_error_mv=float(error.max()),
                    relative_frobenius_error=float(np.linalg.norm(error)/np.linalg.norm(prediction)),
                    max_absolute_mv=float(abs(actual).max()), cells=len(block))
        arrays.update({f"body_{j}":a.ids[block], f"initial_mode_mv_{j}":v[block],
                       f"observed_norm_mv_{j}":np.linalg.norm(actual, axis=1),
                       f"model_norm_mv_{j}":np.linalg.norm(prediction, axis=1),
                       f"error_max_mv_{j}":error.max(axis=1),
                       f"observed_terminal_mv_{j}":actual[-1]})
        print("DARK_GROWTH", len(block), stop, frac, pred, item["max_abs_error_mv"],
              item["relative_frobenius_error"], item["characteristic_residual"], flush=True)
    result = ("point_involved" if len(events) else
              "observed_one_period_growth" if all(c["l2_growth"]>1 for c in info)
              else "growth_not_reproduced_in_every_component")
    print("DARK_RESULT", result, len(events), amplitude, flush=True)
    data = dict(graph=GRAPH_ID, chemistry=lock, circuit=original.identity,
                nodes=len(a.ids), published_pairs=len(a.weights), graded_pairs=graph.owned,
                zero_step_at_rest=True, dt_ms=DT_MS, delay=DELAY, amplitude_mv=amplitude,
                initial="small modal displacement including delayed history, diagnostic only",
                external_drive=0, induction=0, point_events=len(events), components=info,
                outcome=result, biological_acceptance=False)
    (out/"dark.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    np.savez_compressed(out/"dark.npz", **arrays)


if __name__ == "__main__":
    run()
