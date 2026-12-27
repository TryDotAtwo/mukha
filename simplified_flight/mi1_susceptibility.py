"""Separate the local leakage bound from same-site closed-loop susceptibility.

This uses only the linearized system near its dark equilibrium. A nonzero
residue is evidence of access to a pole, not a prediction in mV/pA.
"""
import json
from pathlib import Path
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from .flight_vision import FlightVision
from .graded_dark import recurrent
from .graded_equilibrium import tangent
from .live_signed_point import Topology
from .point_frontier import chemistry
from .retinal_vertical import published, GRAPH_ID
from .thermal_escape_replay import A, DT_MS, DELAY, REST, THRESHOLD


def residues(d, w, p, r, q):
    gain = q**(-DELAY) * (1-p)/(1-p/q) * (1-r)/(1-r/q)
    slope = -gain/q * (DELAY + p/(q-p) + r/(q-r))
    mat = diags(q-d) - gain*w
    # Analytic transpose (not Hermitian). Compute left and right modes
    # in the physical voltage basis, with the input applied before release.
    modes, errors = [], []
    for side in (mat, mat.T):
        vec = spsolve(side.tocsc(), np.ones(len(d)))
        vec /= np.max(abs(vec))
        errors.append(float(np.max(abs(side@vec))))
        modes.append(vec)
    right, left = modes
    denominator = left @ (right - slope*(w@right))
    answer = (q/A)*left*right/denominator
    if not np.isfinite(answer).all():
        raise ValueError("unresolved transfer pole")
    return answer, errors, float(abs(denominator))


def span(x):
    return [float(v) for v in (x.min(), x.mean(), x.max())]


def run():
    root, out = Path("resources"), Path("vertical")
    root.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    ref = json.loads(Path("prediction/linear.json").read_text())
    a, _, paths, _ = published(root)
    _, labels, lock = chemistry(a, root)
    vision = FlightVision.from_files(root/"status.csv", root/"body_ids.npy", ray_profile="mcns")
    graph = Topology(a, paths, vision, labels, on_path="relay")
    if (ref["graph"], ref["dt_ms"], ref["delay"], ref["graded"], ref["rest"],
        ref["point_threshold"]) != (GRAPH_ID, DT_MS, DELAY, graph.owned, REST, THRESHOLD):
        raise ValueError("incompatible archived roots")
    d, w, p, r = tangent(graph)
    kind = np.array([a.kind[int(b)] for b in a.ids])
    shunt = -np.log(d/A)/DT_MS
    tau = -DT_MS/np.log(d)
    result = dict(graph=GRAPH_ID, initial="dark equilibrium", chemistry=lock, dt_ms=DT_MS,
                  units="normalized per unit voltage increment before graded release",
                  ordering=["min","mean","max"], passive={}, components=[],
                  quantitative_closed_loop_pA=False, biology_passed=False)
    obs = np.isin(kind, ["L1","Mi1","Tm3"])
    data = dict(body_id=a.ids[obs], kind=kind[obs].astype(str), clamped_tau_ms=tau[obs],
                tonic_rate_per_ms=shunt[obs])
    for name in sorted(set(kind[obs])):
        take = kind == name
        finite = take & (shunt > 0)
        row = dict(n=int(take.sum()), passive_ms=span(tau[take]),
                   no_tonic=int((take & ~finite).sum()), fixed_rate_zero_leak_ms=span(1/shunt[finite]))
        print("SHUNT", name, row, flush=True)
        result["passive"][name] = row
    for j,(block, item) in enumerate(zip(recurrent(w), ref["components"], strict=True)):
        if len(block)!=item["cells"]:
            raise ValueError("mismatched component")
        candidate = item["candidate"]
        q = complex(candidate["real"], candidate["imag"])
        diagonal, err, divisor = residues(d[block], w[block][:,block], p, r, q)
        print("POLE", len(block), err, divisor, flush=True)
        row = dict(cells=len(block), root=candidate, right_left_residual=err,
                   normalization_abs=divisor, same_site={})
        for name in sorted(set(kind[block])):
            take = kind[block] == name
            same = abs(diagonal[take])
            site = np.flatnonzero(take)[np.argmax(same)]
            summary = dict(n=int(take.sum()), residue_abs=span(same),
                           numerical_zeros=int((same==0).sum()),
                           max_body=int(a.ids[block[site]]))
            row["same_site"][name] = summary
            print("DIAGONAL", len(block), name, summary, flush=True)
        result["components"].append(row)
        data["component_body_"+str(j)] = a.ids[block]
        data["current_residue_"+str(j)] = diagonal
    (out/"susceptibility.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    np.savez_compressed(out/"susceptibility.npz", **data)


if __name__=="__main__":
    run()
