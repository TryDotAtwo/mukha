"""Test the pinned CPG candidate in the full embodied point circuit."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import numpy as np

from .cockpit import Cockpit
from .loaded_pitch_visual_check import ForceTracePilot, contrast, first_delta, metrics, record
from .passive_pitch_contact_check import prepare_passive_pitch_start
from .pitch_bench import PitchBench
from .resident_passive_pitch_check import episode
from .plant import GRAVITY
from .resident_pilot import MOTOR_BODIES, RightKneeInput, compact_indices
from .resident_pitch_check import CpuCircuit
from .resident_visual_motion import DNOVS2_RIGHT
from .resident_visual_motion_check import NoDirectPointDrive
from .streaming_vs import StreamingVS
from .vs_cockpit_pose_check import accepted_population


CANDIDATE = Path(__file__).resolve().parents[1] / "remote_work/pitch_cpg_spiking_v2_20261130.json"
CANDIDATE_SHA = "c48d490e35f43941f04a8162849d652c1c4bf164f53fd0ff315f609c95af0c1f"
CORE = (10045, 800288, 903216, 803183)
READOUTS = (*MOTOR_BODIES, DNOVS2_RIGHT, *CORE, 902476, 800549, 941319)
TILT = 12
STEPS = 20


def load_candidate():
    raw = CANDIDATE.read_bytes()
    if sha256(raw).hexdigest() != CANDIDATE_SHA:
        raise ValueError("CPG spiking parent differs from the verified CPG report")
    source = json.loads(raw)
    if source["bodies_by_group"]["right"] != [*CORE, *MOTOR_BODIES]:
        raise ValueError("The candidate's right neural/motor boundary differs")
    return source


def apply_candidate(ctx, source, *, side="right"):
    core = tuple(source["bodies_by_group"][side][:4])
    edge_rows = [row for row in source[f"{side}_exact_csr_edges"] if row[0] in core]
    ids, ptr, cols, counts = (ctx[name] for name in ("ids", "row", "col", "counts"))
    selected = set(ctx["pairs"]["edge_ids"].tolist())
    for pre, post, count, edge in edge_rows:
        a, b = compact_indices(ids, (pre, post))
        if not ptr[b] <= edge < ptr[b + 1] or cols[edge] != a or count != counts[edge] or edge in selected:
            raise ValueError(f"Candidate is incompatible with CSR edge {edge}")
    for pre, post, count, edge in edge_rows:
        if ctx["weight"][edge] != .02 * count:
            raise ValueError(f"Pinning candidate precondition failed for edge {edge}")
        ctx["weight"][edge] = (-.275 if pre == core[-1] else .275) * count
    return edge_rows


class CpgDriveCircuit(CpuCircuit):
    """Translate the author's DC input into the ordinary tick for DNg100 alone."""
    def __init__(self, ctx, boundary_dir, *, apl_native_library, driver=CORE[0], cuda_toolkit_bin=None):
        super().__init__(ctx, boundary_dir, apl_native_library=apl_native_library, sparse_point_route=True,
                         cuda_toolkit_bin=cuda_toolkit_bin)
        self.source, = compact_indices(ctx["ids"], (driver,))
        self.drive_mv = 15. * (1. - float(self.reference.a))
        self.delta_mv = self.drive_mv

    def advance(self, start_tick, point_inputs, *, induction, observe_nodes):
        if induction != 0 or (point_inputs[:, self.source] != 0.).any():
            raise ValueError("The DNg100 probe expects a dedicated input and induction off")
        point_inputs[:, self.source] = self.delta_mv
        try:
            return super().advance(start_tick, point_inputs, induction=induction, observe_nodes=observe_nodes)
        finally:
            point_inputs[:, self.source] = 0.


def run(args):
    start = time.monotonic()
    candidate = load_candidate()
    rays, population, visual_parent = accepted_population(args.visual_worker, args.visual_parent)
    body = prepare_passive_pitch_start(args.body, args.asset_manifest, TILT)
    neutral = Cockpit(args.body, asset_manifest=args.asset_manifest, right_knee_actuation=True,
                      right_knee_passive_centering=True, neck_reference_support=True, right_knee_sensing=True,
                      pitch_contact_force_sensing=True, rest_gravity_mm_s2=-1000 * GRAVITY)
    knee = RightKneeInput(neutral.observe().right_knee_opening_rad, 2.)
    origin = body.snapshot()
    if origin.tick != 0 or sum(body.observe().pitch_contact_normal_force_model_units[1]) <= 0.:
        raise ValueError("The preloaded right extensor face is not engaged")
    if args.preflight:
        print("Worker inputs and fixed right CPG scope resolve with loaded force", flush=True)
        return

    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph
    if candidate["graph_id"] != GRAPH_ID:
        raise ValueError("The candidate comes from a different graph")
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    edge_rows = apply_candidate(ctx, candidate)
    ids = ctx["ids"]
    owner = CpgDriveCircuit(ctx, args.boundary_dir, apl_native_library=args.apl_native_library)
    del ctx
    origin_cns = owner.checkpoint()
    rows, stats = {}, {}
    for arm, enabled in (("moving", True), ("vision_cut", False)):
        body.restore(origin)
        owner.restore(origin_cns)
        bench = PitchBench(math.radians(TILT))
        pilot = ForceTracePilot(owner, ids, NoDirectPointDrive(), StreamingVS(rays, population),
                                coupling_enabled=enabled, monitor_bodies=READOUTS[len(MOTOR_BODIES) + 1:],
                                right_knee=knee)
        flight = episode(bench, body, pilot, 1)
        rows[arm] = record(flight, STEPS)
        values = rows[arm]
        stats[arm] = metrics(values, 1)
        stats[arm]["all_spike_ticks"] = dict(zip(map(str, READOUTS),
                                               [np.flatnonzero(s).tolist() for s in values["spikes"].T], strict=True))
        stats[arm]["all_peak_voltage_mv"] = dict(zip(map(str, READOUTS),
                                                     values["point_voltage"].max(axis=0).tolist(), strict=True))
        if not stats[arm]["all_spike_ticks"][str(CORE[0])]:
            raise RuntimeError("The DNg100 positive stimulus did not engage")
        print(arm, stats[arm], flush=True)

    paired = contrast(rows["moving"], rows["vision_cut"])
    dn_column = READOUTS.index(CORE[0])
    paired["dng_first_differing_spike_tick"] = first_delta(rows["moving"]["spikes"][:, dn_column],
                                                           rows["vision_cut"]["spikes"][:, dn_column])
    paired["additional_signed_correction_deg"] = (
        stats["vision_cut"]["final_pitch_deg"] - stats["moving"]["final_pitch_deg"])
    args.output.mkdir(exist_ok=True, parents=True)
    trace = args.output / "cpg_context_traces.npz"
    np.savez_compressed(trace, **{f"{arm}_{name}": value for arm in rows for name, value in rows[arm].items()})
    result = {"scope": "Full MaleCNS active diagnostic with author DC input on DNg100, selective right CPG weights "
                       "and matched vision cut. No imposed motor events, heat or induction.",
              "graph_sha256": GRAPH_ID, "graph_nodes": len(ids), "graph_pairs": 25587572,
              "candidate_sha256": CANDIDATE_SHA, "visual_parent_sha256": visual_parent,
              "dng_increment_per_tick_mv": owner.delta_mv, "posed_deg": TILT, "readouts": READOUTS,
              "candidate_edges": edge_rows, "traces_sha256": sha256(trace.read_bytes()).hexdigest(),
              "arms": stats, "paired": paired, "wall_s": time.monotonic() - start}
    with (args.output / "cpg_context_result.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("graph-dir", "pairs", "library-dir", "boundary-dir", "body", "asset-manifest",
                 "visual-worker", "visual-parent", "apl-native-library", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    run(parser.parse_args())

