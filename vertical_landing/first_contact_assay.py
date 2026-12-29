"""Compare recorded cockpit motion with two diagnostic controls on the native plant."""

import argparse
import hashlib
import io
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .native_plant import NativeVerticalPlant, RocketState


TRACE_SHA256 = "34012cd3087440feec5e3998b93f2f8bae51b89a87aa65918e5e8ce778388dad"
DT_S = 0.0001
START_ALTITUDES_M = (1.25, 1.75, 2.25)
TIME_LIMIT_TICKS = 30_000
SOFT_CONTACT_MPS = 2.0
# About 80% of the initial hover thrust, subject to the real engine lag.
REFERENCE_SLIDE_MM = 0.0215


def recorded_slide(trace_path):
    data = trace_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != TRACE_SHA256:
        raise ValueError("Expected the recorded full-CNS/body diagnostic trace")
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        trace = archive["continuous"]
    if trace.shape != (1000, 15) or trace.dtype != np.float64:
        raise ValueError("Unexpected timing or field layout in the source trace")
    times = trace[:, 10]
    if not np.allclose(times, np.arange(1, 1001) * DT_S, atol=1e-12, rtol=0):
        raise ValueError("Source trace does not run on the diagnostic plant clock")
    return trace[:, 9]  # Passive slider position sampled before the body step.


def run_episode(library, start, control, *, limit=TIME_LIMIT_TICKS):
    state = start
    with NativeVerticalPlant(library, start) as plant:
        for index in range(limit):
            prior_time = state.time_s
            state = plant.advance(control(index), DT_S)
            elapsed = state.time_s - prior_time
            if state.contact:
                if not (0.0 < elapsed <= DT_S + 1e-12 and state.altitude_m == 0.0):
                    raise RuntimeError("Invalid terminal event time or location")
                if state.velocity_mps > 0.0:
                    raise RuntimeError("Native first-contact state has upward velocity")
                return state, elapsed
            if abs(elapsed - DT_S) > 1e-12:
                raise RuntimeError("Airborne clock did not advance for a full tick")
    return state, None


def assess(library, trace):
    slide = recorded_slide(trace)
    if not 0.0 < REFERENCE_SLIDE_MM < float(slide.max()):
        raise RuntimeError("Reference command lies outside observed positive slider travel")

    def coast(_tick):
        return 0.0

    def replay(tick):
        return float(slide[tick]) if tick < slide.size else 0.0

    def reference(_tick):
        return REFERENCE_SLIDE_MM

    rows = []
    for altitude in START_ALTITUDES_M:
        start = RocketState(0.0, altitude, -1.0, 100.0, 0.0)
        for label, control in (("zero", coast), ("archived_then_zero", replay),
                               ("constant_reference", reference)):
            terminal, terminal_step_s = run_episode(library, start, control)
            rows.append({
                "start": asdict(start),
                "command_source": label,
                "final": asdict(terminal),
                "terminal_step_s": terminal_step_s,
                "soft_first_contact": terminal.contact
                and -SOFT_CONTACT_MPS <= terminal.velocity_mps <= 0.0,
            })
    coast_rows = [row for row in rows if row["command_source"] == "zero"]
    reference_rows = [row for row in rows if row["command_source"] == "constant_reference"]
    if not all(row["final"]["contact"] and not row["soft_first_contact"] for row in coast_rows):
        raise RuntimeError("Coasting control did not distinguish the soft-contact criterion")
    if not all(row["soft_first_contact"] for row in reference_rows):
        raise RuntimeError("The reference command did not establish feasible soft contact")
    if not any(0.0 < row["terminal_step_s"] < DT_S - 1e-10 for row in coast_rows):
        raise RuntimeError("Coasting control failed to exercise a sub-tick first contact")

    start = RocketState(0.0, START_ALTITUDES_M[0], -1.0, 100.0, 0.0)
    replay_full, _ = run_episode(library, start, replay)
    split_at = 500
    split, _ = run_episode(library, start, replay, limit=split_at)
    replay_restored, _ = run_episode(library, split, lambda tick: replay(tick + split_at))
    if replay_restored != replay_full:
        raise RuntimeError("Native plant restore changed the first-contact state")

    return {
        "scope": "native radial first-contact diagnostic with open-loop commands",
        "trace_sha256": TRACE_SHA256,
        "dt_s": DT_S,
        "time_limit_ticks": TIME_LIMIT_TICKS,
        "soft_first_contact_mps": SOFT_CONTACT_MPS,
        "replay_duration_s": slide.size * DT_S,
        "reference_slide_mm": REFERENCE_SLIDE_MM,
        "replay_restores_same_terminal_state": True,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = assess(args.library, args.trace)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {len(report['rows'])} episode results to {args.output}")


if __name__ == "__main__":
    main()
