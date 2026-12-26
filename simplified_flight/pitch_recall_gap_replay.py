"""Replay a saved pitch probe with identical muscle input at two fork gaps."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .cockpit import DT_S, MotorActivation
from .diagnostic import rotation
from .passive_pitch_contact_check import prepare_passive_pitch_start
from .pitch_bench import GRAVITY, PitchBench


def replay(trace, body, asset_manifest, tilt, fork_offset, gaps):
    with np.load(trace, allow_pickle=False) as data:
        bench, activation = data["bench"], data["activation"]
    stride = round(PitchBench.dt / DT_S)
    if (bench.ndim != 2 or bench.shape[1] != 4 or len(bench) == 0
            or activation.shape != (len(bench) * stride, 2)
            or not np.isfinite(bench).all() or not np.isfinite(activation).all()):
        raise ValueError("invalid saved pitch probe trace")
    results = []
    for gap in gaps:
        cabin = prepare_passive_pitch_start(body, asset_manifest, tilt, spring_reference_rad=0.,
                                           stick_gap_mm=gap, pitch_fork_offset_mm=fork_offset)
        plant = PitchBench(math.radians(tilt))
        commands = []
        for group in activation.reshape(len(bench), stride, 2):
            controls = cabin.observe().controls
            gravity = tuple(rotation(plant.state().quaternion).T @ [0, 0, -GRAVITY * 1000])
            for extensor, flexor in group:
                motors = MotorActivation(rf_tibia_extensor=extensor, rf_tibia_flexor=flexor)
                cabin.step(motors, effective_gravity_mm_s2=gravity)
            state = plant.step(controls.throttle, controls.pitch, controls.yaw, controls.roll)
            commands.append(state.applied[1])
        results.append({
            "gap_mm": gap,
            "max_difference_vs_live_command": float(np.max(np.abs(bench[:, 1] - commands))),
            "terminal_pitch_deg": math.degrees(plant.pitch_rad),
            "net_corrective_command_s": -math.copysign(1., tilt) * PitchBench.dt * sum(commands),
        })
    if results[0]["max_difference_vs_live_command"] > 1e-10:
        raise ValueError("recorded command differs at the original gap")
    return {"scope": "Mechanical replay with fixed recorded right-leg activation",
            "trace": trace.name, "tilt_deg": tilt, "fork_offset_mm": fork_offset, "arms": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--body", type=Path, required=True)
    parser.add_argument("--asset-manifest", type=Path, required=True)
    parser.add_argument("--tilt-deg", type=float, required=True)
    parser.add_argument("--fork-offset-mm", type=float, required=True)
    parser.add_argument("--gap-mm", nargs=2, type=float, required=True, metavar=("ORIGINAL", "CANDIDATE"))
    args = parser.parse_args()
    result = replay(args.trace, args.body, args.asset_manifest, args.tilt_deg, args.fork_offset_mm, args.gap_mm)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
