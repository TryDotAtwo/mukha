"""Observe the live VS response to a held angle with zero craft angular velocity."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from .cockpit import Cockpit
from .embodied import EmbodiedFlight
from .grating_attitude import GratingProgram
from .grating_attitude_live_check import TARGET
from .pitch_bench import PitchBench
from .plant import GRAVITY
from .vs_cockpit_pose_check import accepted_population
from .vs_live_transfer_check import END_MS, START_MS, STOP_MS, V_FLOOR, VSObserver


ANGLES = (-8, 0, 8)
PHASES = (0, 120, 240)
POLARITIES = (-1, 0, 1)


def observe(args, rays, population, angle_deg, phase, polarity):
    angle_rad = math.radians(angle_deg)
    cockpit = Cockpit(args.body, asset_manifest=args.assets, rest_gravity_mm_s2=-1000 * GRAVITY,
                      right_knee_actuation=True, neck_reference_support=True, stick_contact=False)
    observer = VSObserver(rays, population)
    flight = EmbodiedFlight(PitchBench(angle_rad), cockpit, observer, TARGET,
                            attitude_grating=GratingProgram(phase, polarity))
    voltage, exposure = [], []
    while observer.detector.time_ms < END_MS:
        flight.advance()
        voltage.extend(observer.output)
        exposure.append(observer.eye_tick)
    if (len(voltage) != END_MS or flight.plant.velocity != 0.0
            or not math.isclose(flight.plant.pitch_rad, angle_rad, rel_tol=0.0, abs_tol=1e-15)
            or exposure != [i // 4 * 200 for i in range(END_MS // 5)]):
        raise AssertionError("Held-angle experiment changed the actual angle, rate or timing")
    return np.asarray(voltage)


def run(args):
    rays, population, parent_sha = accepted_population(args.worker, args.parent)
    rows = {}
    arrays = {}
    signed_values = []
    zeros_equal = True
    for angle in ANGLES:
        for phase in PHASES:
            control = observe(args, rays, population, angle, phase, 0)
            prefix = f"a{angle:+d}_p{phase}"
            arrays[f"{prefix}_pol0"] = control
            for polarity in (-1, 1):
                condition = f"{prefix}_pol{polarity:+d}"
                voltage = observe(args, rays, population, angle, phase, polarity)
                arrays[condition] = voltage
                contrast = float((voltage - control)[START_MS:STOP_MS].mean())
                if angle == 0:
                    zeros_equal &= voltage.tobytes() == control.tobytes()
                    signed = None
                else:
                    signed = math.copysign(1.0, -angle * polarity) * contrast
                    signed_values.append(signed)
                rows[condition] = {"moving_minus_stationary_mv": contrast, "signed_mv": signed}
    if not zeros_equal:
        raise AssertionError("Zero-angle speed control did not match its stationary texture")
    np.savez_compressed(args.output.with_suffix(".npz"), **arrays)
    return {
        "schema": "mukha.held-pitch-vs-optical.v1",
        "scope": "Physical optical instrument at held angle with isolated VS and contact cut.",
        "source_body_sha256": sha256(args.body.read_bytes()).hexdigest(),
        "population_parent_sha256": parent_sha,
        "traces_sha256": sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
        "angles_deg": list(ANGLES),
        "angular_velocity_deg_s": 0,
        "initial_optical_phases_deg": list(PHASES),
        "contrast_window_ms": [START_MS, STOP_MS],
        "fixed_expected_sign_floor_mv": V_FLOOR,
        "minimum_signed_mv": min(signed_values),
        "zero_angle_tracks_stationary_bitwise": zeros_equal,
        "direction_across_phases": min(signed_values) >= V_FLOOR,
        "conditions": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("body", "assets", "worker", "parent", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        raise FileExistsError(args.output)
    args.output.write_text(json.dumps(run(args), indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
