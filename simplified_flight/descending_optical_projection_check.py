"""Measure target-specific optical drives before fitting any relay transfer."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from .cockpit import Cockpit, MotorActivation
from .embodied import EmbodiedFlight
from .pitch_bench import PitchBench
from .plant import GRAVITY
from .prepare_descending_optical_projection import CONVERGENCE_FAMILIES
from .streaming_vs import StreamingVS
from .vs_cockpit_pose_check import accepted_population
from .vs_live_transfer_check import ARM_PROGRAMS, END_MS, START_MS, STOP_MS, TICKS_PER_MS
from .vs_population_check import CENSUS_SHA


RELAYS = (11117, 40829)
TARGET_DNS = (515575, 10264)
ANGLES = (-8, 8)
FLOOR = 1e-8
LP_LEAK = math.exp(-1. / 10.)


def make_projection(projection, census_bytes, population, *, relay_order=RELAYS):
    if (sha256(census_bytes).hexdigest() != CENSUS_SHA
            or projection["vs_census_sha256"] != CENSUS_SHA):
        raise ValueError("The optical projection needs the frozen VS census")
    bodies = [int(body) for body in json.loads(census_bytes)["motion_body_column_support"]]
    supported = np.asarray(population[1].sum(axis=1)).ravel() > 0.
    if (bodies != projection["motion_body_order"] or list(relay_order) != projection["relay_order"]
            or [body for body, active in zip(bodies, supported, strict=True) if active]
            != projection["supported_motion_bodies"]):
        raise ValueError("Projection order and frozen detector support differ")
    positions = {body: i for i, body in enumerate(bodies)}
    inhibitory = sorted({row[0] for row in projection["opponent_lpi_to_relay_rows"]})
    supported_ids = set(projection["supported_motion_bodies"])

    def rows_to_matrix(rows, source_ids, target_ids, supported_sources):
        weights = np.zeros((len(target_ids), len(source_ids)))
        totals = np.zeros(len(target_ids), dtype=np.int64)
        coverage = np.zeros_like(totals)
        index = {cell: j for j, cell in enumerate(target_ids)}
        for source, post, count, _ in rows:
            j = index[post]
            if not isinstance(count, int) or count <= 0:
                raise ValueError("Invalid contact count")
            totals[j] += count
            if source in supported_sources:
                weights[j, source_ids[source]] += count
                coverage[j] += count
        if np.any(totals == 0):
            raise ValueError("Missing source contacts for a projection target")
        return weights / totals[:, None], totals, coverage

    exc, exc_total, exc_covered = rows_to_matrix(projection["direct_rows"], positions, relay_order, supported_ids)
    lpi, _, lpi_covered = rows_to_matrix(projection["opponent_motion_to_lpi_rows"],
                                        positions, inhibitory, supported_ids)
    lpi_index = {cell: i for i, cell in enumerate(inhibitory)}
    inh, inh_total, inh_covered = rows_to_matrix(projection["opponent_lpi_to_relay_rows"], lpi_index, relay_order,
                                                 {cell for cell, n in zip(inhibitory, lpi_covered, strict=True) if n})
    return (exc, lpi, inh), {
        "direct_total_contacts": exc_total.tolist(), "direct_supported_contacts": exc_covered.tolist(),
        "lpi_total_output_contacts": inh_total.tolist(), "lpi_output_contacts_with_supported_input": inh_covered.tolist(),
    }


class RelayObserver:
    def __init__(self, rays, population, matrices):
        self.detector = StreamingVS(rays, population)
        self.exc, self.lpi, self.inh = matrices
        self.opponent_state = np.zeros(len(self.lpi))
        self.drives = []

    def observe(self, activity):
        self.opponent_state = LP_LEAK * self.opponent_state + (1 - LP_LEAK) * (self.lpi @ activity)
        self.drives.append((self.exc @ activity, self.inh @ self.opponent_state))

    def advance_held(self, tick, eyes, temperature_c, ticks, *, induction):
        if induction or tick % TICKS_PER_MS or ticks % TICKS_PER_MS or not 0 <= tick - eyes.tick < 200:
            raise ValueError("Invalid optical probe phase")
        self.detector.advance(tick // TICKS_PER_MS, eyes.right_rgb, ticks // TICKS_PER_MS,
                              observe_motion=self.observe)
        return (MotorActivation(),) * ticks


def run(args):
    raw_projection = args.projection.read_bytes()
    projection = json.loads(raw_projection)
    rays, population, parent = accepted_population(args.worker, args.parent)
    relay_order = tuple(CONVERGENCE_FAMILIES) if args.convergence else RELAYS
    matrices, support = make_projection(projection, args.census.read_bytes(), population, relay_order=relay_order)
    cockpit = Cockpit(args.body, asset_manifest=args.asset_manifest, right_knee_actuation=True,
                      neck_reference_support=True, stick_contact=False, rest_gravity_mm_s2=-1000 * GRAVITY)
    start = cockpit.snapshot()
    arrays, comparisons = {}, {}
    for tilt in ANGLES:
        for name, program in ARM_PROGRAMS.items():
            cockpit.restore(start)
            observer = RelayObserver(rays, population, matrices)
            angle = math.radians(tilt)
            flight = EmbodiedFlight(PitchBench(angle), cockpit, observer, (5., 3.), attitude_grating=program)
            steps = 1 if args.preflight else END_MS // 5
            for _ in range(steps):
                flight.advance()
            if (len(observer.drives) != steps * 5 or flight.plant.velocity != 0.
                    or not math.isclose(flight.plant.pitch_rad, angle, abs_tol=1e-15, rel_tol=0.)):
                raise RuntimeError("Optical interventions changed physical pitch or observation cadence")
            if args.preflight:
                print("Actual optical projection entry point receives the declared rays and relay identities")
                return None
            arrays[f"{tilt:+d}_{name}"] = np.asarray(observer.drives)
        mean = {name: arrays[f"{tilt:+d}_{name}"][START_MS:STOP_MS].mean(axis=0) for name in ARM_PROGRAMS}
        delta = mean["moving"] - mean["reverse"]
        comparisons[str(tilt)] = {
            "moving_minus_reverse_by_channel": delta.tolist(),
            "mean_channel_by_arm": {name: value.tolist() for name, value in mean.items()},
        }
    # LPT27 and LPT30 receive d input. The other declared c/d projections
    # receive c input. Keep the signs separate before any summation.
    negative_tilt_sign = np.array([1 if body in (11117, 12973) else -1 for body in relay_order])
    checks = {}
    for tilt, polarity in ((-8, 1), (8, -1)):
        direct, opponent = np.asarray(comparisons[str(tilt)]["moving_minus_reverse_by_channel"])
        signs = polarity * negative_tilt_sign
        checks[str(tilt)] = (signs * direct > FLOOR) & (-signs * opponent > FLOOR)
    trace = args.output / "descending_optical_projection_traces.npz"
    np.savez_compressed(trace, **arrays)
    return {"scope": "Held physical bench and opposing moving instrument pixels. Contact-weighted optical "
                     "activities on a frozen ray support. No conversion to synaptic voltage, no motor drive.",
            "projection_sha256": sha256(raw_projection).hexdigest(), "vision_parent_sha256": parent,
            "source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(), "relay_order": relay_order,
            "downstream_body_candidates": TARGET_DNS, "trace_axes": ["time_ms", "channel", "relay"],
            "channels": ["direct", "opponent"], "analysis_window_ms": [START_MS, STOP_MS],
            "coverage": support, "dimensionless_sign_floor": FLOOR,
            "tracks_both_optical_directions_on_both_channels": all(bool(row.all()) for row in checks.values()),
            "sign_checks_by_angle_and_relay": {tilt: row.tolist() for tilt, row in checks.items()},
            "conditions": comparisons, "trace_sha256": sha256(trace.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("body", "asset-manifest", "worker", "parent", "census", "projection", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--convergence", action="store_true")
    args = parser.parse_args()
    result = run(args)
    if result is not None:
        with (args.output / "descending_optical_projection_result.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
