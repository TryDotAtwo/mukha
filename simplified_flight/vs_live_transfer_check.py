"""Measure projected VS voltage from the live pitch bench and bound passive DN transfer."""

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .cockpit import DT_S, MotorActivation
from .grating_attitude import GratingProgram
from .grating_attitude_live_check import make_flight
from .lesson_runtime import physical_start_sha256
from .resident_pilot import PilotSnapshot
from .streaming_vs import StreamingVS
from .vs_cockpit_pose_check import accepted_population
from .vs_population_check import V_FLOOR


TICKS_PER_MS = round(.001 / DT_S)
END_MS, START_MS, STOP_MS, SPLIT_MS = 350, 100, 300, 145
ARM_PROGRAMS = {"moving": GratingProgram(0.), "reverse": GratingProgram(0., -1),
                "still": GratingProgram(0., 0), "blank": GratingProgram(0., 0, True)}


class VSObserver:
    """Return neutral test activations while observing the actual held eye images."""

    def __init__(self, rays, population):
        self.detector = StreamingVS(rays, population)
        self.output = None
        self.eye_tick = None

    def advance_held(self, tick, eyes, temperature_c, ticks, *, induction):
        if induction or tick % TICKS_PER_MS or ticks % TICKS_PER_MS or not 0 <= tick - eyes.tick < 200:
            raise ValueError("invalid optical probe phase")
        self.eye_tick = eyes.tick
        self.output = self.detector.advance(tick // TICKS_PER_MS, eyes.right_rgb, ticks // TICKS_PER_MS)
        return (MotorActivation(),) * ticks

    def checkpoint(self):
        return PilotSnapshot(self.detector.time_ms * TICKS_PER_MS, self.detector.checkpoint(), (0., 0.), None)

    def restore(self, state):
        if not isinstance(state, PilotSnapshot) or state.tick != state.circuit.time_ms * TICKS_PER_MS:
            raise ValueError("invalid projected VS probe checkpoint clock")
        self.detector.restore(state.circuit)
        self.output = self.eye_tick = None


def run(body, assets, rays, population, sign, program):
    def build():
        pilot = VSObserver(rays, population)
        return make_flight(body, assets, program, pilot=pilot, initial_deg=sign * 8., rate_deg_s=sign * 20.)

    flight = build()
    voltage, pitch, exposures = [], [], []
    phase_restart = None
    while flight.pilot.detector.time_ms < END_MS:
        flight.advance()
        voltage.extend(flight.pilot.output)
        pitch.append(math.degrees(flight.plant.pitch_rad))
        exposures.append(flight.pilot.eye_tick)
        if flight.pilot.detector.time_ms == SPLIT_MS:
            point = flight.checkpoint()
            if not 0. < point.attitude_grating.state.offset_deg < 30. and program.polarity:
                raise AssertionError("moving probe did not reach a nonzero instrument phase")
            # Bind both the physical instrument and detector state at a non-exposure boundary.
            phase_restart = point
    if phase_restart is None or flight.pilot.detector.time_ms != END_MS:
        raise AssertionError("optical probe did not use the expected physical cadence")
    if program.polarity == 1:
        rebuilt = build()
        rebuilt.restore(phase_restart)
        continuation = []
        while rebuilt.pilot.detector.time_ms < END_MS:
            rebuilt.advance()
            continuation.extend(rebuilt.pilot.output)
        if (np.asarray(continuation).tobytes() != np.asarray(voltage[SPLIT_MS:]).tobytes() or
                rebuilt.pilot.checkpoint() != flight.pilot.checkpoint()):
            raise AssertionError("fresh flight did not reproduce the moving VS trace")
    return np.asarray(voltage), pitch, exposures, phase_restart


def check(body, assets, bundle, parent, trace):
    rays, population, parent_sha = accepted_population(bundle, parent)
    report = {}
    arrays = {}
    for sign in (-1, 1):
        rows = {name: run(body, assets, rays, population, sign, program)
                for name, program in ARM_PROGRAMS.items()}
        stationary, pitch, exposures, stationary_state = rows["still"]
        if exposures != [i//4 * 200 for i in range(END_MS//5)] or not sign * (pitch[-1] - pitch[0]) > 5.:
            raise AssertionError("bench motion or eye exposure cadence differs from the probe")
        for name, (voltage, other_pitch, other_exposures, state) in rows.items():
            if other_pitch != pitch or other_exposures != exposures:
                raise AssertionError("visual interventions changed diagnostic physical starts")
            delta = voltage - stationary
            arrays[f"{sign:+d}_{name}_vs_mv"] = voltage
            report[f"{sign:+d}_{name}"] = {
                "window_signed_mean_mv": float(delta[START_MS:STOP_MS].mean()),
                "max_dv_from_detector_rest_mv": float(voltage.max()),
                "min_dv_from_detector_rest_mv": float(voltage.min()),
                "instrument_phase_offset_deg_at_split": state.attitude_grating.state.offset_deg,
            }
        arrays[f"{sign:+d}_pitch_deg_at_step_end"] = np.asarray(pitch)
        arrays[f"{sign:+d}_eye_exposure_start_ticks"] = np.asarray(exposures)
        moving_state = rows["moving"][3]
        modified = replace(moving_state, attitude_grating=stationary_state.attitude_grating)
        if physical_start_sha256(moving_state) == physical_start_sha256(modified):
            raise AssertionError("lesson start identity ignored the moving instrument")
    comparisons = all(
        sign * report[f"{sign:+d}_moving"]["window_signed_mean_mv"] <= -V_FLOOR
        and sign * report[f"{sign:+d}_reverse"]["window_signed_mean_mv"] >= V_FLOOR
        for sign in (-1, 1)
    )
    maximum = max(row["max_dv_from_detector_rest_mv"] for row in report.values())
    np.savez_compressed(trace, **arrays)
    return {
        "scope": "live physical pitch and online projected VS; isolated mathematical passive DN bound",
        "parent_vs_result_sha256": parent_sha,
        "test_body_sha256": hashlib.sha256(body.read_bytes()).hexdigest(),
        "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
        "model_tick_ms": 1000 * DT_S, "vs_sample_ms": 1, "eye_exposure_ms": 20,
        "readout_window_ms": [START_MS, STOP_MS], "split_ms": SPLIT_MS, "duration_ms": END_MS,
        "vs_live_direction_and_reversal_pass": comparisons, "fresh_restore_bitwise_vs": True,
        "sign_floor_mv": V_FLOOR, "conditions": report,
        "passive_DNOVS2_11872": {
            "scope": "shared rest, zero initial evoked voltage, only leak and nonnegative passive coupling to VS",
            "postsynaptic_max_evoked_mv_upper_bound": maximum,
            "pinned_point_model_rest_mv": -52., "pinned_point_model_threshold_mv": -45.,
            "passive_only_can_be_ruled_out_from_point_rest": maximum <= 7.,
            "minimum_baseline_mv_for_possible_first_spike_even_with_unit_transfer": -45. - maximum,
        },
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("body", "assets", "bundle", "parent", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    trace = args.output.with_suffix(".npz")
    if args.output.exists() or trace.exists():
        raise FileExistsError(args.output)
    result = check(args.body, args.assets, args.bundle, args.parent, trace)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
