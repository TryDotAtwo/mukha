"""One-step optical lesson input and checkpoint check for the combined CPU worker."""

import math

import numpy as np

from .cockpit import Cockpit
from .embodied import EmbodiedFlight
from .flight_reinforcement import AristaTonicProbe, VP2
from .grating_attitude import GratingProgram
from .lesson_runtime import physical_start_sha256, retained_probe_snapshot, run_stage
from .pitch_bench import PitchBench
from .plant import GRAVITY
from .resident_visual_motion import ResidentVisualMotionPilot
from .resident_visual_motion_check import NoDirectPointDrive
from .streaming_vs import StreamingVS


class _ObservedCircuit:
    """Forward the real solver call and retain only its seven VP2 input columns."""

    def __init__(self, circuit):
        self.backend = circuit
        self.inputs = []
        self.vp2_nodes = [node for node, _, _ in VP2]

    def __getattr__(self, name):
        return getattr(self.backend, name)

    @property
    def _point_callback(self):
        return self.backend._point_callback

    @_point_callback.setter
    def _point_callback(self, callback):
        self.backend._point_callback = callback

    def advance(self, start_tick, point_inputs, *, induction, observe_nodes):
        vp2 = point_inputs[:, self.vp2_nodes]
        visual = self._point_callback is not None
        result = self.backend.advance(start_tick, point_inputs, induction=induction,
                                      observe_nodes=observe_nodes)
        self.inputs.append((start_tick, induction, visual, vp2))
        return result


def run_lesson_smoke(args, ids, circuit, rays, population):
    """Return the engineering result and restore the supplied idle tick-zero owner.

    Uses args.body and args.asset_manifest. The four arms are independent input
    cases, and the yoked command is a one-step test input. The ambient
    continuation is immediate and exercises the recall restore path only.
    """
    if circuit.tick != 0 or circuit._point_callback is not None:
        raise ValueError("optical lesson smoke requires an idle tick-zero circuit")
    thermal = AristaTonicProbe(ids, allocation="per_arista")
    observed = _ObservedCircuit(circuit)

    def make_flight(start_tick):
        body = Cockpit(args.body, asset_manifest=args.asset_manifest, right_knee_actuation=True,
                       right_knee_passive_centering=True, right_knee_sensing=True,
                       neck_reference_support=True, rest_gravity_mm_s2=-1000. * GRAVITY)
        pilot = ResidentVisualMotionPilot(observed, ids, NoDirectPointDrive(),
                                          StreamingVS(rays, population), coupling_enabled=True,
                                          thermal=thermal)
        return EmbodiedFlight(PitchBench(math.radians(8.)), body, pilot, (5., 3.),
                              neural_start_tick=start_tick, attitude_grating=GratingProgram(0.))

    flight = make_flight(0)
    ticks = flight.neural_ticks
    if ticks != 50:
        raise ValueError("optical lesson smoke expects one 5 ms vehicle step")
    ambient, warm = 25., 30.
    expected_vp2 = {temperature: thermal.project(0, temperature, ticks)[1]
                    for temperature in (ambient, warm)}
    initial = flight.checkpoint()
    initial_physical = physical_start_sha256(initial)
    initial_knee = flight.cockpit.observe().right_knee_opening_rad

    def check_stage(flight, *, stage, arm, start, start_tick, expected_heat, expected_induction):
        temperature = warm if expected_heat else ambient
        phase_calls = []

        def heat_phase(tick, hold, heater):
            phase_calls.append((tick, hold, heater))
            return warm if heater else ambient

        donor = [expected_heat] * ticks if stage == "training" and arm in ("yoked", "induction_off") else None
        observed.inputs.clear()
        record = run_stage(flight, stage=stage, arm=arm, ticks=ticks, start_sha256=start,
                           heat_phase=heat_phase, temperature_tolerance_c=.1, ambient_c=ambient,
                           heat_error_rad=math.radians(4.), record_training_knee=True, donor_heat=donor)
        if phase_calls != [(start_tick, ticks, expected_heat)] or len(observed.inputs) != 1:
            raise AssertionError(f"{arm}/{stage}: heat or solver call was outside its held step")
        actual_tick, induction, visual, vp2 = observed.inputs[0]
        if (actual_tick != start_tick or induction != int(expected_induction) or not visual
                or not np.array_equal(vp2, np.broadcast_to(expected_vp2[temperature], (ticks, len(VP2))))):
            raise AssertionError(f"{arm}/{stage}: solver did not receive the expected VP2, VS or induction input")
        samples = record["samples"]
        if ([sample[0] for sample in samples] != list(range(start_tick, start_tick + ticks))
                or any(sample[2:5] != [expected_heat, temperature, expected_induction] for sample in samples)):
            raise AssertionError(f"{arm}/{stage}: lesson observations disagree with the applied phase")
        if stage == "training" and samples[0][5] != initial_knee:
            raise AssertionError(f"{arm}/{stage}: recorded initial knee differs from the physical observation")
        return record

    results = {}
    try:
        for arm, heat, induction in (("contingent", True, True), ("yoked", False, True),
                                     ("induction_off", True, False), ("movement_only", False, True)):
            flight.restore(initial)
            results[arm] = check_stage(flight, stage="training", arm=arm, start=initial_physical,
                                       start_tick=0, expected_heat=heat, expected_induction=induction)
            if arm == "contingent":
                trained = flight.checkpoint()
        if len({row["neural_before_sha256"] for row in results.values()}) != 1:
            raise AssertionError("optical training input cases did not share the same neural state")

        rebound = retained_probe_snapshot(initial, trained)
        recalled = make_flight(rebound.neural_start_tick)
        continuations = []
        for _ in range(2):
            recalled.restore(rebound)
            continuations.append(check_stage(recalled, stage="after", arm="contingent",
                                             start=initial_physical, start_tick=ticks,
                                             expected_heat=False, expected_induction=False))
        if (continuations[0] != continuations[1] or
                results["contingent"]["neural_after_sha256"] != continuations[0]["neural_before_sha256"]):
            raise AssertionError("optical lesson continuation did not reproduce from the rebound checkpoint")
        return {
            "scope": "live optical lesson wiring, one 5 ms step per arm and immediate ambient continuation",
            "wiring_pass": True,
            "training_ticks_per_arm": ticks,
            "knee_opening_at_start_rad": initial_knee,
            "vp2_body_ids": [body for _, body, _ in VP2],
            "vp2_voltage_increment_mv": {str(temp): kicks.tolist() for temp, kicks in expected_vp2.items()},
            "training": results,
            "immediate_ambient_continuation": continuations[0],
            "continuation_checkpoint_exact": True,
        }
    finally:
        circuit.restore(initial.pilot.circuit)
