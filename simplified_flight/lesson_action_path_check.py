"""Test whether a prescribed diagnostic movement changes the delivered heater input."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .cockpit import Cockpit
from .embodied import EmbodiedFlight
from .flight_reinforcement import AristaTonicProbe, VP2
from .lesson_runtime import physical_start_sha256, run_stage
from .pitch_bench import PitchBench
from .plant import GRAVITY
from .resident_pilot import EXTENSOR_BODIES, MOTOR_BODIES, ResidentPilot
from .right_pitch_pulse_check import PREFIX_MS, STICK_PAIRS, SilentProjection
from .right_pitch_train_check import DRIVE_MS, ONSET_DELAY_MS, QUIET_MS, SPACING_MS, PrescribedTrain, _ticks


def run(body, assets, graph):
    ids = np.load(graph / "body_ids.npy", mmap_mode="r", allow_pickle=False)
    thermal = AristaTonicProbe(ids, allocation="per_arista")
    vp2_columns, warm = thermal.project(0, 30., 1)
    _, ambient = thermal.project(0, 25., 1)
    motor = EXTENSOR_BODIES[0]
    onset = _ticks(PREFIX_MS + ONSET_DELAY_MS)
    count = _ticks(PREFIX_MS + ONSET_DELAY_MS + DRIVE_MS + QUIET_MS)
    schedule = list(range(onset, onset + _ticks(DRIVE_MS), _ticks(SPACING_MS)))
    rows = {}
    common_start = None

    class ObservedTrain(PrescribedTrain):
        def advance(self, tick, drive, *, induction, observe_nodes):
            conditions = thermal_phases[-1]
            expected = warm if conditions[1] else ambient
            applied = drive[:, vp2_columns]
            if (tick != conditions[0] or int(induction) != 1
                    or not np.array_equal(applied, np.broadcast_to(expected, applied.shape))):
                raise RuntimeError("temperature input at the resident boundary disagrees with the heater")
            delivered.append(applied[0].tolist())
            # The fixed-event fixture has no induction and rejects that mode.
            return super().advance(tick, drive, induction=0, observe_nodes=observe_nodes)

    for arm, contact, spikes in (("train", True, schedule), ("cut", False, schedule), ("quiet", True, [])):
        cabin = Cockpit(body, asset_manifest=assets, right_knee_actuation=True, stick_contact=contact,
                        neck_reference_support=True, right_knee_passive_centering=True,
                        rest_gravity_mm_s2=-1000 * GRAVITY)
        cortex = ObservedTrain()
        cortex.events = dict.fromkeys(spikes, MOTOR_BODIES.index(motor))
        pilot = ResidentPilot(cortex, ids, SilentProjection(), thermal=thermal)
        flight = EmbodiedFlight(PitchBench(math.radians(4.1)), cabin, pilot, (5., 3.))
        snapshot = flight.checkpoint()
        if common_start is None:
            common_start = snapshot.body.integration_f64_le
        elif common_start != snapshot.body.integration_f64_le:
            raise RuntimeError("contact controls did not start in the same mechanical state")
        thermal_phases, delivered = [], []

        def heat_phase(tick, hold, on):
            body_state = cabin.observe()
            loaded = tuple(pair.count for pair in body_state.contacts if pair.name in STICK_PAIRS)
            temperature = 30. if on else 25.
            thermal_phases.append((tick, on, temperature, math.degrees(flight.plant.pitch_rad),
                                   body_state.controls.pitch, loaded))
            return temperature

        record = run_stage(flight, stage="training", arm="contingent", ticks=count,
                           start_sha256=physical_start_sha256(snapshot), heat_phase=heat_phase,
                           temperature_tolerance_c=.1, heat_error_rad=math.radians(4.))
        if cortex.emitted != spikes or record["samples"][-1][0] + 1 != count:
            raise RuntimeError("incomplete physical diagnostic")
        first_press = next((row[0] for row in thermal_phases if row[4] < 0 and row[5][-1] > 0), None)
        first_cool = next((row[0] for row in thermal_phases if not row[1]), None)
        rows[arm] = {"first_corrective_contact_tick": first_press, "first_heater_off_tick": first_cool,
                     "pitch_end_deg": math.degrees(flight.plant.pitch_rad),
                     "prescribed_motor_ticks": spikes, "held_phases": thermal_phases, "vp2_drive_mv": delivered}

    press, cool = (rows["train"][key] for key in ("first_corrective_contact_tick", "first_heater_off_tick"))
    return {"scope": "Physical control and applied heat check with prescribed motor spikes, no connected CNS",
            "model_tick_ms": .1, "predeclared_start_pitch_deg": 4.1, "threshold_error_deg": 4.,
            "prescribed_motor_body": motor, "vp2_body_ids": [node for _, node, _ in VP2],
            "causal_path_pass": (press is not None and cool is not None and press < cool
                                 and all(rows[arm]["first_heater_off_tick"] is None for arm in ("cut", "quiet"))),
            "arms": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("body", "assets", "graph", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.body, args.assets, args.graph)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("causal_path_pass:", result["causal_path_pass"], flush=True)
