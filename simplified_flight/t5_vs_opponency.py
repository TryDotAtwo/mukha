"""Small deterministic engineering check for two signed T5 paths to VS.

The three pairs are from the pinned MaleCNS incoming CSR. Input voltages are
diagnostic probes at T5c and T5d, with no optical stimulus or full graph loaded.
Run with python -m simplified_flight.t5_vs_opponency.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .lamina_ort import LaminaOrt


GRAPH_ID = "9713c7799f7dbf8432d0fe3db4272930ad479a44cc51c5a926832f5efcb0ebad"
# (presynaptic body ID, postsynaptic body ID, contact count, CSR pair index)
T5D_TO_VS = (126817, 10112, 8, 174821)
T5C_TO_LPI = (117828, 30166, 34, 7094244)
LPI_TO_VS = (30166, 10112, 28, 174036)

# Exploratory values for checking the equations and phase.
DT_MS = 0.1
DELAY_TICKS = 18
REST_MV = -52.0
MEMBRANE_TAU_MS = 20.0
RELEASE_TAU_MS = 2.0
RECEPTOR_TAU_MS = 4.0
RELEASE_RISE_MV = 2.0
ACH_REVERSAL_MV = 0.0
GLUCL_REVERSAL_MV = -72.0
ACH_MAX_RATE_PER_CONTACT_MS = 0.0005
GLUCL_MAX_RATE_PER_CONTACT_MS = 0.002


def _grade(pair, reversal_mv, contact_rate):
    pre, post, contacts, _ = pair
    return LaminaOrt(
        [pre], [post], [contacts], dt_ms=DT_MS, delay_ticks=DELAY_TICKS,
        release_tau_ms=RELEASE_TAU_MS, receptor_tau_ms=RECEPTOR_TAU_MS,
        rise_mv=RELEASE_RISE_MV, release_midpoint_mv=REST_MV,
        chloride_mv=reversal_mv, max_rate_per_contact_ms=contact_rate,
        baseline_pre_mv=REST_MV,
    )


class T5VsOpponency:
    """Passive LPi and VS, with three independently delayed conductances.

    Start at an adapted resting background. Subtract each baseline conductance
    increment at its current target voltage to compare evoked transmission
    under matched tonic conditions. The LPi membrane step precedes sampling
    for its outgoing delay. Both VS increments use the same target voltage
    after the membrane leak.
    An LPi output cut removes its kick and keeps every filter advancing.
    """

    def __init__(self):
        self._direct = _grade(T5D_TO_VS, ACH_REVERSAL_MV, ACH_MAX_RATE_PER_CONTACT_MS)
        self._to_lpi = _grade(T5C_TO_LPI, ACH_REVERSAL_MV, ACH_MAX_RATE_PER_CONTACT_MS)
        self._from_lpi = _grade(LPI_TO_VS, GLUCL_REVERSAL_MV, GLUCL_MAX_RATE_PER_CONTACT_MS)
        self._leak = math.exp(-DT_MS / MEMBRANE_TAU_MS)
        self.lpi_mv = self.vs_mv = REST_MV

    @property
    def tick(self):
        return self._direct.tick

    def advance(self, t5c_mv, t5d_mv, *, lpi_to_vs=True):
        """Advance one tick and return the new LPi and VS voltages in mV."""
        t5c, t5d = float(t5c_mv), float(t5d_mv)
        if type(lpi_to_vs) is not bool or not all(map(math.isfinite, (t5c, t5d))):
            raise ValueError("T5 probes must be finite and the LPi gate boolean")
        tick = self.tick
        lpi = REST_MV + (self.lpi_mv - REST_MV) * self._leak
        vs = REST_MV + (self.vs_mv - REST_MV) * self._leak

        def evoked(grade, source, target):
            baseline = grade.baseline_delta_mv([target])[0]
            return grade.advance(tick, [source], [target])[0] - baseline

        self.lpi_mv = lpi + evoked(self._to_lpi, t5c, lpi)
        direct = evoked(self._direct, t5d, vs)
        inhib = evoked(self._from_lpi, self.lpi_mv, vs)
        self.vs_mv = vs + direct + (inhib if lpi_to_vs else 0.0)
        return self.lpi_mv, self.vs_mv


def engineering_check():
    """Matched one-source probes plus a no-motion arm, with exact phase checks."""
    start, width, ticks, pulse_mv = 4, 120, 320, 8.0

    def run(upward, downward, *, lpi_to_vs):
        model = T5VsOpponency()
        trace = np.empty((ticks, 2))
        for tick in range(ticks):
            offset = pulse_mv if start <= tick < start + width else 0.0
            trace[tick] = model.advance(REST_MV + upward * offset,
                                        REST_MV + downward * offset,
                                        lpi_to_vs=lpi_to_vs)
        return trace - REST_MV

    baseline = run(False, False, lpi_to_vs=True)
    up = run(True, False, lpi_to_vs=True)
    down = run(False, True, lpi_to_vs=True)
    up_cut = run(True, False, lpi_to_vs=False)
    down_cut = run(False, True, lpi_to_vs=False)
    one_hop, two_hops = start + DELAY_TICKS, start + 2 * DELAY_TICKS
    checks = (
        not np.any(baseline),
        not np.any(up[:one_hop, 0]) and up[one_hop, 0] > 0.0,
        not np.any(down[:one_hop, 1]) and down[one_hop, 1] > 0.0,
        not np.any(up[:two_hops, 1]) and up[two_hops, 1] < 0.0,
        np.array_equal(up_cut[:, 0], up[:, 0]) and not np.any(up_cut[:, 1]),
        np.array_equal(down_cut, down),
    )
    if not all(checks):
        raise AssertionError(f"T5→VS phase, sign or LPi cut differs: {checks}")
    return {
        "engineering_pass": True,
        "scope": "standalone_signed_t5_vs_voltage_probe",
        "dt_ms": DT_MS,
        "probe_start_tick": start,
        "probe_duration_ticks": width,
        "probe_mv_above_rest": pulse_mv,
        "first_lpi_tick_up": one_hop,
        "first_vs_tick_down": one_hop,
        "first_vs_tick_up": two_hops,
        "vs_peak_down_delta_mv": float(down[:, 1].max()),
        "vs_trough_up_delta_mv": float(up[:, 1].min()),
        "vs_max_abs_up_cut_delta_mv": float(np.abs(up_cut[:, 1]).max()),
        "pairs": [T5D_TO_VS, T5C_TO_LPI, LPI_TO_VS],
        "graph_identity_for_pairs": GRAPH_ID,
    }


def replay_optical_window(result_path, trace_path):
    """Read the two saved T5 columns and drive this isolated component offline."""
    report = json.loads(result_path.read_bytes())
    trace_digest = hashlib.sha256(trace_path.read_bytes()).hexdigest()
    if (report["scope"] != "optical_off_excitation_to_t5_on_full_malecns" or
            report["graph_sha256"] != GRAPH_ID or report["trace_sha256"] != trace_digest or
            report["tick_ms"] != DT_MS or report["engineering_pass"] is not True):
        raise ValueError("expected the saved optical relay and its original traces")
    monitored = report["monitor_body_ids_in_order"]
    ids = (T5C_TO_LPI[0], T5D_TO_VS[0])
    indices = [monitored.index(body) for body in ids]
    names = ("low", "high", "low_high", "high_low", "low_high_cut")
    output = {}
    with np.load(trace_path, allow_pickle=False) as archive:
        for name in names:
            matrix = archive[f"{name}_point_voltage"]
            if matrix.shape != (report["ticks_per_arm"], len(monitored)) or matrix.dtype != np.float64:
                raise ValueError(f"invalid optical relay array {name}")
            t5 = matrix[:, indices]
            model = T5VsOpponency()
            voltage = np.array([model.advance(c, d) for c, d in t5]) - REST_MV
            output[name] = {"t5_max_abs_delta_mv": np.abs(t5 - REST_MV).max(axis=0).tolist(),
                            "vs_range_delta_mv": [float(voltage[:, 1].min()), float(voltage[:, 1].max())],
                            "lpi_max_abs_delta_mv": float(np.abs(voltage[:, 0]).max())}
    if output["low_high_cut"]["vs_range_delta_mv"] != [0., 0.]:
        raise RuntimeError("saved retinal cut should leave this replay at the adapted baseline")
    return {"scope": "offline_vs_replay_of_saved_t5_traces", "arms": output, "t5_body_ids": ids,
            "trace_sha256": trace_digest, "graph_identity_for_pairs": GRAPH_ID,
            "full_graph_reran": False, "closed_loop_tested": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", metavar=("RESULT_JSON", "TRACE_NPZ"), type=Path, nargs=2)
    opts = parser.parse_args()
    result = engineering_check() if opts.replay is None else replay_optical_window(*opts.replay)
    print(json.dumps(result, indent=2, allow_nan=False))
