"""Peripheral heat-drive diagnostic for the fixed resident profile.

Budelli et al. report tonic Heating Cell rates from Ir93a-null arista
recordings. This module maps those rates to test inputs on the seven annotated
TRN_VP2 nodes. It contains no reinforcement or plasticity update.
"""

import math

import numpy as np


# (compact index, MaleCNS body ID, annotated side), in graph order.
VP2 = (
    (52495, 70171, "R"),
    (125116, 339719, "L"),
    (127811, 514687, "R"),
    (127812, 514688, "R"),
    (142859, 555319, "L"),
    (165905, 360278126, "L"),
    (166118, 558712154, "L"),
)
ALLOCATIONS = ("per_arista", "per_cell")
SOURCE_STEADY_HZ = ((20.0, 17.0), (25.0, 37.0), (30.0, 74.0))

# male_cns_artificial_profile_20261122 and the resident timed point layout.
DT_S = 0.0001
MEMBRANE_S = 0.020
REST_TO_THRESHOLD_MV = 7.0
REFRACTORY_TICKS = 22


def _isolated_kick_mv(rate_hz):
    # A spike at s resets voltage. The first kick is added after the test at
    # s + refractory_ticks and can first be seen by the next prepare phase.
    # After n kicks, the voltage above rest at prepare is
    # kick * a * (1 - a**n) / (1 - a). Put threshold between n-1 and n.
    kicks = round(1.0 / (rate_hz * DT_S)) - REFRACTORY_TICKS
    log_a = -DT_S / MEMBRANE_S
    return (REST_TO_THRESHOLD_MV * math.expm1(log_a)
            / (math.exp(log_a) * math.expm1((kicks - 0.5) * log_a)))


class AristaTonicProbe:
    """Emit per-tick voltage increments for an acute, induction-off probe.

    Use only with the pinned global LIF coefficients above. Full-graph spike
    rates and synchrony must be observed because graph arrivals can change both.
    """

    def __init__(self, body_ids, *, allocation):
        if allocation not in ALLOCATIONS:
            raise ValueError(f"choose one source-rate allocation hypothesis from {ALLOCATIONS}")
        if len(body_ids) != 167_216 or any(int(body_ids[i]) != body for i, body, _ in VP2):
            raise ValueError("VP2 mapping differs from the pinned MaleCNS graph")
        self.allocation = allocation
        self._indices = np.array([index for index, _, _ in VP2], dtype=np.int64)
        self._indices.setflags(write=False)
        sides = tuple(side for _, _, side in VP2)
        self._normalizers = tuple(sides.count(side) if allocation == "per_arista" else 1 for side in sides)

    def target_hz(self, temperature_c):
        """Return the isolated rate targets in compact-index order."""
        if not math.isfinite(temperature_c) or not 20.0 <= temperature_c <= 30.0:
            raise ValueError("tonic VP2 probe is limited to the observed 20–30 °C interval")
        lower, upper = SOURCE_STEADY_HZ[:2] if temperature_c <= 25.0 else SOURCE_STEADY_HZ[1:]
        temperature_fraction = (temperature_c - lower[0]) / (upper[0] - lower[0])
        source_rate = lower[1] * (upper[1] / lower[1]) ** temperature_fraction
        return tuple(source_rate / normalizer for normalizer in self._normalizers)

    def project(self, tick, temperature_c, ticks):
        """Return sorted indices and FP64 mV added on every allowed finish tick."""
        if type(tick) is not int or tick < 0 or type(ticks) is not int or not 1 <= ticks <= 4096:
            raise ValueError("invalid resident thermal window")
        kicks = np.array([_isolated_kick_mv(rate) for rate in self.target_hz(temperature_c)], dtype=np.float64)
        return self._indices, kicks

    def checkpoint(self):
        return ("arista-tonic-probe-v1", self.allocation)

    def restore(self, state):
        if state != self.checkpoint():
            raise ValueError("checkpoint uses a different diagnostic VP2 allocation")
