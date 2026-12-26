"""Add a bounded graded L2→Tm2 hypothesis to the resident CPU visual circuit."""

from dataclasses import asdict, dataclass

import numpy as np

from .lamina_ort import LaminaOrt, OrtCheckpoint
from .resident_ort_pilot import ResidentOrtCircuit, ResidentOrtSnapshot


L2_BODIES = (27434, 32670)
TM2_BODY = 50549
TM2_MONITOR_BODIES = (*L2_BODIES, TM2_BODY)
TM2_EDGE_IDS = (10317543, 10317549)
TM2_CONTACTS = (137, 2)
TM2_REVERSAL_MV = 0.


@dataclass(frozen=True, slots=True)
class Tm2Kinetics:
    """Exploratory effective g/C parameters, in ms and mV."""

    release_tau_ms: float = 2.
    receptor_tau_ms: float = 4.
    rise_mv: float = 2.
    max_rate_per_contact_ms: float = .0001


@dataclass(frozen=True, slots=True)
class ResidentTm2Snapshot:
    point_ort: ResidentOrtSnapshot
    tm2: OrtCheckpoint
    tm2_enabled: bool


class ResidentMedullaTm2Circuit(ResidentOrtCircuit):
    """Replace exactly two ordinary CSR pairs with delayed graded excitation.

    The pinned loader authenticates graph and local-pair bytes once. For a
    source sample at absolute tick t, transmission reaches Tm2 at t + delay.
    L2 is sampled after its Ort voltage update in the same callback, before
    inherited point resets. Threshold evaluation already occurred in that
    tick, so a Tm2 voltage update can affect the next threshold evaluation.
    The current is g*(0 - V_Tm2), with the fixed tonic step at rest subtracted.
    These are reversible engineering hypotheses for L2→Tm2 only.
    """

    PROFILE = "resident-point-ort-tm2-candidate-v1"

    def __init__(self, graph_dir, pairs_path, library_dir, boundary_dir, *, l1_edges,
                 l2_edges, projector, ort_enabled=True, tm2_enabled=True, kinetics=None):
        from male_cns_artificial_profile_20261122 import APL, load_graph

        if type(tm2_enabled) is not bool:
            raise ValueError("the Tm2 gate must be boolean")
        if kinetics is None:
            kinetics = Tm2Kinetics()
        if not isinstance(kinetics, Tm2Kinetics):
            raise ValueError("expected explicit Tm2Kinetics")
        ctx = load_graph(graph_dir, pairs_path, library_dir, True)
        edge = np.asarray(TM2_EDGE_IDS, dtype=np.int64)
        pre = ctx["col"][edge]
        post = np.searchsorted(ctx["row"][1:], edge, side="right")
        counts = ctx["counts"][edge]
        if (not np.array_equal(ctx["ids"][pre], L2_BODIES) or
                not np.array_equal(ctx["ids"][post], [TM2_BODY, TM2_BODY]) or
                not np.array_equal(counts, TM2_CONTACTS) or
                not np.array_equal(ctx["weight"][edge], counts * .02) or
                np.isin(pre, APL).any() or np.isin(post, APL).any() or
                np.isin(edge, ctx["pairs"]["edge_ids"]).any()):
            raise ValueError("the pinned L2→Tm2 pair geometry, count or ownership differs")
        ctx["weight"][edge] = 0.
        super().__init__(ctx, boundary_dir, l1_edges=l1_edges, l2_edges=l2_edges,
                         projector=projector, ort_enabled=ort_enabled)
        del ctx
        ref = self.reference
        if (np.any(ref.cutover.matrix.data[edge] != 0.) or
                np.isin(edge, ref.cutover.boundary.edge_id).any()):
            raise RuntimeError("the Tm2 pairs retain another runtime owner")
        self.tm2 = LaminaOrt(pre, post, counts, dt_ms=ref.dt, delay_ticks=ref.delay,
                             chloride_mv=TM2_REVERSAL_MV, baseline_pre_mv=ref.rest,
                             release_midpoint_mv=ref.rest, **asdict(kinetics))
        self._tm2_enabled = tm2_enabled
        self._tm2_tonic_kick = self.tm2.baseline_delta_mv([ref.rest])

    @property
    def tm2_enabled(self):
        return self._tm2_enabled

    def _require_valid(self):
        super()._require_valid()
        if self.tm2.tick != self.tick:
            raise RuntimeError("restore the combined point, Ort and Tm2 checkpoint")

    def set_tm2_enabled(self, enabled):
        """Gate the relay current and its tonic balance, continuing to update its queue."""
        self._require_valid()
        if type(enabled) is not bool:
            raise ValueError("the Tm2 gate must be boolean")
        self._tm2_enabled = enabled

    def _graded_point(self, tick, voltage, allowed):
        super()._graded_point(tick, voltage, allowed)
        target = self.tm2.target_indices
        kick = self.tm2.advance(tick, voltage[self.tm2.source_indices], voltage[target])
        if self._tm2_enabled:
            active = allowed[target]
            voltage[target[active]] += (kick - self._tm2_tonic_kick)[active]

    def advance(self, start_tick, point_inputs, *, induction=0, observe_nodes=()):
        trace = super().advance(start_tick, point_inputs, induction=induction,
                                observe_nodes=observe_nodes)
        self._require_valid()
        return trace

    def checkpoint(self):
        return ResidentTm2Snapshot(super().checkpoint(), self.tm2.checkpoint(), self._tm2_enabled)

    def restore(self, state):
        if (not isinstance(state, ResidentTm2Snapshot) or
                not isinstance(state.point_ort, ResidentOrtSnapshot) or
                not isinstance(state.tm2, OrtCheckpoint) or
                state.tm2.config_sha256 != self.tm2.config_sha256 or
                state.tm2.tick != state.point_ort.tick or
                type(state.tm2_enabled) is not bool):
            raise ValueError("Tm2 checkpoint configuration or clock differs")
        super().restore(state.point_ort)
        self._valid = False
        self.tm2.restore(state.tm2)
        self._tm2_enabled = state.tm2_enabled
        self._valid = True


def verify_relay_phase():
    """Four-node phase fixture for the exact callback, with no graph dependencies."""
    rest, start_tick, delay = -52., 7, 2
    kinetics = asdict(Tm2Kinetics())

    def trace(stimulus, enabled):
        circuit = ResidentMedullaTm2Circuit.__new__(ResidentMedullaTm2Circuit)
        timing = dict(dt_ms=.1, delay_ticks=delay, baseline_pre_mv=rest,
                      release_midpoint_mv=rest, start_tick=start_tick, **kinetics)
        circuit.ort = LaminaOrt([0], [1], [25], chloride_mv=-80., **timing)
        circuit.tm2 = LaminaOrt([1, 2], [3, 3], TM2_CONTACTS, chloride_mv=0., **timing)
        circuit._tonic_kick = circuit.ort.baseline_delta_mv([rest])
        circuit._tm2_tonic_kick = circuit.tm2.baseline_delta_mv([rest])
        circuit._ort_enabled, circuit._tm2_enabled = True, enabled
        frames = []
        for tick in range(start_tick, start_tick + 2 * delay + 1):
            voltage = np.full(4, rest)
            if tick == start_tick:
                voltage[0] += stimulus
            circuit._graded_point(tick, voltage, np.ones(4, dtype=bool))
            frames.append(voltage[[1, 3]] - rest)
        return np.asarray(frames)

    bright = trace(.1, True)
    dark = trace(-.1, True)
    cut = trace(.1, False)
    if (np.any(bright[:delay, 0]) or np.any(bright[:2 * delay, 1]) or
            bright[delay, 0] >= 0. or bright[2 * delay, 1] >= 0. or
            dark[delay, 0] <= 0. or dark[2 * delay, 1] <= 0. or
            np.any(cut[:, 1]) or not np.array_equal(bright[:, 0], cut[:, 0])):
        raise AssertionError("the Ort→Tm2 callback failed phase, polarity or gate isolation")
    return {"first_l2_tick": start_tick + delay, "first_tm2_tick": start_tick + 2 * delay}
