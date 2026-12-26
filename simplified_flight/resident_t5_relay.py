"""Full-graph excitation-only OFF relay from known L2 columns to two T5s."""

from dataclasses import dataclass

import numpy as np

from .lamina_ort import LaminaOrt, OrtCheckpoint
from .resident_ort_pilot import ResidentOrtCircuit, ResidentOrtSnapshot
from .t5_path_anatomy import GRAPH_ID, L2_TO_TM, PILOT_TM_TO_T5, R16_TO_L2, verify_pairs


T5_RELAY_PARAMETERS = {
    "release_tau_ms": 2.,
    "receptor_tau_ms": 4.,
    "rise_mv": 2.,
    "max_rate_per_contact_ms": .0001,
    "chloride_mv": 0.,  # E_rev in the conductance engine.
}


@dataclass(frozen=True, slots=True)
class ResidentT5Checkpoint:
    point_ort: ResidentOrtSnapshot
    lamina: OrtCheckpoint
    t5: OrtCheckpoint
    lamina_enabled: bool
    t5_enabled: bool


class ResidentT5RelayCircuit(ResidentOrtCircuit):
    """Reference for two ordered graded excitatory stages after retinal Ort.

    A tick first applies the inherited R1–R6→L2 step, then samples L2 and
    applies L2→Tm, then samples Tm and applies Tm→T5. Each stage has its own
    delayed release history and conductance. A source sample at t arrives
    after the inherited synaptic delay, even if it includes an earlier
    stage's voltage change at t. All samples precede point-cell reset and
    threshold evaluation uses the inherited phase.

    Both stages use positive conductance with E_rev=0 and a fixed tonic
    balance at the original rest. Gates remove a stage's voltage contribution
    and preserve its evolving release history. All other graph pairs keep
    their prior owners. CT1, L3/Tm9 and local dendritic computations are
    outside this bounded candidate.
    """

    PROFILE = "resident-point-ort-t5-excitatory-candidate-v1"

    def __init__(self, graph_dir, pairs_path, library_dir, boundary_dir, *, l1_edges,
                 l2_edges, projector, ort_enabled=True, lamina_enabled=True, t5_enabled=True):
        from male_cns_artificial_profile_20261122 import GRAPH_ID as RUNTIME_GRAPH_ID, load_graph

        if type(lamina_enabled) is not bool or type(t5_enabled) is not bool:
            raise ValueError("relay gates must be boolean")
        if RUNTIME_GRAPH_ID != GRAPH_ID:
            raise ValueError("OFF path anatomical graph revision differs")
        ctx = load_graph(graph_dir, pairs_path, library_dir, True)
        retinal, *_ = verify_pairs(ctx, R16_TO_L2)
        lamina_ids, lamina_pre, lamina_post, lamina_counts = verify_pairs(
            ctx, L2_TO_TM, reserved_edges=retinal)
        t5_ids, t5_pre, t5_post, t5_counts = verify_pairs(
            ctx, PILOT_TM_TO_T5, reserved_edges=np.concatenate((retinal, lamina_ids)))
        replacements = np.concatenate((lamina_ids, t5_ids))
        ctx["weight"][replacements] = 0.
        super().__init__(ctx, boundary_dir, l1_edges=l1_edges, l2_edges=l2_edges,
                         projector=projector, ort_enabled=ort_enabled)
        del ctx
        ref = self.reference
        if (np.any(ref.cutover.matrix.data[np.concatenate((retinal, replacements))] != 0.) or
                np.isin(replacements, ref.cutover.boundary.edge_id).any()):
            raise RuntimeError("an OFF path edge retains another router or lacks its Ort owner")
        kinetics = dict(dt_ms=ref.dt, delay_ticks=ref.delay, baseline_pre_mv=ref.rest,
                        release_midpoint_mv=ref.rest, **T5_RELAY_PARAMETERS)
        self.lamina = LaminaOrt(lamina_pre, lamina_post, lamina_counts, **kinetics)
        self.t5 = LaminaOrt(t5_pre, t5_post, t5_counts, **kinetics)
        self._lamina_tonic = self.lamina.baseline_delta_mv(
            np.full(len(self.lamina.target_indices), ref.rest))
        self._t5_tonic = self.t5.baseline_delta_mv(np.full(len(self.t5.target_indices), ref.rest))
        self._lamina_enabled, self._t5_enabled = lamina_enabled, t5_enabled

    @property
    def lamina_enabled(self):
        return self._lamina_enabled

    @property
    def t5_enabled(self):
        return self._t5_enabled

    def _require_valid(self):
        super()._require_valid()
        if self.lamina.tick != self.tick or self.t5.tick != self.tick:
            raise RuntimeError("restore the combined point, Ort, lamina and T5 checkpoint")

    def set_lamina_enabled(self, enabled):
        self._require_valid()
        if type(enabled) is not bool:
            raise ValueError("the L2→Tm gate must be boolean")
        self._lamina_enabled = enabled

    def set_t5_enabled(self, enabled):
        self._require_valid()
        if type(enabled) is not bool:
            raise ValueError("the Tm→T5 gate must be boolean")
        self._t5_enabled = enabled

    def _graded_point(self, tick, voltage, allowed):
        super()._graded_point(tick, voltage, allowed)
        for grade, tonic, enabled in ((self.lamina, self._lamina_tonic, self._lamina_enabled),
                                      (self.t5, self._t5_tonic, self._t5_enabled)):
            target = grade.target_indices
            kick = grade.advance(tick, voltage[grade.source_indices], voltage[target])
            if enabled:
                active = allowed[target]
                voltage[target[active]] += (kick - tonic)[active]

    def advance(self, start_tick, point_inputs, *, induction=0, observe_nodes=()):
        result = super().advance(start_tick, point_inputs, induction=induction,
                                 observe_nodes=observe_nodes)
        self._require_valid()
        return result

    def checkpoint(self):
        return ResidentT5Checkpoint(super().checkpoint(), self.lamina.checkpoint(),
                                    self.t5.checkpoint(), self._lamina_enabled, self._t5_enabled)

    def restore(self, state):
        if (not isinstance(state, ResidentT5Checkpoint) or
                not isinstance(state.point_ort, ResidentOrtSnapshot) or
                type(state.lamina_enabled) is not bool or type(state.t5_enabled) is not bool):
            raise ValueError("invalid OFF relay checkpoint")
        for checkpoint, owner in ((state.lamina, self.lamina), (state.t5, self.t5)):
            if (not isinstance(checkpoint, OrtCheckpoint) or
                    checkpoint.config_sha256 != owner.config_sha256 or
                    checkpoint.tick != state.point_ort.tick):
                raise ValueError("OFF relay checkpoint configuration or clock differs")
        super().restore(state.point_ort)
        self._valid = False
        self.lamina.restore(state.lamina)
        self.t5.restore(state.t5)
        self._lamina_enabled, self._t5_enabled = state.lamina_enabled, state.t5_enabled
        self._valid = True
