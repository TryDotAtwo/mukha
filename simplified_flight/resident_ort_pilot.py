"""Reusable point+Ort candidate for the physical ResidentPilot interface."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .lamina_ort import LaminaOrt, OrtCheckpoint
from .resident_lamina_ort_check import CONTRAST_GAIN, PARAMETERS, route_edges
from .resident_pilot import ResidentPilot, compact_indices
from .resident_pitch_check import CpuCircuit
from .resident_t4_prepare import JointT4Config, T4Membrane


class AdaptedFlightVision:
    """Project current physical eye frames relative to one frozen exposure.

    The caller defines the adaptation scope and supplies the actual reference
    eye frame once. Subsequent projection reads only the current eye frame.
    Treat the wrapped FlightVision calibration as immutable.
    """

    def __init__(self, vision, baseline_eyes, *, baseline_scope, contrast_gain=CONTRAST_GAIN):
        if not isinstance(baseline_scope, str) or not baseline_scope.strip():
            raise ValueError("name the frozen adaptation scope")
        if type(baseline_eyes.tick) is not int or baseline_eyes.tick < 0:
            raise ValueError("the adaptation exposure must have a valid physical tick")
        gain = float(contrast_gain)
        if not math.isfinite(gain) or gain <= 0:
            raise ValueError("vision contrast gain must be finite and positive")
        indices, baseline = vision.project(baseline_eyes)
        self._vision = vision
        self._indices = np.frombuffer(indices.astype("<i8", copy=False).tobytes(), dtype="<i8")
        self._baseline = np.frombuffer(baseline.astype("<f8", copy=False).tobytes(), dtype="<f8")
        self._gain = gain
        self._metadata = {
            "profile": "frozen-eye-adaptation-v1",
            "vision_identity": vision.identity,
            "baseline_scope": baseline_scope,
            "baseline_tick": baseline_eyes.tick,
            "contrast_gain": gain,
        }
        self._identity = self._digest(self._baseline)

    def _digest(self, reference):
        digest = hashlib.sha256(json.dumps(self._metadata, sort_keys=True).encode("utf-8"))
        digest.update(self._indices)
        digest.update(reference)
        return digest.hexdigest()

    def reference(self):
        return self._baseline

    def restore_reference(self, baseline, identity):
        """Only reuse the exact exposure bound to this route and calibration."""
        if baseline.dtype != self._baseline.dtype or baseline.shape != self._baseline.shape:
            raise ValueError("incompatible frozen exposure")
        candidate = np.frombuffer(baseline.tobytes(), dtype="<f8")
        if not np.isfinite(candidate).all() or self._digest(candidate) != identity:
            raise ValueError("different frozen exposure")
        self._baseline, self._identity = candidate, identity

    @property
    def identity(self):
        return self._identity

    def metadata(self):
        return {**self._metadata, "identity": self.identity}

    def project(self, eyes):
        indices, values = self._vision.project(eyes)
        if not np.array_equal(indices, self._indices):
            raise ValueError("current eye projection differs from the adapted receptor route")
        return self._indices, self._gain * (values - self._baseline)


@dataclass(frozen=True, slots=True)
class GradedProjection:
    name: str
    pairs: tuple
    reversal_mv: float
    baseline_pre_mv: float | None = None
    release_midpoint_mv: float | None = None
    max_rate_per_contact_ms: float | None = None


@dataclass(frozen=True, slots=True)
class GradedProjectionSnapshot:
    name: str
    release_at_rest: bool
    route: OrtCheckpoint


@dataclass(frozen=True, slots=True)
class ResidentOrtSnapshot:
    profile: str
    projector_identity: str
    tick: int
    ort_enabled: bool
    point: dict
    ort: OrtCheckpoint
    tm2_enabled: bool = False
    tm2: OrtCheckpoint | None = None
    t5_enabled: bool = False
    t5: OrtCheckpoint | None = None
    tm2_release_at_rest: bool = False
    candidates: tuple[GradedProjectionSnapshot, ...] = ()


def _projection_pairs(ctx, projections, owned):
    edges, sources, targets, counts = [], [], [], []
    ids, rows, columns = ctx["ids"], ctx["row"], ctx["col"]
    projections = tuple(projections)
    bodies = tuple(dict.fromkeys(body for pre, post, _ in projections for body in (pre, post)))
    indices = dict(zip(bodies, compact_indices(ids, bodies)))
    seen = set()
    for source_body, target_body, count in projections:
        source, target = indices[source_body], indices[target_body]
        start, stop = rows[target:target + 2]
        matches = np.flatnonzero(columns[start:stop] == source)
        if len(matches) != 1:
            raise ValueError(f"expected one MaleCNS edge {source_body} to {target_body}")
        edge = int(start + matches[0])
        if edge in owned or edge in seen or ctx["counts"][edge] != count:
            raise ValueError(f"wrong owner or contact count for {source_body} to {target_body}")
        seen.add(edge)
        edges.append(edge)
        sources.append(source)
        targets.append(target)
        counts.append(count)
    return tuple(np.asarray(values, dtype=np.int64) for values in (edges, sources, targets, counts))


class ResidentOrtCircuit(CpuCircuit):
    """Use the pinned point circuit and graded owners on selected visual edges.

    The loader context must be exclusively owned during construction; only its
    small set of replacement weights is temporarily changed while the reference
    binds its ordinary CSR. The Ort gate removes both its current and the fixed
    rest compensation. Source and receptor states still evolve in either arm.
    """

    PROFILE = "resident-point-ort-candidate-v1"

    def __init__(self, ctx, boundary_dir, *, l1_edges, l2_edges, projector, ort_enabled=True,
                 cuda_toolkit_bin=None, tm2_projections=(), additional_ort_projections=(),
                 t5_projections=(), candidate_projections=(), joint_t4=None):
        if not isinstance(projector, AdaptedFlightVision):
            raise ValueError("the Ort circuit needs an explicitly adapted eye projector")
        if type(ort_enabled) is not bool:
            raise ValueError("the Ort gate must be boolean")
        boundary_dir = Path(boundary_dir)
        tables = {"l1": Path(l1_edges), "l2": Path(l2_edges)}
        with np.load(boundary_dir / "apl_full_graph_cutover_mapping.npz", allow_pickle=False) as mapping:
            apl_edges = mapping["edge_id"]
        edge, pre, post, counts, self.anatomy = route_edges(ctx, tables, apl_edges)
        occupied = set(np.concatenate((edge, apl_edges, ctx["pairs"]["edge_ids"])))
        if additional_ort_projections:
            extra_edges, extra_pre, extra_post, extra_counts = _projection_pairs(
                ctx, additional_ort_projections, occupied)
            edge = np.concatenate((edge, extra_edges))
            pre = np.concatenate((pre, extra_pre))
            post = np.concatenate((post, extra_post))
            counts = np.concatenate((counts, extra_counts))
            occupied.update(extra_edges)
            self.anatomy["additional_ort"] = {"edges": len(extra_edges), "contacts": int(extra_counts.sum())}
        medulla = None
        self.tm2_edges = ()
        if tm2_projections:
            medulla_edges, *medulla = _projection_pairs(ctx, tm2_projections, occupied)
            edge = np.concatenate((edge, medulla_edges))
            self.tm2_edges = tuple(int(i) for i in medulla_edges)
            occupied.update(medulla_edges)
        direction = None
        self.t5_edges = ()
        if t5_projections:
            t5_edges, *direction = _projection_pairs(ctx, t5_projections, occupied)
            other_targets = post if medulla is None else np.concatenate((post, medulla[1]))
            if np.isin(direction[1], other_targets).any():
                raise ValueError("T5 and upstream graded owners must have disjoint targets")
            edge = np.concatenate((edge, t5_edges))
            self.t5_edges = tuple(int(i) for i in t5_edges)
            occupied.update(t5_edges)
        candidates = {}
        for spec in candidate_projections:
            if (not isinstance(spec, GradedProjection) or not isinstance(spec.name, str)
                    or not spec.name or spec.name in candidates or not spec.pairs
                    or not math.isfinite(spec.reversal_mv)):
                raise ValueError("invalid graded candidate configuration")
            owned_edges, *route = _projection_pairs(ctx, spec.pairs, occupied)
            occupied.update(owned_edges)
            edge = np.concatenate((edge, owned_edges))
            candidates[spec.name] = spec, route
        if joint_t4 is not None and (not isinstance(joint_t4, JointT4Config)
                                     or not set(joint_t4.route_names) <= candidates.keys()):
            raise ValueError("joint T4 requires two configured graded routes")
        weights = ctx["weight"]
        replaced = weights[edge]
        weights[edge] = 0.
        try:
            super().__init__(ctx, boundary_dir)
        finally:
            weights[edge] = replaced
        ref = self.reference
        if np.any(ref.cutover.matrix.data[edge] != 0.):
            raise RuntimeError("a graded edge retained an ordinary contribution")
        self.ort = LaminaOrt(pre, post, counts, dt_ms=ref.dt, delay_ticks=ref.delay,
                             baseline_pre_mv=ref.rest, release_midpoint_mv=ref.rest, **PARAMETERS)
        self.body_ids = ctx["ids"]
        self._projector = projector
        self._ort_enabled = ort_enabled
        self._valid = True
        self._tonic_kick = self.ort.baseline_delta_mv(
            np.full(len(self.ort.target_indices), ref.rest))
        self._ort_runtime = self.ort
        self.tm2 = self._tm2_runtime = None
        self._tm2_enabled = medulla is not None
        self._tm2_release_at_rest = False
        self.t5 = self._t5_runtime = None
        self._t5_enabled = direction is not None
        self._candidates = {}
        self._candidate_runtime = {}
        self._candidate_tonic = {}
        self._candidate_baseline = {}
        self._candidate_held = set()
        self._joint_routes = () if joint_t4 is None else joint_t4.route_names
        # These are excitatory candidate kinetics, used unchanged on both routes.
        for name, route in (("tm2", medulla), ("t5", direction)):
            if route is not None:
                owner = LaminaOrt(*route, dt_ms=ref.dt, delay_ticks=ref.delay, baseline_pre_mv=ref.rest,
                                  release_midpoint_mv=ref.rest, **{**PARAMETERS, "chloride_mv": 0.})
                setattr(self, name, owner)
                setattr(self, f"_{name}_runtime", owner)
                setattr(self, f"_{name}_tonic", owner.baseline_delta_mv(
                    np.full(len(owner.target_indices), ref.rest)))
        for name, (spec, route) in candidates.items():
            parameters = {**PARAMETERS, "chloride_mv": spec.reversal_mv}
            baseline = ref.rest if spec.baseline_pre_mv is None else spec.baseline_pre_mv
            midpoint = ref.rest if spec.release_midpoint_mv is None else spec.release_midpoint_mv
            if spec.max_rate_per_contact_ms is not None:
                if name in self._joint_routes:
                    raise ValueError("joint T4 route conductance is set by the joint membrane configuration")
                parameters["max_rate_per_contact_ms"] = spec.max_rate_per_contact_ms
            if name in self._joint_routes:
                receptor = self._joint_routes.index(name)
                midpoint += (0., 18.)[receptor]
                parameters["max_rate_per_contact_ms"] = joint_t4.max_ns[receptor] / joint_t4.cap_pf / route[2].sum()
            owner = LaminaOrt(*route, dt_ms=ref.dt, delay_ticks=ref.delay, baseline_pre_mv=baseline,
                              release_midpoint_mv=midpoint, **parameters)
            self._candidates[name] = self._candidate_runtime[name] = owner
            self._candidate_baseline[name] = baseline
            self._candidate_tonic[name] = owner.baseline_delta_mv(
                np.full(len(owner.target_indices), ref.rest))
        membrane = None
        if joint_t4 is not None:
            routes = tuple(self._candidates[name] for name in self._joint_routes)
            membrane = T4Membrane(joint_t4, routes, ref)
            other_routes = [self.ort, self.tm2, self.t5] + [
                route for name, route in self._candidates.items() if name not in self._joint_routes]
            if any(route is not None and membrane.target in route.target_indices for route in other_routes):
                raise ValueError("other graded inputs to joint T4 need an explicit membrane term")
            ref.joint_membrane = membrane
            ref.point_voltage[membrane.target] = membrane.equilibrium()
            joint_id = hashlib.sha256(json.dumps(asdict(joint_t4), sort_keys=True).encode()).hexdigest()
            self.PROFILE = f"resident-point-ort-joint-t4-start-conductance-v1:{joint_id}"
        if cuda_toolkit_bin is not None:
            from .lamina_ort_cuda import CudaLaminaOrt
            from .resident_cuda_win import ResidentCudaWin

            sources = Path(__file__).resolve().parents[1] / "remote_work" / "hige_order_20261106"
            self._cuda = ResidentCudaWin(ref, cuda_toolkit_bin, sources, capture_route=True,
                                         segment_forest=True, sparse_ordinary=True, graded_point=True,
                                         joint_target=None if membrane is None else membrane.target)
            try:
                self._ort_runtime = CudaLaminaOrt(self.ort, self._cuda.stream, cuda_toolkit_bin,
                                                  tonic_kick=self._tonic_kick)
                self._cuda.resources.callback(self._ort_runtime.close)
                for name in ("tm2", "t5"):
                    owner = getattr(self, name)
                    if owner is not None:
                        runtime = CudaLaminaOrt(owner, self._cuda.stream, cuda_toolkit_bin,
                                                tonic_kick=getattr(self, f"_{name}_tonic"))
                        setattr(self, f"_{name}_runtime", runtime)
                        self._cuda.resources.callback(runtime.close)
                for name, owner in self._candidates.items():
                    runtime = CudaLaminaOrt(owner, self._cuda.stream, cuda_toolkit_bin,
                                            tonic_kick=self._candidate_tonic[name])
                    self._candidate_runtime[name] = runtime
                    self._cuda.resources.callback(runtime.close)
                if membrane is not None:
                    from .resident_t4_prepare import CudaT4Prepare

                    routes = tuple(self._candidate_runtime[name] for name in self._joint_routes)
                    self._cuda.prepare_joint = CudaT4Prepare(membrane, routes, self._cuda, cuda_toolkit_bin)
                    self._cuda.resources.callback(self._cuda.prepare_joint.close)
            except Exception:
                self._cuda.close()
                raise

    @property
    def ort_enabled(self):
        return self._ort_enabled

    def make_pilot(self, *, thermal=None, monitor_bodies=()):
        """Attach the existing physical motor adapter to this resident circuit."""
        return ResidentPilot(self, self.body_ids, self._projector, thermal=thermal,
                             monitor_bodies=monitor_bodies)

    def _require_valid(self):
        if (not self._valid or self.tick != self._ort_runtime.tick
                or any(route is not None and self.tick != route.tick
                       for route in (self._tm2_runtime, self._t5_runtime, *self._candidate_runtime.values()))):
            raise RuntimeError("restore the combined point and graded checkpoint before continuing")

    def set_ort_enabled(self, enabled):
        self._require_valid()
        if type(enabled) is not bool:
            raise ValueError("the Ort gate must be boolean")
        self._ort_enabled = enabled

    def set_tm2_enabled(self, enabled):
        self._require_valid()
        if self.tm2 is None or type(enabled) is not bool:
            raise ValueError("the Tm2 gate needs a configured route and a boolean")
        self._tm2_enabled = enabled

    def hold_tm2_release_at_rest(self, enabled):
        """Clamp only the presynaptic input of this graded release model."""
        self._require_valid()
        if self.tm2 is None or type(enabled) is not bool:
            raise ValueError("clamped release needs a configured Tm2 owner and a boolean")
        self._tm2_release_at_rest = enabled

    def set_t5_enabled(self, enabled):
        self._require_valid()
        if self.t5 is None or type(enabled) is not bool:
            raise ValueError("the T5 gate needs a configured route and a boolean")
        self._t5_enabled = enabled

    def hold_candidate_release_at_rest(self, name, enabled):
        self._require_valid()
        if name not in self._candidates or type(enabled) is not bool:
            raise ValueError("clamped release needs a configured graded candidate and a boolean")
        if enabled:
            self._candidate_held.add(name)
        else:
            self._candidate_held.discard(name)

    def _graded_routes(self):
        yield self._ort_runtime, self._ort_enabled, self._tonic_kick, None
        yield self._tm2_runtime, self._tm2_enabled, getattr(self, "_tm2_tonic", None), (
            self.reference.rest if self._tm2_release_at_rest else None)
        yield self._t5_runtime, self._t5_enabled, getattr(self, "_t5_tonic", None), None
        for name, runtime in self._candidate_runtime.items():
            clamp = self._candidate_baseline[name] if name in self._candidate_held else None
            yield runtime, name not in self._joint_routes, self._candidate_tonic[name], clamp

    def _graded_point(self, tick, voltage, allowed):
        kicks = []
        for owner, enabled, tonic, clamp in self._graded_routes():
            if owner is not None:
                target = owner.target_indices
                pre = voltage[owner.source_indices]
                if clamp is not None:
                    pre.fill(clamp)
                kick = owner.advance(tick, pre, voltage[target])
                if enabled:
                    active = allowed[target]
                    kicks.append((target[active], (kick - tonic)[active]))
        for target, kick in reversed(kicks):
            voltage[target] += kick

    def _graded_device(self, tick):
        work = self._cuda.workspace
        voltage, allowed = work["point_v"], work["allowed"]
        if self._tm2_runtime is None and self._t5_runtime is None and not self._candidate_runtime:
            self._ort_runtime.advance(tick, voltage, allowed, self._ort_enabled)
            return
        routes = []
        for runtime, enabled, _, clamp in self._graded_routes():
            if runtime is not None:
                runtime.emit(tick, voltage, clamped_pre=clamp)
                routes.append((runtime, enabled))
        for runtime, enabled in reversed(routes):
            runtime.deliver(tick, voltage, allowed, enabled)

    def advance(self, start_tick, point_inputs, *, induction=0, observe_nodes=()):
        self._require_valid()
        points = np.asarray(point_inputs)
        nodes = np.asarray(observe_nodes)
        if type(start_tick) is not int or start_tick != self.tick:
            raise ValueError("Ort pilot start tick differs")
        if type(induction) is not int or induction not in (0, 1):
            raise ValueError("invalid induction flag")
        if points.dtype != np.float64 or points.ndim != 2 or points.shape[1] != len(self.body_ids) or not len(points):
            raise ValueError("invalid Ort point input window")
        if (nodes.ndim != 1 or (nodes.size and nodes.dtype.kind not in "iu") or
                np.any(nodes < 0) or np.any(nodes >= len(self.body_ids)) or
                len(np.unique(nodes)) != len(nodes)):
            raise ValueError("invalid Ort monitor nodes")
        nodes = nodes.astype(np.intp, copy=False)
        self._valid = False
        if self._cuda is not None:
            trace = self._cuda.advance(start_tick, points, induction=induction, observe_nodes=nodes,
                                       before_point_reset=self._graded_device)
            self._ort_runtime.check_failure()
            for runtime in (self._tm2_runtime, self._t5_runtime, *self._candidate_runtime.values()):
                if runtime is not None:
                    runtime.check_failure()
        else:
            shape = (len(points), len(nodes))
            trace = {"spikes": np.empty(shape, dtype=np.uint8),
                     "point_voltage": np.empty(shape, dtype=np.float64),
                     "point_synapse": np.empty(shape, dtype=np.float64)}
            for i, drive in enumerate(points):
                row = self.reference.step(drive, self.zero_apl, induction, graded_point=self._graded_point)
                for name, values in trace.items():
                    values[i] = row[name][nodes]
        if self.tick != start_tick + len(points):
            raise RuntimeError("resident graded window ended with inconsistent clocks")
        self._valid = True
        self._require_valid()
        return trace

    def checkpoint(self):
        self._require_valid()
        medulla = self._tm2_runtime.checkpoint() if self._tm2_runtime is not None else None
        direction = self._t5_runtime.checkpoint() if self._t5_runtime is not None else None
        candidates = tuple(GradedProjectionSnapshot(name, name in self._candidate_held, owner.checkpoint())
                           for name, owner in self._candidate_runtime.items())
        return ResidentOrtSnapshot(self.PROFILE, self._projector.identity, self.tick,
                                   self._ort_enabled, super().checkpoint(), self._ort_runtime.checkpoint(),
                                   self._tm2_enabled if medulla is not None else False, medulla,
                                   self._t5_enabled, direction, self._tm2_release_at_rest, candidates)

    def restore(self, state):
        if (not isinstance(state, ResidentOrtSnapshot) or state.profile != self.PROFILE or
                state.projector_identity != self._projector.identity or type(state.ort_enabled) is not bool or
                type(state.tick) is not int or state.tick < 0 or
                not isinstance(state.ort, OrtCheckpoint) or state.ort.config_sha256 != self.ort.config_sha256 or
                not isinstance(state.point, dict) or not isinstance(state.point.get("point"), dict) or
                state.point["point"].get("tick") != state.tick or state.ort.tick != state.tick):
            raise ValueError("resident Ort checkpoint configuration or clock differs")
        for name in ("tm2", "t5"):
            runtime = getattr(self, f"_{name}_runtime")
            snapshot = getattr(state, name)
            enabled = getattr(state, f"{name}_enabled")
            if type(enabled) is not bool:
                raise ValueError(f"invalid {name} checkpoint gate")
            if runtime is None:
                if snapshot is not None or enabled:
                    raise ValueError(f"checkpoint has a {name} route absent from the owner")
            elif (not isinstance(snapshot, OrtCheckpoint) or
                  snapshot.config_sha256 != getattr(self, name).config_sha256 or snapshot.tick != state.tick):
                raise ValueError(f"{name} checkpoint configuration or clock differs")
        if (type(state.tm2_release_at_rest) is not bool or
                (state.tm2_release_at_rest and self._tm2_runtime is None)):
            raise ValueError("invalid checkpoint for clamped Tm2 release")
        if (type(state.candidates) is not tuple or len(state.candidates) != len(self._candidates)):
            raise ValueError("graded candidate checkpoint routes differ")
        for saved, (name, owner) in zip(state.candidates, self._candidates.items()):
            if (not isinstance(saved, GradedProjectionSnapshot) or saved.name != name
                    or type(saved.release_at_rest) is not bool or not isinstance(saved.route, OrtCheckpoint)
                    or saved.route.tick != state.tick or saved.route.config_sha256 != owner.config_sha256):
                raise ValueError(f"invalid graded candidate checkpoint for {name}")
        self._valid = False
        super().restore(state.point)
        self._ort_runtime.restore(state.ort)
        if self._tm2_runtime is not None:
            self._tm2_runtime.restore(state.tm2)
        if self._t5_runtime is not None:
            self._t5_runtime.restore(state.t5)
        for saved in state.candidates:
            self._candidate_runtime[saved.name].restore(saved.route)
        self._ort_enabled = state.ort_enabled
        self._tm2_enabled = state.tm2_enabled
        self._tm2_release_at_rest = state.tm2_release_at_rest
        self._t5_enabled = state.t5_enabled
        self._candidate_held = {saved.name for saved in state.candidates if saved.release_at_rest}
        self._valid = True

    def close(self):
        if self._cuda is not None:
            self._cuda.close()
