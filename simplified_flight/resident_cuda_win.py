"""Resident Windows CUDA execution of a prepared MaleCNS reference."""

from contextlib import ExitStack
from copy import copy
from pathlib import Path

import numpy as np

from .apl_cuda_win import ResidentAplCudaWin
from .local_plastic_cuda_win import LocalPlasticCudaWin
from .timed_cuda_win import TimedCudaWin


class ResidentCudaWin:
    def __init__(self, reference, toolkit_bin, source_dir, *, capture_route=False, segment_forest=False,
                 sparse_ordinary=False, graded_point=False, joint_target=None):
        import torch
        from apl_cuda_contact_route import _prepare as prepare_route
        from apl_cuda_forest import _prepare as prepare_forest
        from apl_cuda_scaled_timed_20261122 import Buffers

        source_dir = Path(source_dir)
        self.stream = torch.cuda.Stream()
        self.resources = ExitStack()
        self.tick = reference.tick
        self.reference = reference
        self.graded_point = graded_point
        self.joint_target = joint_target
        self.prepare_joint = None
        self._poisoned = False
        self.apl = tuple(reference.apl)
        ref = reference
        # The legacy route preparer expects a dict. Keep the sealed CPU
        # reference and all of its arrays untouched.
        route_boundary = copy(ref.boundary)
        route_boundary.forests = dict(ref.boundary.forests)
        route, _, route_apl, _, _, sizes = prepare_route(route_boundary, ref.cutover.edge_weights)
        n, f, _, local_n, _, _ = sizes
        if self.apl != tuple(route_apl):
            raise ValueError("the timed state and the router disagree on APL order")
        parents, axial, cap, leak, rest, pre_parent, pre_child, fraction, pre_rest = ([] for _ in range(9))
        offset = 0
        for key in self.apl:
            cell = ref.boundary.forests[key]
            pre = ref.boundary.projected[(key, "pre")]
            parents.append(np.where(cell.parent < 0, -1, cell.parent + offset))
            axial.append(cell.axial)
            cap.append(ref.cap[key])
            leak.append(ref.leak[key])
            rest.append(np.full(cell.n, ref.apl_rest[key]))
            pre_parent.append(pre.parent + offset)
            pre_child.append(pre.child + offset)
            fraction.append(pre.fraction)
            pre_rest.append(np.full(len(pre.parent), ref.apl_rest[key]))
            offset += cell.n
        forest, _, _ = prepare_forest(*(np.concatenate(parts) for parts in (parents, axial, cap, leak, rest)),
                                       ref.dt, 1)
        matrix = ref.cutover.matrix
        if sparse_ordinary and not np.isfinite(matrix.data).all():
            raise ValueError("sparse ordinary routing requires finite ordinary weights")
        host = dict(
            point_v=ref.point_voltage, point_g=ref.point_synapse, ready=ref.ready_at,
            point_ring=ref.point_ring.astype(np.uint8), ordinary=ref.ordinary.astype(np.uint8),
            sensory=ref.sensory.astype(np.uint8), allowed=np.zeros(n, np.uint8), spikes=np.zeros(n, np.uint8),
            apl_v=np.concatenate([ref.apl_voltage[k] for k in self.apl]),
            apl_g=np.concatenate([ref.apl_synapse[k] for k in self.apl]),
            local_ring=np.concatenate([ref.local_ring[k] for k in self.apl], axis=1),
            arrived_point=np.zeros(n), arrived_local=np.zeros(local_n), graph=np.zeros(n), membrane=np.zeros(f),
            forest_input=np.zeros(f), forest_output=np.zeros(f),
            csr_row=matrix.indptr.astype(np.int32), csr_col=matrix.indices.astype(np.int32),
            csr_weight=matrix.data.astype(np.float64),
            project_parent=np.concatenate(pre_parent).astype(np.int32),
            project_child=np.concatenate(pre_child).astype(np.int32),
            project_fraction=np.concatenate(fraction), project_rest=np.concatenate(pre_rest),
        )
        if joint_target is not None:
            # The selected target's compact preparation owns integration and
            # the current spike. Legacy preparation still reads its delayed spike.
            host["ordinary"][joint_target] = 0
        self.config = Buffers()
        self.config.n, self.config.forest_n, self.config.local_n = n, f, local_n
        self.config.slots, self.config.delay, self.config.refractory = ref.delay + 1, ref.delay, ref.refractory
        for name in ("a", "b", "c", "rest", "threshold", "reset", "pa", "span", "graded_factor"):
            setattr(self.config, name, getattr(ref, name))
        try:
            timed = TimedCudaWin(self.stream, toolkit_bin, source_dir / "apl_cuda_small_timed_kernels_20261122.cu",
                                 sparse_ordinary=sparse_ordinary, graded_point=graded_point)
            self.timed = timed
            self.resources.callback(timed.close)
            apl = ResidentAplCudaWin(self.stream, toolkit_bin, source_dir)
            self.resources.callback(apl.close)
            plastic = LocalPlasticCudaWin(self.stream, toolkit_bin, source_dir)
            self.resources.callback(plastic.close)
            self.sparse_ordinary = None
            with torch.cuda.stream(self.stream):
                self.workspace = {name: torch.tensor(value, device=self.stream.device) for name, value in host.items()}
                if sparse_ordinary:
                    outgoing = matrix.tocsc()
                    source_starts = torch.as_tensor(outgoing.indptr, dtype=torch.int32, device=self.stream.device)
                    source_targets = torch.as_tensor(outgoing.indices, dtype=torch.int32, device=self.stream.device)
            for name, tensor in self.workspace.items():
                setattr(self.config, name, tensor.data_ptr())
            if sparse_ordinary:
                self.sparse_ordinary = timed.bind_sparse_ordinary(self.config, source_starts, source_targets)
            self.advance_tick = apl.bind_prepared_tick(
                timed, self.config, self.workspace, route, forest,
                capture_route=capture_route, segment_forest=segment_forest, sparse_ordinary=self.sparse_ordinary)
            self.update, self.gather, self.local_state, self.release_ring, self.failure, self.local_order = (
                plastic.bind_reference(ref, self.workspace))
        except Exception:
            self.resources.close()
            raise

    def step_device(self, tick, point_drive, forest_drive, induction, *, before_point_reset=None,
                    after_finish=None, pitch=None):
        import torch

        if (self._poisoned or tick != self.tick or type(induction) is not bool
                or (self.joint_target is not None and self.prepare_joint is None)
                or (before_point_reset is not None and (not self.graded_point or not callable(before_point_reset)))):
            raise ValueError("invalid CUDA owner state, clock or induction")
        if torch.cuda.current_stream(self.stream.device) != self.stream:
            raise ValueError("resident CUDA tick must run in its owning stream")
        finish_phase = "finish"
        gather = self.gather
        if pitch is not None:
            source, target, weight = pitch
            if (not 0 <= source < self.config.n or not 0 <= target < self.config.n
                    or source in self.apl or target in self.apl or not np.isfinite(weight)):
                raise ValueError("invalid pitch synapse")
        if pitch is not None or before_point_reset is not None:
            finish_phase = "finish_before_graded" if before_point_reset is not None else "finish_ordered"

            def gather(t):
                if self.sparse_ordinary is None:
                    self.timed.enqueue("accumulate_ordinary", self.config, t, point_drive)
                else:
                    self.sparse_ordinary("accumulate_ordinary", t, point_drive)
                if pitch is not None and weight:
                    self.timed.add_pitch(self.config, source, target, weight)
                self.gather(t, ordered=True)
        try:
            def before_route(t):
                if self.prepare_joint is not None:
                    self.prepare_joint(t)
                self.update(t, induction)

            self.advance_tick(tick, point_drive, forest_drive, before_route=before_route,
                              after_route=gather, before_point_reset=before_point_reset,
                              after_finish=after_finish, finish_phase=finish_phase)
        except Exception:
            self._poisoned = True
            raise
        self.tick += 1

    def advance(self, start_tick, point_inputs, *, induction, observe_nodes, before_point_reset=None,
                after_finish=None, pitch=None):
        """Advance with the flight pilot's selected-node observation contract."""
        import torch

        from .resident_cpu_observation import _point_indices

        points = np.asarray(point_inputs, dtype=np.float64)
        config = self.config
        indices = _point_indices(observe_nodes, config.n)
        if (self._poisoned or start_tick != self.tick or type(induction) is not int or induction not in (0, 1)
                or points.ndim != 2 or points.shape[1] != config.n or not 1 <= len(points) <= 4096
                or not np.isfinite(points).all() or np.any(points[:, self.apl])
                or (pitch is not None and len(points) != 1)):
            raise ValueError("invalid resident flight inputs")
        result = {name: [] for name in ("spikes", "point_voltage", "point_synapse")}
        with torch.cuda.stream(self.stream):
            device = self.stream.device
            node_ids = torch.as_tensor(indices, device=device)
            drives = torch.as_tensor(np.ascontiguousarray(points), device=device)
            forest = torch.zeros(config.forest_n, dtype=torch.float64, device=device)
            for offset, drive in enumerate(drives):
                self.step_device(start_tick + offset, drive, forest, bool(induction),
                                 before_point_reset=before_point_reset, after_finish=after_finish, pitch=pitch)
                for name, field in (("spikes", "spikes"), ("point_voltage", "point_v"), ("point_synapse", "point_g")):
                    result[name].append(self.workspace[field].index_select(0, node_ids))
            result = {name: torch.stack(values).cpu().numpy() for name, values in result.items()}
            self._check_failure()
        return result

    def _check_failure(self):
        if self.failure.item():
            self._poisoned = True
            raise RuntimeError("invalid CUDA local plasticity state")
        if self.prepare_joint is not None and self.prepare_joint.failed():
            self._poisoned = True
            raise RuntimeError("nonfinite joint T4 state")

    def read_point_state(self, nodes):
        """Copy only the diagnostic neurons before a tick."""
        import torch

        with torch.cuda.stream(self.stream):
            idx = torch.as_tensor(nodes, device=self.stream.device)
            return tuple(self.workspace[name].index_select(0, idx).cpu().numpy()
                         for name in ("point_v", "point_g", "ready"))

    def checkpoint(self):
        """Return the portable combined CPU/CUDA checkpoint in original contact order."""
        import torch

        if self._poisoned:
            raise RuntimeError("cannot checkpoint an inactive CUDA owner")
        ref = self.reference
        with torch.cuda.stream(self.stream):
            self._check_failure()
            state = ref.checkpoint()
            point = state["point"]
            point["tick"] = self.tick
            for name, field in (("point_voltage", "point_v"), ("point_synapse", "point_g"),
                                ("ready_at", "ready"), ("point_ring", "point_ring")):
                point[name] = self.workspace[field].cpu().numpy()
            point["point_ring"] = point["point_ring"].astype(bool)
            for name, field in (("apl_voltage", "apl_v"), ("apl_synapse", "apl_g"), ("local_ring", "local_ring")):
                arrays = point[name]
                axis = -1
                offsets = np.cumsum([arrays[k].shape[axis] for k in self.apl])[:-1]
                point[name] = dict(zip(self.apl, np.split(self.workspace[field].cpu().numpy(), offsets, axis=axis)))
            reverse = np.argsort(self.local_order)
            state["local_state"] = self.local_state.cpu().numpy()[reverse]
            state["release_ring"] = np.ascontiguousarray(self.release_ring.cpu().numpy()[:, reverse])
        return state

    def restore(self, state):
        """Validate the checkpoint on the host before copying into bound device buffers."""
        import torch

        if self._poisoned:
            raise RuntimeError("restore into a fresh CUDA owner after a failure")
        ref = self.reference
        ref.restore(state)
        host = dict(point_v=ref.point_voltage, point_g=ref.point_synapse, ready=ref.ready_at,
                    point_ring=ref.point_ring.astype(np.uint8),
                    apl_v=np.concatenate([ref.apl_voltage[k] for k in self.apl]),
                    apl_g=np.concatenate([ref.apl_synapse[k] for k in self.apl]),
                    local_ring=np.concatenate([ref.local_ring[k] for k in self.apl], axis=1))
        try:
            with torch.cuda.stream(self.stream):
                pairs = [(self.workspace[name], value) for name, value in host.items()]
                pairs.extend(((self.local_state, ref.local_state[self.local_order]),
                              (self.release_ring, ref.release_ring[:, self.local_order])))
                for tensor, values in pairs:
                    tensor.copy_(torch.as_tensor(values, device=self.stream.device))
                self.failure.zero_()
                self.stream.synchronize()
        except Exception:
            self._poisoned = True
            raise
        self.tick = ref.tick

    def close(self):
        self._poisoned = True
        self.stream.synchronize()
        self.advance_tick = None
        self.resources.close()
