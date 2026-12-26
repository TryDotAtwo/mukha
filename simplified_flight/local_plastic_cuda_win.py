"""Windows launches of the existing binary-spike plasticity and delayed gather."""

import ctypes as ct

from .dnovs2_cuda import NvrtcModule, _check


class LocalPlasticCudaWin(NvrtcModule):
    def __init__(self, stream, toolkit_bin, source_dir):
        bridge = (source_dir / "apl_local_spike_bridge_20261122.cu").read_bytes()
        gather = (source_dir / "apl_local_off_gather_20261122.cu").read_bytes()
        types = bridge[bridge.index(b"struct BridgeParams"):bridge.index(b"struct BridgeBinding")]
        update = bridge[bridge.index(b"__global__ void update_binary"):bridge.index(b"class Bridge {")]
        gather = gather[gather.index(b"__global__ void gather"):gather.index(b"class Gather {")]
        typedefs = (b"typedef unsigned char uint8_t; typedef unsigned short uint16_t;"
                    b"typedef unsigned int uint32_t; typedef int int32_t; typedef unsigned long long uint64_t;\n")
        ordered = gather.replace(b"void gather(", b"void gather_ordered(")
        ordered = ordered.replace(b"double sum = 0.0;", b"double sum = incoming[target];")
        ordered = ordered.replace(b"incoming[target] += sum;", b"incoming[target] = sum;")
        source = typedefs + types + update + gather + ordered
        super().__init__(stream, toolkit_bin, source.replace(b"__global__ void", b'extern "C" __global__ void'),
                         "local_plastic_device.cu")
        try:
            self.update_kernel = self.function("update_binary")
            self.gather_kernel = self.function("gather")
            self.gather_ordered_kernel = self.function("gather_ordered")
        except Exception:
            self.close()
            raise

    def _launch(self, kernel, count, *values):
        import torch

        args = (ct.c_void_p * len(values))(*(ct.addressof(value) for value in values))
        with torch.cuda.device(self.stream.device):
            _check(self.driver.cuLaunchKernel(kernel, (count + 255) // 256, 1, 1, 256, 1, 1, 0,
                                             ct.c_void_p(self.stream.cuda_stream), args, None), "local plasticity")

    def bind_reference(self, reference, workspace):
        """Bind the CPU model's contact order to the device gather's target order."""
        import numpy as np
        import torch

        n = workspace["graph"].numel()
        post = reference.local_post
        if np.any((post < 0) | (post >= n)):
            raise ValueError("plastic contact target outside the graph")
        # Stable order preserves the CPU addition order within each target.
        order = np.argsort(post, kind="stable")
        rows = np.empty(n + 1, dtype=np.int32)
        rows[0] = 0
        np.cumsum(np.bincount(post, minlength=n), out=rows[1:])
        with torch.cuda.stream(self.stream):
            def upload(values, dtype):
                return torch.tensor(values, dtype=dtype, device=self.stream.device)

            state = upload(reference.local_state[order], torch.float64)
            ring = upload(reference.release_ring[:, order], torch.float64).contiguous()
            failure = torch.zeros(1, dtype=torch.int32, device=self.stream.device)
            update, gather = self.bind(
                reference.local_step, reference.delay,
                groups=upload(reference.local_groups, torch.float64),
                coefficients=upload(reference.local_coefficients, torch.float64),
                group_ids=upload(reference.local_group_ids[order], torch.int16),
                pre=upload(reference.local_pre[order], torch.int32),
                teacher=upload(reference.local_teacher[order], torch.int32),
                spikes=workspace["spikes"], state=state, ring=ring, failure=failure,
                rows=upload(rows, torch.int32), weights=upload(reference.local_weight[order], torch.float64),
                incoming=workspace["graph"],
            )
        return update, gather, state, ring, failure, order

    def bind(self, dt, delay, *, groups, coefficients, group_ids, pre, teacher, spikes,
             state, ring, failure, rows, weights, incoming):
        """Bind validated workspace arrays owned by the current network."""
        import math
        import torch

        arrays = (groups, coefficients, group_ids, pre, teacher, spikes, state, ring, failure, rows, weights, incoming)
        if any(t.device != self.stream.device or not t.is_contiguous() for t in arrays):
            raise ValueError("plasticity requires contiguous buffers on the owning device")
        k, n = weights.numel(), incoming.numel()
        slots = delay + 1
        if (not self.module or not math.isfinite(dt) or dt <= 0 or delay < 1 or not k or not n
                or ring.shape != (slots, k) or state.shape != (k, 5)
                or groups.ndim != 2 or groups.shape[1] != 7 or coefficients.shape != groups.shape
                or any(t.shape != (k,) for t in (group_ids, pre, teacher, weights))
                or rows.shape != (n + 1,) or spikes.shape != (n,) or failure.numel() != 1
                or any(t.dtype != torch.float64 for t in (groups, coefficients, state, ring, weights, incoming))
                or group_ids.dtype not in (torch.int16, torch.uint16) or spikes.dtype != torch.uint8
                or any(t.dtype != torch.int32 for t in (pre, teacher, rows, failure))):
            raise ValueError("invalid plasticity buffer layout")
        group_p, coeff_p, ids_p, pre_p, teacher_p, spikes_p, state_p, _, failure_p, rows_p, weights_p, incoming_p = (
            ct.c_void_p(t.data_ptr()) for t in arrays)
        ring_p = ct.c_void_p(ring.data_ptr())
        n_arg, k_arg, slots_arg, delay_arg = ct.c_uint32(n), ct.c_uint64(k), ct.c_uint32(slots), ct.c_uint32(delay)
        dt_arg = ct.c_double(dt)

        def update(tick, induction):
            if not self.module or type(induction) is not bool or not 0 <= tick < 2**63 - slots:
                raise ValueError("invalid plasticity tick")
            released = ct.c_void_p(ring_p.value + (tick % slots) * k * ring.element_size())
            self._launch(self.update_kernel, k, k_arg, ct.c_uint64(tick), dt_arg, group_p, coeff_p,
                         ids_p, pre_p, teacher_p, spikes_p, ct.c_int(induction), state_p, released, failure_p)

        def gather_delayed(tick, *, ordered=False):
            if not self.module or not 0 <= tick < 2**63 - slots:
                raise ValueError("invalid gather tick")
            kernel = self.gather_ordered_kernel if ordered else self.gather_kernel
            self._launch(kernel, n, n_arg, k_arg, slots_arg, delay_arg, ct.c_uint64(tick),
                         rows_p, weights_p, ring_p, incoming_p)

        # Keep the borrowed tensors alive until both callbacks are released.
        update.buffers = gather_delayed.buffers = arrays
        return update, gather_delayed
