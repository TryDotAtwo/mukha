"""Windows device launches for the existing CUDA timed point/forest phases."""

import ctypes as ct
from pathlib import Path

from .dnovs2_cuda import NvrtcModule, _check


class TimedCudaWin(NvrtcModule):
    def __init__(self, stream, toolkit_bin, source_path, *, sparse_ordinary=False, graded_point=False):
        source = source_path.read_bytes()
        start = source.index(b"struct TimedBuffers")
        end = source.index(b"static int launch(", start)
        typedefs = b"typedef int int32_t; typedef long long int64_t; typedef unsigned char uint8_t;\n"
        kernels = source[start:end]
        finish = kernels[kernels.index(b"__global__ void finish"):]
        first, last = finish.index(b"        double ordinary_sum"), finish.index(b"        if (q.allowed")
        ordinary_loop = finish[first:last]
        finish_ordered = (finish[:first] + finish[last:]).replace(b"void finish(", b"void finish_ordered(")
        ordinary = (b"\n__global__ void accumulate_ordinary(TimedBuffers q, int64_t tick, const double* input) {\n"
                    b"    const int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
                    b"    if (i < q.n) {\n" + ordinary_loop + b"    }\n}\n")
        pitch = b"""
__global__ void add_pitch(TimedBuffers q, int source, int target, double weight) {
    if (!blockIdx.x && !threadIdx.x && q.arrived_point[source])
        q.graph[target] += weight * q.arrived_point[source];
}
"""
        kernels += finish_ordered + ordinary + pitch
        phase_names = ["prepare", "finish", "finish_ordered", "accumulate_ordinary", "add_pitch"]
        if graded_point:
            reset = finish_ordered.index(b"        if (q.spikes[i])")
            forest = finish_ordered.index(b"    if (i < q.forest_n)", reset)
            before = finish_ordered[:reset] + b"    }\n" + finish_ordered[forest:]
            after = finish_ordered[:finish_ordered.index(b"        if (q.allowed")]
            after += finish_ordered[reset:forest] + b"}\n"
            for name, kernel in (("finish_before_graded", before), ("finish_after_graded", after)):
                kernels += kernel.replace(b"void finish_ordered(", f"void {name}(".encode(), 1)
                phase_names.append(name)
        sparse_phases = {}
        if sparse_ordinary:
            # An unmarked row has only finite weight times +0.0, so its sum
            # stays +0.0. Keep q.graph's add even for those rows.
            first_product = ordinary_loop.index(b"        for (")
            end_sum = ordinary_loop.index(b"        q.graph")
            marked_loop = (ordinary_loop[:first_product] + b"        if (touched[i]) {\n" +
                           b"".join(b"    " + line for line in
                                    ordinary_loop[first_product:end_sum].splitlines(keepends=True)) +
                           b"        }\n" + ordinary_loop[end_sum:])
            for phase, kernel in (("finish", finish), ("accumulate_ordinary", ordinary)):
                name = phase + "_sparse"
                sparse_phases[phase] = name
                kernels += kernel.replace(ordinary_loop, marked_loop, 1).replace(
                    f"void {phase}(".encode(), f"void {name}(".encode(), 1).replace(
                    b") {", b", const int32_t* touched) {", 1)
            kernels += Path(__file__).with_name("timed_sparse_ordinary_cuda.cu").read_bytes()
        kernels = kernels.replace(b"__global__ void", b'extern "C" __global__ void')
        super().__init__(stream, toolkit_bin, typedefs + kernels, source_path.name)
        try:
            self.phases = {name: self.function(name) for name in phase_names}
            self._sparse_phases = {phase: self.function(name) for phase, name in sparse_phases.items()}
            self._mark_ordinary = self.function("mark_ordinary_targets") if sparse_ordinary else None
        except Exception:
            self.close()
            raise

    def _timed_arguments(self, phase, buffers, tick, input_tensor):
        import torch

        if (not self.module or not 0 <= tick < 2**63 - buffers.slots
                or buffers.n < 1 or buffers.delay < 1 or buffers.slots != buffers.delay + 1
                or input_tensor.device != self.stream.device or input_tensor.dtype != torch.float64
                or input_tensor.ndim != 1 or not input_tensor.is_contiguous()):
            raise ValueError("invalid timed CUDA launch")
        needed = buffers.forest_n if phase == "prepare" else buffers.n
        if input_tensor.numel() < needed:
            raise ValueError("timed CUDA input is too short")
        address = ct.c_void_p(input_tensor.data_ptr())
        clock = ct.c_int64(tick)
        return buffers, clock, address

    def enqueue(self, phase, buffers, tick, input_tensor):
        import torch

        values = self._timed_arguments(phase, buffers, tick, input_tensor)
        args = (ct.c_void_p * 3)(*(ct.addressof(value) for value in values))
        blocks = (max(buffers.n, buffers.forest_n, buffers.local_n) + 127) // 128
        with torch.cuda.device(self.stream.device):
            _check(self.driver.cuLaunchKernel(self.phases[phase], blocks, 1, 1, 128, 1, 1, 0,
                                             ct.c_void_p(self.stream.cuda_stream), args, None), phase)

    def bind_sparse_ordinary(self, buffers, source_starts, source_targets):
        """Bind an immutable CSC index made from the same finite-weight ordinary CSR.

        The owner validates edge bounds and layout before uploading the CSC index.
        Enqueue after prepare, with both the delayed arrivals and CSR on our stream.
        """
        import torch

        device = self.stream.device
        if (not self._mark_ordinary or not self.module or buffers.n < 1
                or any(t.device != device or t.dtype != torch.int32 or
                       t.ndim != 1 or not t.is_contiguous() for t in (source_starts, source_targets))
                or source_starts.numel() != buffers.n + 1 or source_targets.numel() >= 2**31):
            raise ValueError("invalid resident sparse ordinary buffers")
        with torch.cuda.stream(self.stream):
            touched = torch.empty(buffers.n, dtype=torch.int32, device=device)

        stream = ct.c_void_p(self.stream.cuda_stream)
        mark_blocks = (buffers.n + 127) // 128
        sum_blocks = (max(buffers.n, buffers.forest_n, buffers.local_n) + 127) // 128

        def enqueue_sparse(phase, tick, input_tensor):
            kernel = self._sparse_phases.get(phase)
            if kernel is None or torch.cuda.current_stream(device) != self.stream:
                raise ValueError("sparse ordinary phase requires its owning CUDA stream")
            values = self._timed_arguments(phase, buffers, tick, input_tensor)
            flag_pointer = ct.c_void_p(touched.data_ptr())
            mark_values = (buffers, ct.c_void_p(source_starts.data_ptr()),
                           ct.c_void_p(source_targets.data_ptr()), flag_pointer)
            mark_args = (ct.c_void_p * 4)(*(ct.addressof(value) for value in mark_values))
            sum_args = (ct.c_void_p * 4)(*(ct.addressof(value) for value in (*values, flag_pointer)))
            with torch.cuda.device(device):
                touched.zero_()
                _check(self.driver.cuLaunchKernel(self._mark_ordinary, mark_blocks, 1, 1, 128, 1, 1, 0,
                                                 stream, mark_args, None), "mark_ordinary_targets")
                _check(self.driver.cuLaunchKernel(kernel, sum_blocks, 1, 1, 128, 1, 1, 0,
                                                 stream, sum_args, None), phase + "_sparse")

        return enqueue_sparse

    def add_pitch(self, buffers, source, target, weight):
        import torch

        values = (buffers, ct.c_int32(source), ct.c_int32(target), ct.c_double(weight))
        args = (ct.c_void_p * len(values))(*(ct.addressof(value) for value in values))
        with torch.cuda.device(self.stream.device):
            _check(self.driver.cuLaunchKernel(self.phases["add_pitch"], 1, 1, 1, 1, 1, 1, 0,
                                             ct.c_void_p(self.stream.cuda_stream), args, None), "add_pitch")
