"""Read two resident receptor states and integrate one shared passive membrane."""

import ctypes as ct
import math
from pathlib import Path

import numpy as np

from .dnovs2_cuda import NvrtcModule, _check
from .lamina_ort_cuda import CudaLaminaOrt
from .lamina_ort import _tick


class CudaT4Membrane(NvrtcModule):
    """Both receptor owners finish delivery on this stream before each step.

    Routes keep their own state and lifetime. This object keeps the two owners
    alive and binds the subset on which their target order agrees. The caller
    checkpoints voltage and both route states together.
    """

    def __init__(self, glutamate, acetylcholine, toolkit, *, cap_pf, leak_ns, leak_mv):
        import torch

        if not isinstance(glutamate, CudaLaminaOrt) or not isinstance(acetylcholine, CudaLaminaOrt):
            raise TypeError("joint T4 needs two resident graded receptor owners")
        glu, ach = glutamate._validator, acetylcholine._validator
        self.routes = (glutamate, acetylcholine)
        if (glutamate is acetylcholine or glutamate.stream != acetylcholine.stream
                or not glutamate.module or not acetylcholine.module
                or glutamate.tick != acetylcholine.tick
                or glu._dt != ach._dt or not np.array_equal(glu.target_indices, ach.target_indices)
                or not glu._chloride < leak_mv < ach._chloride
                or not all(map(math.isfinite, (cap_pf, leak_ns, leak_mv)))
                or cap_pf <= 0 or leak_ns <= 0):
            raise ValueError("incompatible T4 receptor geometry or physical parameters")
        required = int(glu.target_indices[-1]) + 1
        self.minimum_size = required
        self.tick = glutamate.tick
        stream = glutamate.stream
        source = Path(__file__).with_suffix(".cu")
        super().__init__(stream, toolkit, source.read_bytes(), source.name)
        try:
            self._kernel = self.function("joint_t4")
            self._count = len(glu.target_indices)
            with torch.cuda.stream(stream):
                self.targets = torch.tensor(glu.target_indices, device=stream.device)
                self.failure = torch.zeros(1, dtype=torch.int32, device=stream.device)
            self._parameters = (
                ct.c_int64(self._count), ct.c_void_p(self.targets.data_ptr()),
                ct.c_void_p(glutamate._conductance.data_ptr()), ct.c_void_p(acetylcholine._conductance.data_ptr()),
                *(ct.c_double(x) for x in (cap_pf, leak_ns, leak_mv, glu._chloride, ach._chloride, glu._dt)),
            )
        except Exception:
            self.close()
            raise

    def enqueue(self, tick, voltage, current_pa):
        """Advance targets in place from already delivered conductances."""
        import torch

        next_tick = _tick(_tick(tick) + 1)
        stream = self.stream
        if (not self.module or tick != self.tick or torch.cuda.current_stream(stream.device) != stream
                or voltage.device != stream.device or voltage.dtype != torch.float64
                or voltage.ndim != 1 or not voltage.is_contiguous() or voltage.numel() < self.minimum_size
                or not math.isfinite(current_pa)
                or any(not route.module or route.tick != next_tick or route._emitted_voltage is not None
                       for route in self.routes)):
            raise ValueError("joint T4 step requires delivered receptor state and compatible voltage")
        values = (*self._parameters, ct.c_double(current_pa), ct.c_void_p(voltage.data_ptr()),
                  ct.c_void_p(self.failure.data_ptr()))
        args = (ct.c_void_p * len(values))(*(ct.addressof(value) for value in values))
        with torch.cuda.device(stream.device):
            _check(self.driver.cuLaunchKernel(self._kernel, (self._count + 127) // 128, 1, 1, 128, 1, 1, 0,
                                             ct.c_void_p(stream.cuda_stream), args, None), "joint_t4")
        self.tick = next_tick

    def restore_clock(self, tick):
        """Reattach after the caller restores voltage and both receptor states."""
        import torch

        tick = _tick(tick)
        if (not self.module or any(not route.module or route.tick != tick or route._emitted_voltage is not None
                                   for route in self.routes)):
            raise ValueError("joint T4 restore requires both restored receptor states")
        with torch.cuda.stream(self.stream):
            self.failure.zero_()
        self.tick = tick

    def check_failure(self):
        import torch

        with torch.cuda.stream(self.stream):
            if self.failure.item():
                raise RuntimeError("nonfinite joint T4 membrane state")
