"""Resident Windows CUDA implementation of the LaminaOrt state transition."""

from copy import copy
import ctypes as ct
from math import isfinite
from pathlib import Path

import numpy as np

from .dnovs2_cuda import NvrtcModule, _check
from .lamina_ort import LaminaOrt, OrtCheckpoint, _tick, _voltages


class CudaLaminaOrt(NvrtcModule):
    """Own Ort release, its delay ring and receptor conductance on one stream.

    The owning point runtime supplies pre-reset voltages and the eligibility mask.
    Optional tonic compensation matches the calling CPU circuit's convention.
    Disabling the route gates its voltage step and leaves its chemical state active.
    For several routes, enqueue every emit before any deliver on the same stream.
    """

    def __init__(self, ort, stream, toolkit_bin, *, tonic_kick=None):
        import torch

        if not isinstance(ort, LaminaOrt):
            raise TypeError("expected a configured LaminaOrt")
        state = ort.checkpoint()
        self.tick = state.tick
        self.config_sha256 = state.config_sha256
        self._delay = ort._delay
        self._slots = state.history.shape[0]
        self._source_count = len(ort.source_indices)
        self._target_count = len(ort.target_indices)
        self._point_size = int(max(ort.source_indices[-1], ort.target_indices[-1])) + 1
        self._history_stride = self._source_count * np.dtype(np.float64).itemsize
        self._failed = False
        self._emitted_voltage = None

        # The CPU route orders pairs by source and then target. Grouping by
        # target preserves that original addition order within each target.
        order = np.argsort(ort._target, kind="stable")
        rows = np.empty(self._target_count + 1, dtype=np.int64)
        rows[0] = 0
        np.cumsum(np.bincount(ort._target, minlength=self._target_count), out=rows[1:])
        tonic = (np.zeros(self._target_count) if tonic_kick is None else
                 _voltages(tonic_kick, self._target_count, "Ort tonic compensation"))
        # Use the same checkpoint checks without mutating the CPU circuit.
        self._validator = copy(ort)
        self._validator._release, self._validator._history = state.release, state.history
        self._validator._conductance = state.conductance
        source = Path(__file__).with_suffix(".cu")
        super().__init__(stream, toolkit_bin, source.read_bytes(), source.name)
        try:
            self._emit_kernel = self.function("ort_emit")
            self._deliver_kernel = self.function("ort_deliver")
            self._stream_pointer = ct.c_void_p(stream.cuda_stream)
            with torch.cuda.stream(stream):
                self._source, self._target, self._rows, self._edge_source, self._rates, self._tonic, \
                    self._release, self._history, self._conductance = (
                        torch.tensor(values, device=stream.device) for values in
                        (ort.source_indices, ort.target_indices, rows, ort._source[order], ort._rates[order],
                         tonic, state.release, state.history, state.conductance))
                self._failure = torch.zeros(1, dtype=torch.int32, device=stream.device)
                self._post_sample = torch.empty(self._target_count, dtype=torch.float64, device=stream.device)
            self._history_pointer = self._history.data_ptr()
            self._emit_args = (
                ct.c_int64(self._source_count), self._pointer(self._source), ct.c_double(ort._midpoint),
                ct.c_double(ort._rise), ct.c_double(ort._release_step), self._pointer(self._release),
                ct.c_int64(self._target_count), self._pointer(self._target), self._pointer(self._post_sample),
                self._pointer(self._failure))
            self._deliver_args = (
                ct.c_int64(self._target_count), self._pointer(self._target), self._pointer(self._rows),
                self._pointer(self._edge_source), self._pointer(self._rates), self._pointer(self._tonic),
                ct.c_double(ort._dt), ct.c_double(ort._chloride), ct.c_double(ort._receptor_step),
                self._pointer(self._conductance), self._pointer(self._post_sample), self._pointer(self._failure))
        except Exception:
            self.close()
            raise

    @staticmethod
    def _pointer(tensor):
        return ct.c_void_p(tensor.data_ptr())

    def _launch(self, kernel, name, count, *values):
        args = (ct.c_void_p * len(values))(*(ct.addressof(value) for value in values))
        threads = 128
        try:
            _check(self.driver.cuLaunchKernel(kernel, (count + threads - 1) // threads, 1, 1,
                                             threads, 1, 1, 0, self._stream_pointer, args, None), name)
        except Exception:
            self._failed = True
            raise

    def _check_voltage(self, tick, voltage, *, delivering):
        import torch

        tick = _tick(tick)
        next_tick = _tick(tick + 1)
        if (not self.module or self._failed or tick != self.tick
                or delivering != (self._emitted_voltage is not None)
                or torch.cuda.current_stream(self.stream.device) != self.stream
                or voltage.device != self.stream.device or voltage.ndim != 1 or not voltage.is_contiguous()
                or voltage.dtype != torch.float64 or voltage.numel() < self._point_size):
            raise ValueError("invalid Ort CUDA phase, voltage, clock or owning stream")
        if delivering and (voltage.data_ptr(), voltage.shape) != self._emitted_voltage[1:]:
            raise ValueError("Ort CUDA delivery requires the voltage buffer used at emit")
        return tick, next_tick

    def _check_delivery(self, voltage, allowed, enabled):
        import torch

        if (type(enabled) is not bool or allowed.device != self.stream.device
                or allowed.dtype not in (torch.uint8, torch.bool) or not allowed.is_contiguous()
                or voltage.shape != allowed.shape):
            raise ValueError("invalid Ort CUDA delivery gate or eligibility mask")

    def _enqueue_emit(self, tick, voltage, clamped_pre=None):
        row = ct.c_void_p(self._history_pointer + (tick % self._slots) * self._history_stride)
        pointer = self._pointer(voltage)
        self._launch(self._emit_kernel, "ort_emit", max(self._source_count, self._target_count),
                     *self._emit_args, pointer, row, ct.c_int(clamped_pre is not None),
                     ct.c_double(0. if clamped_pre is None else clamped_pre))
        self._emitted_voltage = voltage, pointer.value, voltage.shape

    def _enqueue_deliver(self, tick, next_tick, voltage, allowed, enabled):
        arrival = ct.c_void_p(self._history_pointer + ((tick - self._delay) % self._slots) * self._history_stride)
        self._launch(self._deliver_kernel, "ort_deliver", self._target_count, *self._deliver_args,
                     arrival, self._pointer(voltage), self._pointer(allowed), ct.c_int(enabled))
        self._emitted_voltage = None
        self.tick = next_tick

    def emit(self, tick, voltage_tensor, *, clamped_pre=None):
        """Queue graded release, optionally from a fixed presynaptic voltage."""
        import torch

        tick, _ = self._check_voltage(tick, voltage_tensor, delivering=False)
        if clamped_pre is not None and not isfinite(clamped_pre):
            raise ValueError("clamped Ort presynaptic voltage must be finite")
        with torch.cuda.device(self.stream.device):
            self._enqueue_emit(tick, voltage_tensor, clamped_pre)

    def deliver(self, tick, voltage_tensor, allowed_tensor, enabled):
        """Update the receptor state and apply a step based on the sampled Vpost."""
        import torch

        tick, next_tick = self._check_voltage(tick, voltage_tensor, delivering=True)
        self._check_delivery(voltage_tensor, allowed_tensor, enabled)
        with torch.cuda.device(self.stream.device):
            self._enqueue_deliver(tick, next_tick, voltage_tensor, allowed_tensor, enabled)

    def advance(self, tick, voltage_tensor, allowed_tensor, enabled):
        """Enqueue one complete single-route transition."""
        import torch

        tick, next_tick = self._check_voltage(tick, voltage_tensor, delivering=False)
        self._check_delivery(voltage_tensor, allowed_tensor, enabled)
        with torch.cuda.device(self.stream.device):
            self._enqueue_emit(tick, voltage_tensor)
            self._enqueue_deliver(tick, next_tick, voltage_tensor, allowed_tensor, enabled)

    def check_failure(self):
        """Check device failure at an existing host observation boundary."""
        import torch

        if not self.module or self._failed:
            raise RuntimeError("Ort CUDA owner needs a compatible checkpoint")
        with torch.cuda.stream(self.stream):
            if self._failure.item():
                self._failed = True
                raise RuntimeError("nonfinite Ort CUDA source or target state")

    def checkpoint(self):
        import torch

        if self._emitted_voltage is not None:
            raise RuntimeError("finish Ort CUDA delivery before checkpointing")
        with torch.cuda.stream(self.stream):
            self.check_failure()
            return OrtCheckpoint(self.config_sha256, self.tick, self._release.cpu().numpy(),
                                 self._history.cpu().numpy(), self._conductance.cpu().numpy())

    def restore(self, state):
        import torch

        if not self.module:
            raise RuntimeError("Ort CUDA owner is closed")
        verified = self._validator
        verified.restore(state)
        self._failed = True
        with torch.cuda.stream(self.stream):
            for device, values in ((self._release, verified._release), (self._history, verified._history),
                                   (self._conductance, verified._conductance)):
                device.copy_(torch.from_numpy(values))
            self._failure.zero_()
            self.stream.synchronize()
        self.tick = verified.tick
        self._emitted_voltage = None
        self._failed = False
