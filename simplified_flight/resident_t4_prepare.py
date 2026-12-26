"""Single T4 passive membrane in the resident point preparation phase."""

import ctypes as ct
from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np

from .dnovs2_cuda import NvrtcModule, _check
from .t4_joint_membrane import decaying_current_delta_mv, passive_step


@dataclass(frozen=True, slots=True)
class JointT4Config:
    route_names: tuple[str, str]
    cap_pf: float
    leak_ns: float
    leak_mv: float
    max_ns: tuple[float, float]

    def __post_init__(self):
        if (len(self.route_names) != 2 or len(set(self.route_names)) != 2 or len(self.max_ns) != 2
                or not all(math.isfinite(x) for x in (self.cap_pf, self.leak_ns, self.leak_mv, *self.max_ns))
                or min(self.cap_pf, self.leak_ns, *self.max_ns) <= 0):
            raise ValueError("invalid T4 membrane parameters")


class T4Membrane:
    def __init__(self, config, routes, ref):
        glu, ach = routes
        if len(glu.target_indices) != 1 or not np.array_equal(glu.target_indices, ach.target_indices):
            raise ValueError("joint conductances must address the same single T4")
        self.config = config
        self.routes = routes
        self.target = int(glu.target_indices[0])
        if not ref.ordinary[self.target] or ref.sensory[self.target] or not glu._chloride < config.leak_mv < ach._chloride:
            raise ValueError("T4 requires an ordinary nonsensory target and ordered reversal potentials")
        self.reversal = (glu._chloride, ach._chloride)
        self.parameters = dict(dt_ms=ref.dt, capacitance_pf=config.cap_pf, leak_ns=config.leak_ns,
                               leak_reversal_mv=config.leak_mv, reversal_mv=self.reversal)
        self.dt, self.tm, self.ts = ref.dt, ref.tm, ref.ts

    def _conductance(self):
        return self.config.cap_pf * np.array([route.conductance_rate_per_ms[0] for route in self.routes])

    def equilibrium(self):
        g = self._conductance()
        return (self.config.leak_ns * self.config.leak_mv + g @ self.reversal) / (self.config.leak_ns + g.sum())

    def step(self, voltage, synapse):
        g = self._conductance()
        return passive_step(voltage, conductance_ns=g, **self.parameters) + decaying_current_delta_mv(
            dt_ms=self.dt, capacitance_pf=self.config.cap_pf, total_conductance_ns=self.config.leak_ns + g.sum(),
            initial_current_pa=self.config.cap_pf * synapse / self.tm, decay_tau_ms=self.ts)


class CudaT4Prepare(NvrtcModule):
    def __init__(self, membrane, routes, owner, toolkit):
        import torch

        stream = owner.stream
        glu, ach = routes
        if any(route.stream != stream for route in routes):
            raise ValueError("joint T4 receivers must use the point owner's stream")
        source = Path(__file__).with_suffix(".cu")
        super().__init__(stream, toolkit, source.read_bytes(), source.name)
        try:
            self.kernel = self.function("prepare_t4")
            self.routes = routes
            config, q = owner.config, owner.workspace
            with torch.cuda.stream(stream):
                self.target = torch.tensor(membrane.target, dtype=torch.int64, device=stream.device)
                self.failure = torch.zeros(1, dtype=torch.int32, device=stream.device)
            cell = membrane.config
            self.parameters = (
                ct.c_int64(config.n), ct.c_int64(config.slots),
                *(ct.c_void_p(t.data_ptr()) for t in (self.target, q["ready"], glu._conductance, ach._conductance)),
                *(ct.c_double(x) for x in (cell.cap_pf, cell.leak_ns, cell.leak_mv, *membrane.reversal,
                                          membrane.dt, 1. / membrane.tm, 1. / membrane.ts, config.b, config.threshold)),
                *(ct.c_void_p(q[name].data_ptr()) for name in ("point_v", "point_g", "allowed", "spikes", "point_ring")),
                ct.c_void_p(self.failure.data_ptr()),
            )
        except Exception:
            self.close()
            raise

    def __call__(self, tick):
        import torch

        if (not self.module or self.stream != torch.cuda.current_stream(self.stream.device)
                or any(route.tick != tick or route._emitted_voltage is not None for route in self.routes)):
            raise ValueError("joint T4 preparation requires the initial receptor state in the owning stream")
        values = (ct.c_int64(tick), *self.parameters)
        args = (ct.c_void_p * len(values))(*(ct.addressof(x) for x in values))
        with torch.cuda.device(self.stream.device):
            _check(self.driver.cuLaunchKernel(self.kernel, 1, 1, 1, 1, 1, 1, 0,
                                             ct.c_void_p(self.stream.cuda_stream), args, None), "prepare_t4")

    def failed(self):
        import torch

        with torch.cuda.stream(self.stream):
            return bool(self.failure.item())
