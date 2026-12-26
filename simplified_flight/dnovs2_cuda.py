"""NVRTC binding for resident CUDA kernels using a PyTorch stream."""

from contextlib import nullcontext
import ctypes as ct
import os
from pathlib import Path
import sys


def _check(code, operation):
    if code:
        raise RuntimeError(f"{operation} returned CUDA status {code}")


class NvrtcModule:
    """Compile device source in the PyTorch CUDA context."""

    def __init__(self, stream, toolkit_bin, source, name):
        import torch

        if not stream.cuda_stream:
            raise ValueError("NVRTC kernels require an explicit CUDA stream")
        self.stream = stream
        toolkit_bin = Path(toolkit_bin).absolute()
        if os.name == "nt":
            load = ct.WinDLL
            rtc_path = toolkit_bin / "nvrtc64_120_0.dll"
            driver_name = "nvcuda.dll"
            library_path = os.add_dll_directory(str(toolkit_bin))
        elif sys.platform == "linux":
            load = ct.CDLL
            rtc_path = toolkit_bin.parent / "lib64" / "libnvrtc.so.12"
            driver_name = "libcuda.so.1"
            library_path = nullcontext()
        else:
            raise ValueError(f"unsupported NVRTC host platform: {sys.platform}")
        with library_path:
            rtc = load(str(rtc_path))
            major, minor = torch.cuda.get_device_capability(stream.device)
            options = (ct.c_char_p * 2)(f"--gpu-architecture=compute_{major}{minor}".encode(), b"--fmad=false")
            program = ct.c_void_p()
            _check(rtc.nvrtcCreateProgram(ct.byref(program), source, name.encode(), 0, None, None),
                   "nvrtcCreateProgram")
            try:
                status = rtc.nvrtcCompileProgram(program, len(options), options)
                if status:
                    size = ct.c_size_t()
                    _check(rtc.nvrtcGetProgramLogSize(program, ct.byref(size)), "nvrtcGetProgramLogSize")
                    log = ct.create_string_buffer(size.value)
                    _check(rtc.nvrtcGetProgramLog(program, log), "nvrtcGetProgramLog")
                    raise RuntimeError(log.value.decode(errors="replace"))
                size = ct.c_size_t()
                _check(rtc.nvrtcGetPTXSize(program, ct.byref(size)), "nvrtcGetPTXSize")
                ptx = ct.create_string_buffer(size.value)
                _check(rtc.nvrtcGetPTX(program, ptx), "nvrtcGetPTX")
            finally:
                rtc.nvrtcDestroyProgram(ct.byref(program))
        self.driver = load(driver_name)
        self.module = ct.c_void_p()
        with torch.cuda.device(stream.device):
            _check(self.driver.cuModuleLoadData(ct.byref(self.module), ptx), "cuModuleLoadData")

    def function(self, name):
        import torch

        handle = ct.c_void_p()
        with torch.cuda.device(self.stream.device):
            _check(self.driver.cuModuleGetFunction(ct.byref(handle), self.module, name.encode()),
                   "cuModuleGetFunction")
        return handle

    def close(self):
        import torch

        if self.module:
            self.stream.synchronize()
            with torch.cuda.device(self.stream.device):
                _check(self.driver.cuModuleUnload(self.module), "cuModuleUnload")
            self.module = ct.c_void_p()


class DNOVS2Cuda(NvrtcModule):
    """Use the existing PyTorch CUDA context and the caller's explicit stream."""

    def __init__(self, stream, toolkit_bin):
        source = Path(__file__).with_suffix(".cu")
        super().__init__(stream, toolkit_bin, source.read_bytes(), source.name)
        try:
            self.after_finish = self.function("dnovs2_after_finish")
        except Exception:
            self.close()
            raise

    def enqueue(self, voltage, eligible, spikes, rule, tick):
        import torch

        if not self.module:
            raise ValueError("DNOVS2 kernel is closed")
        if (not 0 <= rule.index < voltage.numel()
                or any(t.device != self.stream.device or t.ndim != 1 or not t.is_contiguous()
                       or t.shape != voltage.shape or t.dtype != dtype
                       for t, dtype in ((voltage, torch.float64), (eligible, torch.uint8), (spikes, torch.uint8)))):
            raise ValueError("incompatible resident DNOVS2 buffers")
        motion = rule.motion_at(tick)
        values = [ct.c_void_p(t.data_ptr()) for t in (voltage, eligible, spikes)]
        values.append(ct.c_int32(rule.index))
        values.extend(ct.c_double(x) for x in (rule.rest, rule.q, rule.tonic, motion, rule.leak))
        args = (ct.c_void_p * len(values))(*(ct.addressof(x) for x in values))
        with torch.cuda.device(self.stream.device):
            _check(self.driver.cuLaunchKernel(self.after_finish, 1, 1, 1, 1, 1, 1, 0,
                                             ct.c_void_p(self.stream.cuda_stream), args, None), "cuLaunchKernel")

