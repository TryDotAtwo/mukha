"""Device-resident, one-status-per-tick diagnostic comparator.

The caller retains all arrays and uses the same explicitly created stream as
the measured work. This is an engineering diagnostic, not a biology model.
"""
import ctypes

import torch

from apl_cuda_first_mismatch_oracle_20261122 import decode


class FirstMismatchCuda:
    def __init__(self, library, stream):
        if not isinstance(stream, torch.cuda.Stream):
            raise ValueError('An explicit torch CUDA stream is required')
        self.device=torch.cuda.current_device()
        if stream.device.index!=self.device:
            raise ValueError('Stream device differs')
        self.stream=stream
        self.lib=ctypes.CDLL(str(library))
        self.fn=self.lib.apl_compare_first
        self.fn.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,
                          ctypes.c_void_p,ctypes.c_size_t,ctypes.c_uint64,ctypes.c_int64,
                          ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,
                          ctypes.POINTER(ctypes.c_char),ctypes.c_size_t]
        self.fn.restype=ctypes.c_int
        self.status=torch.empty((1,),dtype=torch.int64,device='cuda')
        self.host_status=torch.empty((1,),dtype=torch.int64,pin_memory=True)
        with torch.cuda.stream(self.stream):self.status.fill_(-1)
        self.active_tick=None
        self.last_tick=None
        self.fields=set()
        self.keepalive=[]
        self.stopped=False

    def enqueue(self,tick,field,kind,actual,reference):
        if self.stopped:raise RuntimeError('Stopped at first mismatch')
        if type(tick) is not int or type(field) is not int:
            raise ValueError('Invalid comparison coordinate')
        if self.active_tick is None:
            if self.last_tick is not None and tick!=self.last_tick+1:
                raise ValueError('Ticks must be consecutive')
        elif tick!=self.active_tick:
            raise ValueError('Finish the current tick first')
        if field in self.fields:raise ValueError('Duplicate field within tick')
        kinds={'f64':(0,torch.float64),'u8':(1,torch.uint8),'i64':(2,torch.int64)}
        if kind not in kinds:raise ValueError('Unknown element kind')
        number,dtype=kinds[kind]
        if any(not isinstance(x,torch.Tensor) or not x.is_cuda or x.device.index!=self.device or
               x.dtype!=dtype or not x.is_contiguous() or x.numel()==0 for x in (actual,reference)):
            raise ValueError('Invalid device field')
        if actual.shape!=reference.shape:raise ValueError('Mismatched field shapes')
        error=ctypes.create_string_buffer(4096)
        rc=self.fn(actual.data_ptr(),actual.numel()*actual.element_size(),
                   reference.data_ptr(),reference.numel()*reference.element_size(),
                   self.status.data_ptr(),8,actual.numel(),tick,field,number,self.device,
                   self.stream.cuda_stream,error,len(error))
        if rc:raise ValueError(error.value.decode(errors='replace') or 'Comparator rejected field')
        self.active_tick=tick
        self.fields.add(field)
        self.keepalive.extend((actual,reference))

    def finish_tick(self):
        if self.stopped or self.active_tick is None:raise RuntimeError('No active tick')
        with torch.cuda.stream(self.stream):
            self.host_status.copy_(self.status,non_blocking=True)
        self.stream.synchronize()
        value=int(self.host_status.item())
        tick=self.active_tick
        self.active_tick=None
        self.last_tick=tick
        self.fields.clear()
        self.keepalive.clear()
        if value==-1:return None
        result=decode(value)
        if result[0]!=tick:raise RuntimeError('Unexpected mismatch tick')
        self.stopped=True
        return result
