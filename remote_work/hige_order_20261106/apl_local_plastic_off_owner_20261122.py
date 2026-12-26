"""Small experimental single point-state owner with local plastic edges, APL off.

This diagnostic does not implement the full biological runtime. The caller
owns and must not mutate private device buffers or launch on the bound stream.
"""
import copy
import ctypes as ct
import hashlib
import json
import math

import numpy as np
import torch

from apl_cuda_forest_free_off_20261122 import ForestFreeOffOwner, _device, _file_sha, _reserve, _validate, RESERVE


class BridgeBinding(ct.Structure):
    _fields_ = [('device',ct.c_int32),('n',ct.c_uint32),('groups',ct.c_uint32),('slots',ct.c_uint32),
                ('k',ct.c_uint64),('start_tick',ct.c_uint64),('dt',ct.c_double)] + [
        (name,ct.c_void_p) for name in ('stream','parameters','coefficients','group_ids','pre','teacher',
                                        'spikes','state','ring','failure')] + [
        (name,ct.c_size_t) for name in ('parameter_bytes','coefficient_bytes','group_bytes','pre_bytes',
                                        'teacher_bytes','spike_bytes','state_bytes','ring_bytes','failure_bytes')]


class GatherBinding(ct.Structure):
    _fields_ = [('device',ct.c_int32),('n',ct.c_uint32),('slots',ct.c_uint32),('delay',ct.c_uint32),
                ('k',ct.c_uint64),('start_tick',ct.c_uint64)] + [
        (name,ct.c_void_p) for name in ('stream','rows','weights','release_ring','incoming')] + [
        (name,ct.c_size_t) for name in ('row_bytes','weight_bytes','ring_bytes','incoming_bytes')]


def _conv(rate,decay,h):
    delta,z=rate-decay,(rate-decay)*h
    if abs(z)<1e-8:
        return math.exp(-decay*h)*h*(1-z/2+z*z/6)
    return math.exp(-decay*h)*(-math.expm1(-z))/delta


def _coefficients(groups,h):
    result=[]
    for tx,tc,tm,tr,_,_,_ in groups:
        result.append((math.exp(-h/tx),math.exp(-h/tc),math.exp(-h/tm),math.exp(-h/tr),
                       -math.expm1(-h/tc),_conv(1/tx,1/tm,h),_conv(1/tx+1/tc,1/tm,h)))
    return np.ascontiguousarray(result,dtype=np.float64)


def _selection(row,col,weight,sensory,params,graph_sha,edge_ids,teacher,group_ids,groups):
    row,col,weight,sensory,params=_validate(row,col,weight,sensory,params,graph_sha)
    if len(sensory)>4096 or len(weight)>1_000_000:
        raise ValueError('Diagnostic owner is limited to the small graph')
    ids,teachers,gids,groups=map(np.asarray,(edge_ids,teacher,group_ids,groups))
    if (ids.ndim!=1 or ids.dtype.kind not in 'iu' or len(ids)<1 or len(ids)>len(weight) or
            np.any(ids<0) or np.any(ids>=len(weight)) or np.any(ids[1:]<=ids[:-1])):
        raise ValueError('Local edge IDs must be unique and sorted')
    k,n=len(ids),len(sensory)
    if (teachers.shape!=(k,) or teachers.dtype.kind not in 'iu' or np.any(teachers<0) or np.any(teachers>=n) or
            gids.shape!=(k,) or gids.dtype.kind not in 'iu' or np.any(gids<0) or
            groups.ndim!=2 or groups.shape[1:]!=(7,) or not 1<=len(groups)<=65536 or
            groups.dtype.kind not in 'fiu' or np.any(gids>=len(groups))):
        raise ValueError('Invalid local group or teacher')
    groups=np.ascontiguousarray(groups,dtype=np.float64)
    if (not np.isfinite(groups).all() or np.any(groups[:,:4]<=0) or np.any(groups[:,4]<=0) or
            np.any(groups[:,4]>=1) or np.any(groups[:,5:]<0)):
        raise ValueError('Invalid local parameters')
    h=params['dt']/1000.
    if not math.isfinite(h) or h<=0 or not np.isfinite(groups[:,6]/h).all():
        raise ValueError('Invalid local time step')
    coefficients=_coefficients(groups,h)
    if not np.isfinite(coefficients).all():
        raise ValueError('Nonfinite local coefficients')
    ids=np.ascontiguousarray(ids,dtype=np.int64)
    targets=np.searchsorted(row[1:],ids,side='right')
    if np.any(targets>=n) or np.any(ids<row[targets]) or np.any(ids>=row[targets+1]):
        raise ValueError('Invalid local edge ownership')
    local_rows=np.empty(n+1,np.int32); local_rows[0]=0
    np.cumsum(np.bincount(targets,minlength=n),out=local_rows[1:])
    local_weight=np.ascontiguousarray(weight[ids],dtype=np.float64)
    ordinary=weight.copy(); ordinary[ids]=0.
    pre=np.ascontiguousarray(col[ids],dtype=np.int32)
    teachers=np.ascontiguousarray(teachers,dtype=np.int32)
    gids=np.ascontiguousarray(gids,dtype=np.uint16).view(np.int16)
    return (row,col,weight,sensory,params,ids,local_rows,local_weight,ordinary,pre,teachers,gids,groups,coefficients,h)


def _digest(point_digest,graph_sha,bridge_sha,gather_sha,values):
    h=hashlib.sha256(json.dumps({'schema':'small-local-off-owner-v1','point':point_digest,'graph':graph_sha,
        'bridge':bridge_sha,'gather':gather_sha},sort_keys=True,separators=(',',':')).encode())
    for name,value in values:
        value=np.ascontiguousarray(value)
        h.update(json.dumps([name,value.dtype.str,value.shape],separators=(',',':')).encode())
        h.update(memoryview(value).cast('B'))
    return h.hexdigest()


class LocalPlasticOffOwner:
    def __init__(self,row,col,weight,sensory,params,*,graph_source_sha256,local_edge_ids,teacher,
                 group_ids,groups,timed_library,bridge_library,gather_library):
        values=_selection(row,col,weight,sensory,params,graph_source_sha256,local_edge_ids,teacher,group_ids,groups)
        (row,col,weight,sensory,p,ids,rows,local_weight,ordinary,pre,teacher,gids,groups,coefficients,h)=values
        self._point=ForestFreeOffOwner(row,col,ordinary,sensory,p,graph_source_sha256=graph_source_sha256,
                                       timed_library=timed_library)
        self._bridge_handle,self._gather_handle=ct.c_void_p(),ct.c_void_p()
        self._closed=False
        try:
            self.n,self.k,self.slots,self.delay=len(sensory),len(ids),p['delay']+1,p['delay']
            self._groups,self._dt=len(groups),h
            self.config_digest=_digest(self._point.config_digest,graph_source_sha256,_file_sha(bridge_library),
                _file_sha(gather_library),[('original_weight',weight),('local_edge_ids',ids),('local_rows',rows),
                 ('local_weight',local_weight),('pre',pre),('teacher',teacher),('group_ids',gids),
                 ('groups',groups),('coefficients',coefficients)])
            self.edge_accounting={'original_edges':len(weight),'local_edges':len(ids),
                                  'ordinary_edges':len(weight)-len(ids),'partition_complete':True}
            bytes_needed=(groups.nbytes+coefficients.nbytes+gids.nbytes+pre.nbytes+teacher.nbytes+rows.nbytes+
                          local_weight.nbytes+self.k*40+self.slots*self.k*8+4+RESERVE)
            _reserve(int(bytes_needed),'local owner configuration')
            state=np.zeros((self.k,5)); state[:,3]=1.
            host={'parameters':groups,'coefficients':coefficients,'group_ids':gids,'pre':pre,'teacher':teacher,
                  'state':state,'ring':np.zeros((self.slots,self.k)),'failure':np.zeros(1,np.int32),
                  'rows':rows,'weights':local_weight}
            self._local={name:_device(value) for name,value in host.items()}
            self._layout={name:(x.data_ptr(),tuple(x.shape),x.dtype,x.device) for name,x in self._local.items()}
            self._bridge=ct.CDLL(str(bridge_library)); self._gather=ct.CDLL(str(gather_library))
            for lib,prefix,binding in ((self._bridge,'apl_local_bridge',BridgeBinding),
                                       (self._gather,'apl_local_gather',GatherBinding)):
                create=getattr(lib,prefix+'_create'); create.argtypes=[ct.POINTER(binding),ct.POINTER(ct.c_void_p),ct.c_void_p,ct.c_size_t]
                create.restype=ct.c_int
                destroy=getattr(lib,prefix+'_destroy'); destroy.argtypes=[ct.c_void_p]
            self._bridge.apl_local_bridge_enqueue.argtypes=[ct.c_void_p,ct.c_uint64,ct.c_int,ct.c_void_p,ct.c_size_t]
            self._bridge.apl_local_bridge_enqueue.restype=ct.c_int
            self._gather.apl_local_gather_enqueue.argtypes=[ct.c_void_p,ct.c_uint64,ct.c_void_p,ct.c_size_t]
            self._gather.apl_local_gather_enqueue.restype=ct.c_int
            torch.cuda.synchronize()
            self._bind(0)
            self._safe=self.checkpoint()
        except Exception:
            self.close()
            raise

    def _bind(self,tick):
        q=self._local; point=self._point; stream=point._stream.cuda_stream
        b=BridgeBinding(device=point._owner_device,n=self.n,groups=self._groups,slots=self.slots,k=self.k,
                        start_tick=tick,dt=self._dt,stream=stream)
        for name in ('parameters','coefficients','group_ids','pre','teacher','state','ring','failure'):
            setattr(b,name,q[name].data_ptr())
        b.spikes=point._buffers['spikes'].data_ptr()
        for attr,name in (('parameter_bytes','parameters'),('coefficient_bytes','coefficients'),('group_bytes','group_ids'),
                          ('pre_bytes','pre'),('teacher_bytes','teacher'),('state_bytes','state'),('ring_bytes','ring'),
                          ('failure_bytes','failure')):
            setattr(b,attr,q[name].numel()*q[name].element_size())
        b.spike_bytes=point._buffers['spikes'].numel()
        g=GatherBinding(device=point._owner_device,n=self.n,slots=self.slots,delay=self.delay,k=self.k,start_tick=tick,
                        stream=stream,rows=q['rows'].data_ptr(),weights=q['weights'].data_ptr(),
                        release_ring=q['ring'].data_ptr(),incoming=point._buffers['graph'].data_ptr(),
                        row_bytes=q['rows'].numel()*q['rows'].element_size(),
                        weight_bytes=q['weights'].numel()*q['weights'].element_size(),
                        ring_bytes=q['ring'].numel()*q['ring'].element_size(),
                        incoming_bytes=point._buffers['graph'].numel()*point._buffers['graph'].element_size())
        error=ct.create_string_buffer(1024)
        if self._bridge.apl_local_bridge_create(ct.byref(b),ct.byref(self._bridge_handle),error,len(error)):
            raise RuntimeError('bridge bind: '+error.value.decode())
        if self._gather.apl_local_gather_create(ct.byref(g),ct.byref(self._gather_handle),error,len(error)):
            self._bridge.apl_local_bridge_destroy(self._bridge_handle); self._bridge_handle=ct.c_void_p()
            raise RuntimeError('gather bind: '+error.value.decode())

    def _guard(self):
        if self._closed: raise RuntimeError('Local owner is closed')
        self._point._guard()
        if set(self._local)!=set(self._layout): raise RuntimeError('Local buffers changed')
        for name,value in self._local.items():
            if (value.data_ptr(),tuple(value.shape),value.dtype,value.device)!=self._layout[name]:
                raise RuntimeError('Local buffer changed: '+name)

    def __enter__(self): return self
    def __exit__(self,*_): self.close(); return False

    def advance(self,point_inputs,induction):
        self._guard()
        inputs=np.asarray(point_inputs)
        if (type(induction) is not int or induction not in (0,1) or inputs.dtype!=np.float64 or inputs.ndim!=2 or
                not 1<=len(inputs)<=4096 or inputs.shape[1]!=self.n or not np.isfinite(inputs).all() or
                self._point.tick > (1<<63)-self.slots-self._point.refractory-len(inputs)-1):
            raise ValueError('Invalid small local input or induction')
        amount=int(len(inputs)*(self.n*(41+self.slots)+self.k*(40+self.slots*8))+RESERVE)
        _reserve(amount,'local diagnostic window')
        drive,zero=_device(inputs),_device(np.zeros(1))
        trace={name:torch.empty((len(inputs),self.n),dtype=dtype,device='cuda') for name,dtype in (
            ('point_voltage',torch.float64),('point_synapse',torch.float64),('spikes',torch.uint8),
            ('ready_at',torch.int64),('graph',torch.float64))}
        trace['point_ring']=torch.empty((len(inputs),self.slots,self.n),dtype=torch.uint8,device='cuda')
        trace['local_state']=torch.empty((len(inputs),self.k,5),dtype=torch.float64,device='cuda')
        trace['release_ring']=torch.empty((len(inputs),self.slots,self.k),dtype=torch.float64,device='cuda')
        torch.cuda.synchronize()
        p,q=self._point,self._local
        try:
            with torch.cuda.stream(p._stream):
                q['failure'].zero_()
                for offset in range(len(inputs)):
                    tick=p.tick+offset
                    p._launch('prepare',tick,zero)
                    error=ct.create_string_buffer(1024)
                    if self._bridge.apl_local_bridge_enqueue(self._bridge_handle,tick,induction,error,len(error)):
                        raise RuntimeError('bridge: '+error.value.decode())
                    p._buffers['graph'].zero_()
                    if self._gather.apl_local_gather_enqueue(self._gather_handle,tick,error,len(error)):
                        raise RuntimeError('gather: '+error.value.decode())
                    p._launch('finish',tick,drive[offset])
                    for name,value in (('point_voltage',p._buffers['point_v']),('point_synapse',p._buffers['point_g']),
                        ('spikes',p._buffers['spikes']),('ready_at',p._buffers['ready']),('graph',p._buffers['graph']),
                        ('point_ring',p._buffers['point_ring']),('local_state',q['state']),('release_ring',q['ring'])):
                        trace[name][offset].copy_(value)
            p._stream.synchronize()
            if int(q['failure'].cpu().numpy()[0])!=0: raise RuntimeError('local device failure')
            result={name:value.cpu().numpy().copy() for name,value in trace.items()}
            if any(x.dtype.kind=='f' and not np.isfinite(x).all() for x in result.values()):
                raise RuntimeError('nonfinite local result')
            p.tick+=len(inputs)
            self._safe=self.checkpoint()
            return result
        except Exception:
            p._poisoned=True
            raise

    def checkpoint(self):
        self._guard()
        return {'version':1,'mode':'local_off','config_digest':self.config_digest,'point':self._point.checkpoint(),
                'local_state':self._local['state'].cpu().numpy().copy(),
                'release_ring':self._local['ring'].cpu().numpy().copy()}

    def last_confirmed_checkpoint(self):
        return copy.deepcopy(self._safe)

    def restore(self,snapshot):
        self._guard()
        if (type(snapshot) is not dict or set(snapshot)!={'version','mode','config_digest','point','local_state','release_ring'} or
                type(snapshot['version']) is not int or snapshot['version']!=1 or snapshot['mode']!='local_off' or
                snapshot['config_digest']!=self.config_digest):
            raise ValueError('Invalid local snapshot identity')
        state,ring=np.asarray(snapshot['local_state']),np.asarray(snapshot['release_ring'])
        if (state.dtype!=np.float64 or state.shape!=(self.k,5) or ring.dtype!=np.float64 or
                ring.shape!=(self.slots,self.k) or not np.isfinite(state).all() or not np.isfinite(ring).all() or
                np.any(state<0) or np.any(state[:,3]>1) or np.any(ring<0) or np.any(ring>1)):
            raise ValueError('Invalid local snapshot state')
        state,ring=state.copy(),ring.copy()
        # The point owner's restore validates the whole point snapshot before mutation.
        self._point.restore(snapshot['point'])
        try:
            self._local['state'].copy_(_device(state)); self._local['ring'].copy_(_device(ring))
            self._local['failure'].zero_(); torch.cuda.synchronize()
            self._bridge.apl_local_bridge_destroy(self._bridge_handle); self._bridge_handle=ct.c_void_p()
            self._gather.apl_local_gather_destroy(self._gather_handle); self._gather_handle=ct.c_void_p()
            self._bind(self._point.tick)
            self._safe=self.checkpoint()
        except Exception:
            self._point._poisoned=True
            raise

    def close(self):
        if not self._closed:
            if self._bridge_handle.value:
                self._bridge.apl_local_bridge_destroy(self._bridge_handle); self._bridge_handle=ct.c_void_p()
            if self._gather_handle.value:
                self._gather.apl_local_gather_destroy(self._gather_handle); self._gather_handle=ct.c_void_p()
            self._point.close(); self._closed=True
