"""Capacity-checked fixed-mode candidate; no full-graph claim yet."""
import hashlib

import numpy as np
import torch

from apl_cuda_scaled_timed_20261122 import ScaledTimedCuda, _device


class ScaledModeOwner(ScaledTimedCuda):
    """Choose on/off once; the two checkpoint formats are incompatible."""

    def __init__(self,cutover,params,sensory_mask,*,mode,route_library,forest_library,timed_library):
        if mode not in ('on','off'):
            raise ValueError('Expected fixed mode on or off')
        self._mode=self._sealed_mode=mode
        super().__init__(cutover,params,sensory_mask,route_library=route_library,
                         forest_library=forest_library,timed_library=timed_library)
        if mode=='off':
            try:
                matrix=self._reference.cutover.matrix
                full=np.array(matrix.data,dtype=np.float64,copy=True)
                boundary=self._reference.cutover.boundary
                full[boundary.edge_id]=self._reference.cutover.edge_weights
                digest=hashlib.sha256(b'apl-bounded-owner-off-v1\0'+bytes.fromhex(self._reference.config_digest))
                for array in (matrix.indptr,matrix.indices,full):
                    value=np.ascontiguousarray(array)
                    digest.update(value.dtype.str.encode('ascii'))
                    digest.update(str(value.shape).encode('ascii'))
                    digest.update(memoryview(value).cast('B'))
                self._off_digest=digest.hexdigest()
                self._router.close();self._router=None
                self._forest.close();self._forest=None
                self._buffers['ordinary'].fill_(1)
                self._buffers['csr_weight'].copy_(_device(full))
                torch.cuda.synchronize()
            except Exception:
                self._poisoned=True
                self.close()
                raise

    @property
    def mode(self):
        return self._mode

    def _guard(self):
        if self._mode!=self._sealed_mode:
            raise RuntimeError('Mode cannot be changed during owner lifetime')
        super()._guard()

    def advance(self,point_inputs,forest_inputs):
        self._guard()
        if self._mode=='on':
            return super().advance(point_inputs,forest_inputs)
        points=np.ascontiguousarray(point_inputs,dtype=np.float64)
        forests=np.ascontiguousarray(forest_inputs,dtype=np.float64)
        if (points.ndim!=2 or not 1<=len(points)<=10000 or points.shape[1]!=self.n or
                forests.shape!=(len(points),self.f) or not np.isfinite(points).all() or
                not np.isfinite(forests).all() or np.any(forests!=0.)):
            raise ValueError('Invalid disabled input series')
        self._ensure_advance_capacity(len(points),'off')
        self._reference.begin_run()
        pd,fd=_device(points),_device(forests)
        trace={name:torch.empty((len(points),self.n),dtype=dtype,device='cuda') for name,dtype in (
            ('arrived_point',torch.float64),('spikes',torch.uint8),('point_voltage',torch.float64),
            ('point_synapse',torch.float64),('ready_at',torch.int64))}
        trace['point_ring']=torch.empty((len(points),self.slots,self.n),dtype=torch.uint8,device='cuda')
        torch.cuda.synchronize()
        q=self._buffers
        try:
            with torch.cuda.stream(self._stream):
                for k in range(len(points)):
                    tick=self.tick+k
                    self._launch('prepare',tick,fd[k])
                    q['graph'].zero_()
                    self._launch('finish',tick,pd[k])
                    for name,value in (('arrived_point',q['arrived_point']),('spikes',q['spikes']),
                                       ('point_voltage',q['point_v']),('point_synapse',q['point_g']),
                                       ('ready_at',q['ready']),('point_ring',q['point_ring'])):
                        trace[name][k].copy_(value)
            self._stream.synchronize()
            result={name:value.cpu().numpy().copy() for name,value in trace.items()}
            if any(x.dtype.kind=='f' and not np.isfinite(x).all() for x in result.values()):
                raise RuntimeError('Nonfinite point result')
            self.tick+=len(points)
            return result
        except Exception:
            self._poisoned=True
            raise

    def checkpoint(self):
        self._guard()
        if self._mode=='on':
            return {'mode':'on','base':super().checkpoint()}
        self._reference.begin_run()
        q=self._buffers
        return {'version':1,'mode':'off','config_digest':self._off_digest,'tick':self.tick,
                'point_voltage':q['point_v'].cpu().numpy().copy(),
                'point_synapse':q['point_g'].cpu().numpy().copy(),
                'ready_at':q['ready'].cpu().numpy().copy(),
                'point_ring':q['point_ring'].cpu().numpy().astype(bool,copy=True)}

    def restore(self,state):
        self._guard()
        if self._mode=='on':
            if not isinstance(state,dict) or set(state)!={'mode','base'} or state['mode']!='on':
                raise ValueError('Incompatible enabled snapshot')
            super().restore(state['base'])
            return
        self._reference.begin_run()
        keys={'version','mode','config_digest','tick','point_voltage','point_synapse','ready_at','point_ring'}
        if (not isinstance(state,dict) or set(state)!=keys or type(state['version']) is not int or state['version']!=1 or
                state['mode']!='off' or state['config_digest']!=self._off_digest or type(state['tick']) is not int or
                not 0<=state['tick']<np.iinfo(np.int64).max-self._reference.refractory-self.slots-10001):
            raise ValueError('Incompatible disabled snapshot')
        def get(key,dtype,shape):
            a=np.asarray(state[key])
            if a.dtype!=np.dtype(dtype) or a.shape!=shape or (a.dtype.kind=='f' and not np.isfinite(a).all()):
                raise ValueError('Invalid disabled snapshot: '+key)
            return a.copy()
        clean={'point_v':get('point_voltage','float64',(self.n,)),
               'point_g':get('point_synapse','float64',(self.n,)),
               'ready':get('ready_at','int64',(self.n,)),
               'point_ring':get('point_ring','bool',(self.slots,self.n)).astype(np.uint8)}
        if np.any(clean['ready']<0):
            raise ValueError('Invalid refractory state')
        try:
            for name,value in clean.items():
                self._buffers[name].copy_(_device(value))
            torch.cuda.synchronize()
            self.tick=state['tick']
        except Exception:
            self._poisoned=True
            raise
