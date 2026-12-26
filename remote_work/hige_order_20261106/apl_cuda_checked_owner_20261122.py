"""Checked enabled APL candidate; synthetic gate precedes any full-graph use."""
import math

import numpy as np
import torch

from apl_cuda_first_mismatch_20261122 import FirstMismatchCuda
from apl_cuda_scaled_mode_owner_20261122 import ScaledModeOwner
from apl_cuda_scaled_timed_20261122 import _component_call, _device, _reserve_device


FIELDS=('arrived_point_source','arrived_point','arrived_local','emitted_local','forest_input','membrane','graph',
        'spikes','point_voltage','point_synapse','ready_at','apl_voltage','apl_synapse')


class FirstMismatchError(RuntimeError):
    def __init__(self,tick,field,index,actual,expected):
        self.details={'tick':tick,'field':field,'index':index,'actual':actual,'expected':expected}
        super().__init__('First mismatch: '+repr(self.details))


def scalar(tensor,index):
    value=tensor.reshape(-1)[index].item()
    if isinstance(value,float) and not math.isfinite(value):return repr(value)
    return value


class CheckedOnOwner(ScaledModeOwner):
    def __init__(self,cutover,params,sensory_mask,*,route_library,forest_library,timed_library,comparator_library):
        super().__init__(cutover,params,sensory_mask,mode='on',route_library=route_library,
                         forest_library=forest_library,timed_library=timed_library)
        self._comparator_library=str(comparator_library)
        try:self._comparison=FirstMismatchCuda(self._comparator_library,self._stream)
        except Exception:
            self._poisoned=True
            self.close()
            raise

    def restore(self,state):
        super().restore(state)
        # A restore is an explicit boundary. Earlier tick-order state must not
        # survive into the newly restored trajectory.
        try:self._comparison=FirstMismatchCuda(self._comparator_library,self._stream)
        except Exception:
            self._poisoned=True
            raise

    def advance_checked(self,point_inputs,forest_inputs,expected):
        self._guard()
        points=np.asarray(point_inputs)
        forests=np.asarray(forest_inputs)
        if (points.dtype!=np.float64 or forests.dtype!=np.float64 or points.ndim!=2 or
                not 1<=len(points)<=10000 or points.shape[1]!=self.n or
                forests.shape!=(len(points),self.f) or not np.isfinite(points).all() or
                not np.isfinite(forests).all() or np.any(points[:,list(self.apl)]!=0.)):
            raise ValueError('Invalid input schedule')
        types={'arrived_point':(self.n,np.float64),'arrived_local':(self.l,np.float64),
               'emitted_local':(self.l,np.float64),'forest_input':(self.f,np.float64),
               'membrane':(self.f,np.float64),'graph':(self.n,np.float64),'spikes':(self.n,np.uint8),
               'point_voltage':(self.n,np.float64),'point_synapse':(self.n,np.float64),
               'ready_at':(self.n,np.int64),'apl_voltage':(self.f,np.float64),'apl_synapse':(self.f,np.float64)}
        if not isinstance(expected,dict) or set(expected)!=set(types):raise ValueError('Invalid reference fields')
        arrays={}
        for name,(size,dtype) in types.items():
            value=np.asarray(expected[name])
            if (value.shape!=(len(points),size) or value.dtype!=dtype or
                    (value.dtype.kind=='f' and not np.isfinite(value).all())):
                raise ValueError('Invalid reference '+name)
            arrays[name]=np.ascontiguousarray(value)
        if np.any((arrays['arrived_point']!=0.) & (arrays['arrived_point']!=1.)):
            raise ValueError('Point arrivals must be binary')
        if np.any((arrays['spikes']!=0) & (arrays['spikes']!=1)):
            raise ValueError('Point spikes must be binary')
        arrays['arrived_point_source']=arrays['arrived_point'].astype(np.uint8)
        points=np.ascontiguousarray(points);forests=np.ascontiguousarray(forests)
        total=sum(value.nbytes for value in arrays.values())+points.nbytes+forests.nbytes
        _reserve_device(int(total)+256*1024*1024,'checked reference and schedules')
        self._reference.begin_run()
        try:
            pd,fd=_device(points),_device(forests)
            ref={name:_device(value) for name,value in arrays.items()}
            torch.cuda.synchronize()  # all inputs become visible at the explicit run boundary
            q=self._buffers
            start=self.tick
            for k in range(len(points)):
                tick=start+k
                if tick!=self.tick:raise RuntimeError('Owner tick changed during series')
                current={}
                def check(name,value,kind):
                    current[name]=(value,ref[name][k])
                    self._comparison.enqueue(tick,FIELDS.index(name),kind,*current[name])
                with torch.cuda.stream(self._stream):
                    self._launch('prepare',tick,fd[k])
                    old=(tick+self.slots-self._reference.delay)%self.slots
                    check('arrived_point_source',q['point_ring'][old],'u8')
                    check('arrived_point',q['arrived_point'],'f64')
                    check('arrived_local',q['arrived_local'],'f64')
                    check('emitted_local',q['local_ring'][tick%self.slots],'f64')
                    check('forest_input',q['forest_input'],'f64')
                    # No host transfer, synchronization or compare launch between these calls.
                    _component_call(self._router,'apl_route_enqueue_device')
                    _component_call(self._forest,'apl_forest_enqueue_device')
                    check('membrane',q['membrane'],'f64')
                    self._launch('finish',tick,pd[k])
                    for name,source,kind in (('graph','graph','f64'),('spikes','spikes','u8'),
                         ('point_voltage','point_v','f64'),('point_synapse','point_g','f64'),
                         ('ready_at','ready','i64'),('apl_voltage','apl_v','f64'),('apl_synapse','apl_g','f64')):
                        check(name,q[source],kind)
                bad=self._comparison.finish_tick()  # only the 8-byte diagnostic status crosses to host
                if bad is not None:
                    _,field,index=bad;name=FIELDS[field]
                    actual,reference=current[name]
                    details=(scalar(actual,index),scalar(reference,index))
                    self._poisoned=True
                    raise FirstMismatchError(tick,name,index,*details)
                self.tick+=1  # publish only after the whole tick passed
            self._reference.begin_run()
            return {'start_tick':start,'end_tick':self.tick,'ticks_passed':len(points),
                    'fields_checked':len(FIELDS)}
        except Exception:
            self._poisoned=True
            raise
