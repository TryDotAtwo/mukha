"""Small unchecked APL-on diagnostic for uniformly weighted partial pairs.

This distinct version cannot produce a checked full-graph or biological verdict.
The caller authenticates the graph and must not mutate private buffers.
"""
import ctypes as ct

import numpy as np
import torch

from apl_full_graph_cutover import FullGraphCutover
from apl_cuda_scaled_timed_20261122 import ScaledTimedCuda, _device
from apl_cuda_forest_free_off_20261122 import _file_sha, _reserve, RESERVE
from apl_local_plastic_off_owner_20261122 import BridgeBinding, GatherBinding
from apl_local_selection_v2_20261122 import selection_small, selection_full
from apl_local_plastic_on_owner_20261122 import LocalPlasticOnDiagnostic, _on_digest
from apl_partial_edge_partition_20261122 import partition


class LocalPartialOnDiagnostic(LocalPlasticOnDiagnostic):
    """One point owner; aggregate ordinary and local weights share selected pairs."""
    _selection = staticmethod(selection_small)
    def __init__(self,row,col,counts,weight,boundary,params,sensory,*,graph_source_sha256,
                 local_edge_ids,selected_contacts,contact_unit,teacher,group_ids,groups,route_library,
                 forest_library,timed_library,bridge_library,gather_library):
        full=FullGraphCutover(row,col,counts,weight,boundary)
        pp={'dt':params['dt_ms'],'rest':params['rest_mv'],'reset':params['reset_mv'],
            'threshold':params['threshold_mv'],'membrane':params['tau_m_ms'],'synapse':params['tau_s_ms'],
            'refractory':params['refractory_ticks'],'delay':params['delay_ticks']}
        values=self._selection(row,col,weight,sensory,pp,graph_source_sha256,local_edge_ids,teacher,group_ids,groups)
        (row,col,weight,sensory,p,ids,rows,_whole_weight,_zeroed,pre,teacher,
         gids,groups,coefficients,h)=values
        apl=np.asarray(sorted(full.boundary.forests),dtype=np.int64)
        parts=partition(row,col,weight,counts,ids,selected_contacts,teacher,apl,contact_unit)
        if (np.intersect1d(ids,full.boundary.edge_id).size or not np.array_equal(parts['pre'],pre) or
                not np.array_equal(parts['teacher'],teacher)):
            raise ValueError('invalid local/APL ownership')
        local_weight=parts['local_weight'];ordinary=parts['ordinary_weight']
        cutover=FullGraphCutover(row,col,counts,ordinary,full.boundary)
        self._bridge_handle,self._gather_handle=ct.c_void_p(),ct.c_void_p()
        self._closed=False
        self._point=ScaledTimedCuda(cutover,params,sensory,route_library=route_library,
                                    forest_library=forest_library,timed_library=timed_library)
        try:
            self.n,self.k,self.slots,self.delay=len(sensory),len(ids),p['delay']+1,p['delay']
            self._groups,self._dt=len(groups),h
            libraries={name:_file_sha(path) for name,path in (
                ('route',route_library),('forest',forest_library),('timed',timed_library),
                ('bridge',bridge_library),('gather',gather_library))}
            self.config_digest=_on_digest(self._point._reference.config_digest,graph_source_sha256,libraries,
                [('original_weight',weight),('counts',counts),('local_edge_ids',ids),
                 ('selected_contacts',parts['selected_contacts']),('contact_unit',np.array([contact_unit],np.float64)),
                 ('local_rows',rows),('local_weight',local_weight),('pre',pre),('teacher',teacher),
                 ('group_ids',gids),('groups',groups),('coefficients',coefficients)])
            complete=parts['selected_contacts']==parts['total_contacts']
            self.edge_accounting={'original_pairs':len(weight),'apl_pairs':len(full.boundary.edge_id),
                                  'selected_pairs':len(ids),'partial_pairs':int(np.count_nonzero(~complete)),
                                  'full_pairs':int(np.count_nonzero(complete)),
                                  'selected_contacts':int(parts['selected_contacts'].sum()),
                                  'aggregate_partition_complete':True}
            amount=(groups.nbytes+coefficients.nbytes+gids.nbytes+pre.nbytes+teacher.nbytes+rows.nbytes+
                    local_weight.nbytes+self.k*40+self.slots*self.k*8+4+RESERVE)
            _reserve(int(amount),'small partial-local APL-on configuration')
            state=np.zeros((self.k,5));state[:,3]=1.
            host={'parameters':groups,'coefficients':coefficients,'group_ids':gids,'pre':pre,
                  'teacher':teacher,'state':state,'ring':np.zeros((self.slots,self.k)),
                  'failure':np.zeros(1,np.int32),'rows':rows,'weights':local_weight}
            self._local={name:_device(value) for name,value in host.items()}
            self._layout={name:(x.data_ptr(),tuple(x.shape),x.dtype,x.device) for name,x in self._local.items()}
            self._bridge,self._gather=ct.CDLL(str(bridge_library)),ct.CDLL(str(gather_library))
            for lib,prefix,binding in ((self._bridge,'apl_local_bridge',BridgeBinding),
                                       (self._gather,'apl_local_gather',GatherBinding)):
                create=getattr(lib,prefix+'_create')
                create.argtypes=[ct.POINTER(binding),ct.POINTER(ct.c_void_p),ct.c_void_p,ct.c_size_t]
                create.restype=ct.c_int
                destroy=getattr(lib,prefix+'_destroy');destroy.argtypes=[ct.c_void_p]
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


class LocalPartialOnFullDiagnostic(LocalPartialOnDiagnostic):
    """Unattested engine restricted to the pinned full-graph geometry."""
    _selection = staticmethod(selection_full)
