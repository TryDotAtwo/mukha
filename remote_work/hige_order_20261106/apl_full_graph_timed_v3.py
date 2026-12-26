"""CPU reference with immutable graph/configuration and boundary hash checks.

This is a bounded CPU reference, not a CUDA implementation or physiology.
The previous v2 model and its checkpoint format remain unchanged.
"""
from types import MappingProxyType
import numpy as np

from apl_full_graph_timed_v2 import TimedFullGraphReferenceV2


def _immutable(value):
    source=np.ascontiguousarray(value)
    if source.dtype.hasobject:
        raise ValueError('Object array in configuration')
    # A bytes owner cannot be made writeable through NumPy's flags API.
    return np.frombuffer(source.tobytes(order='C'),dtype=source.dtype).reshape(source.shape)


class TimedFullGraphReferenceV3(TimedFullGraphReferenceV2):
    def __init__(self,cutover,*,sensory_mask,**params):
        super().__init__(cutover,sensory_mask=sensory_mask,**params)
        original_digest=self.config_digest
        b=self.boundary; m=self.cutover.matrix
        m.data=_immutable(m.data); m.indices=_immutable(m.indices); m.indptr=_immutable(m.indptr)
        self.cutover.edge_weights=_immutable(self.cutover.edge_weights)
        for name in ('edge_id','edge_pre','edge_post','edge_count','source_row','source_pre','source_post','row_edge'):
            setattr(b,name,_immutable(getattr(b,name)))
        for forest in b.forests.values():
            forest.parent=_immutable(forest.parent); forest.axial=_immutable(forest.axial); forest.order=tuple(forest.order)
        for projection in b.projected.values():
            for name in ('parent','child','fraction'): setattr(projection,name,_immutable(getattr(projection,name)))
        b.forests=MappingProxyType(dict(b.forests))
        b.projected=MappingProxyType(dict(b.projected))
        b.group_rows=MappingProxyType({key:_immutable(value) for key,value in b.group_rows.items()})
        self.cap=MappingProxyType({key:_immutable(value) for key,value in self.cap.items()})
        self.leak=MappingProxyType({key:_immutable(value) for key,value in self.leak.items()})
        self.ordinary=_immutable(self.ordinary); self.sensory=_immutable(self.sensory)
        if self._signature()!=original_digest:
            raise ValueError('Frozen configuration differs from v2')
        self._sealed_digest=original_digest
        self._attribute_guards=[]; self._array_guards=[]; self._mapping_guards=[]
        def attr(obj,name): self._attribute_guards.append((obj,name,getattr(obj,name)))
        def array(a):
            self._array_guards.append((a,a.shape,a.strides,a.dtype.str,int(a.ctypes.data)))
        def mapping(obj): self._mapping_guards.append((obj,tuple((k,obj[k]) for k in obj)))
        for name in ('cutover','boundary','cap','leak','ordinary','sensory','apl_rest'):
            attr(self,name)
        for name in ('boundary','matrix','edge_weights'): attr(self.cutover,name)
        for name in ('data','indices','indptr'): attr(m,name); array(getattr(m,name))
        array(self.cutover.edge_weights); array(self.ordinary); array(self.sensory)
        for name in ('forests','projected','group_rows','edge_id','edge_pre','edge_post','edge_count',
                     'source_row','source_pre','source_post','row_edge'):
            attr(b,name)
            if isinstance(getattr(b,name),np.ndarray): array(getattr(b,name))
        for collection in (b.forests,b.projected,b.group_rows,self.cap,self.leak): mapping(collection)
        for key,forest in b.forests.items():
            for name in ('parent','axial','order'): attr(forest,name)
            array(forest.parent); array(forest.axial)
            array(self.cap[key]); array(self.leak[key])
        for key,projection in b.projected.items():
            for name in ('parent','child','fraction'):
                attr(projection,name); array(getattr(projection,name))
            array(b.group_rows[key])
        self._small_config=self._small_signature()

    def _small_signature(self):
        b=self.boundary
        return (self.dt,self.tm,self.ts,self.rest,self.threshold,self.reset,self.pa,self.span,self.delay,self.refractory,
                self.a,self.b,self.c,self.graded_factor,self.apl,tuple(sorted(self.apl_rest.items())),
                b.node_count,self.cutover.matrix.shape,
                tuple((k,b.forests[k].n) for k in sorted(b.forests)),
                tuple((k,b.projected[k].n) for k in sorted(b.projected)))

    def _check_configuration(self):
        try:
            if self.config_digest!=self._sealed_digest or self._small_signature()!=self._small_config:
                raise ValueError('Configuration changed')
            for obj,name,expected in self._attribute_guards:
                if getattr(obj,name) is not expected: raise ValueError('Configuration object changed: '+name)
            for obj,items in self._mapping_guards:
                if len(obj)!=len(items) or any(k not in obj or obj[k] is not v for k,v in items):
                    raise ValueError('Configuration mapping changed')
            for a,shape,strides,dtype,address in self._array_guards:
                if a.flags.writeable or a.shape!=shape or a.strides!=strides or a.dtype.str!=dtype or int(a.ctypes.data)!=address:
                    raise ValueError('Configuration buffer changed')
        except (KeyError,TypeError,AttributeError,IndexError,OverflowError) as exc:
            raise ValueError('Configuration changed') from exc

    def _audit_configuration(self):
        self._check_configuration()
        if self._signature()!=self._sealed_digest: raise ValueError('Configuration digest changed')
        self._check_configuration()

    def begin_run(self):
        """Verify all configuration bytes at an explicit run boundary."""
        self._audit_configuration()

    def checkpoint(self):
        self._audit_configuration()
        return super().checkpoint()

    def restore(self,state):
        self._audit_configuration()
        return super().restore(state)
