"""Direct radiance of the registered visual columns in a head-fixed anatomical cloud.

The eye of origin and axis of a *column* are registered. The six physical
outer rhabdomeres in neural superposition are not individually identified.
"""
from hashlib import sha256
import numpy as np
from .flight_vision import _RGB_COEFFICIENTS,_receptors,FlightVision
from .lens_positions import BLOB,lens_centres


class ColumnCamera:
    ray_profile='mcns'
    def __init__(self,vision,receptors,lenses,centre):
        if vision.ray_profile!='mcns' or vision.aperture_deg is None:
            raise ValueError('expected registered angular acceptance')
        self.body_ids=vision.body_ids
        self.indices=vision.indices
        self._valid=vision.registered_mask()
        h,w,_=vision.image_shape
        az,el=np.meshgrid(((np.arange(w)+.5)/w-.5)*2*np.pi,(.5-(np.arange(h)+.5)/h)*np.pi)
        self.directions=np.stack([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)],axis=-1).reshape(-1,3)
        self.groups=[]
        for mask,sampler in zip(vision._masks,vision._samplers,strict=True):
            idx=np.flatnonzero(mask)
            keys=[tuple(receptors[i][2:]) for i in idx]
            if any(k not in lenses for k in keys):raise ValueError('unassigned aperture')
            points=np.stack([lenses[k]-centre for k in keys])
            _,representative=np.unique(sampler.column,return_index=True)
            offsets=points[representative]
            if not np.array_equal(points,offsets[sampler.column]):
                raise ValueError('an optical column has multiple origins')
            # Each omitted weight is at most epsilon/N. With N samples bounded
            # in [0,1] this discards at most one epsilon of absolute radiance.
            q=sampler.weights.copy()
            q.data[q.data<=np.finfo(q.dtype).eps/q.shape[1]]=0.
            q.eliminate_zeros()
            if (np.diff(q.indptr)==0).any():raise ValueError('empty angular response')
            index=np.repeat(np.arange(q.shape[0]),np.diff(q.indptr))
            self.groups.append((idx,sampler.column,offsets,index,q))
        self.identity=sha256(repr(('microCT-translation-v1',BLOB,'ucl_rot',vision.identity,
                                   'two-eye-midpoint','linear-rgb')).encode()).hexdigest()
        self.preview=vision

    @classmethod
    def from_files(cls,root,*,aperture_deg,shape=(96,192,3),assets=None):
        status,ids=root/'status.csv',root/'body_ids.npy'
        vision=FlightVision.from_files(status,ids,image_shape=shape,ray_profile='mcns',aperture_deg=aperture_deg)
        source=assets if assets is not None else lens_centres(axis_field='ucl_rot')
        lenses,stats=source
        centre=np.mean([stats[s]['centroid_mm'] for s in ('L','R')],axis=0)
        return cls(vision,_receptors(status,ids),lenses,centre)

    def registered_mask(self):
        return self._valid.copy()

    def capture(self,optics,poses,craft,rotation,target,*,collapse=False):
        # Translation alone. Preserve measured mm, eye separation and axes.
        midpoint=np.mean([p.position_mm for p in poses],axis=0)
        rgb=np.zeros((len(self.indices),3))
        for pose,(idx,lookup,offset,index,q) in zip(poses,self.groups,strict=True):
            r=np.asarray(pose.rotation)
            if collapse:
                origins=np.broadcast_to(pose.position_mm,(len(index),3))
            else:
                origins=(midpoint+offset@r.T)[index]
            rays=self.directions[q.indices]@r.T
            samples=optics.facet_samples(craft,rotation,target,origins,rays)
            value=np.add.reduceat(q.data[:,None]*samples,q.indptr[:-1],axis=0)
            value/=np.add.reduceat(q.data,q.indptr[:-1])[:,None]
            rgb[idx]=value[lookup]
        rgb.flags.writeable=False
        return rgb

    def sample_relative(self,eyes):
        rgb=getattr(eyes,'facet_rgb',None)
        if (getattr(eyes,'facet_id',None)!=self.identity or not isinstance(rgb,np.ndarray)
                or rgb.shape!=(len(self.indices),3) or rgb.dtype!=np.float64
                or not np.isfinite(rgb).all() or rgb.min()<0 or rgb.max()>1 or rgb[~self._valid].any()):
            raise ValueError('mismatched or invalid registered column image')
        return np.clip(rgb@_RGB_COEFFICIENTS,0.,1.)
