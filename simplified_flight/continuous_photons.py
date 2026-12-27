"""Molecular absorptions from a continuous angular acceptance field.

Uniform-white Poisson arrivals carry independent marks for angle, sub-tick
time, microvillus and thinning. No raster or interpolation in the light path.
"""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from reference.grouped_vistrans import DT
from .column_rays import read_map
from .flight_vision import _RGB_COEFFICIENTS, _receptors
from .lens_positions import BLOB


@dataclass(frozen=True)
class PhotonTick:
    tick: int
    # (sorted cell index, time-ordered (sub-tick offset, microvillus) marks)
    events: tuple


@dataclass(frozen=True)
class Packet:
    identity: str
    start: int
    rows: tuple

    def window(self,tick,ticks):
        i=tick-self.start
        if i<0 or ticks<1 or i+ticks>len(self.rows):
            raise ValueError('photon window outside the current exposure')
        return self.rows[i:i+ticks]


def polar_angle(rng,n,a):
    # Rayleigh proposal 2*a*t*exp(-a*t*t) and rejection sin(t)/t produce
    # exp(-a*t*t) per unit solid angle. Only the direction is resampled.
    theta=np.empty(n)
    pending=np.arange(n)
    while len(pending):
        t=np.sqrt(rng.exponential(size=len(pending))/a)
        ok=(t<np.pi)&(rng.random(len(t))<np.sinc(t/np.pi))
        theta[pending[ok]]=t[ok]
        pending=pending[~ok]
    return theta


class ContinuousCamera:
    ray_profile='mcns'
    emits_photons=True
    def __init__(self,root,vision,assets,*,aperture_deg,white,sites,seed,score=False):
        if (vision.ray_profile!=self.ray_profile or not np.isfinite([aperture_deg,white]).all()
                or not 0<aperture_deg<=360 or white<=0 or sites<=0):
            raise ValueError('invalid continuous optics')
        self.body_ids=vision.body_ids
        self.indices=vision.indices
        self._valid=vision.registered_mask()
        receptors=_receptors(root/'status.csv',root/'body_ids.npy')
        by_body={int(b):(s,h1,h2) for _,b,s,h1,h2 in receptors}
        self.keys=tuple(sorted(map(int,self.body_ids[self._valid])))
        columns=[by_body[b] for b in self.keys]
        lens,stats=assets
        rays=read_map()
        centre=np.mean([stats[s]['centroid_mm'] for s in ('L','R')],axis=0)
        self.offset=np.stack([lens[k]-centre for k in columns])
        self.sides=tuple(np.array([k[0]==s for k in columns]) for s in ('L','R'))
        self.u=np.stack([rays[k] for k in columns])
        self.e=np.cross(self.u,np.eye(3)[np.argmin(abs(self.u),axis=1)])
        self.e/=np.linalg.norm(self.e,axis=1)[:,None]
        self.b=np.cross(self.u,self.e)
        self.a=4*np.log(2)/np.deg2rad(aperture_deg)**2
        self.white,self.sites,self.seed=white,int(sites),int(seed)
        self.score=score
        self.identity=sha256(repr(('directional-philox-v1',vision.identity,BLOB,'ucl_rot',
            self.keys,aperture_deg,self.white,self.sites,self.seed,_RGB_COEFFICIENTS)).encode()).hexdigest()

    def registered_mask(self):
        return self._valid.copy()

    def expose(self,optics,poses,craft,rotation,target,start,ticks):
        # Each frame is indexed by its absolute first neural tick. Re-rendering
        # the same state (including a recovery) cannot advance photon streams.
        rng=np.random.Generator(np.random.Philox(np.random.SeedSequence(
            [self.seed,int(start)],spawn_key=tuple(b'column-light-v1'))))
        n=len(self.keys)
        count=rng.poisson(self.white*DT,size=(ticks,n))
        tick,c=np.divmod(np.repeat(np.arange(count.size),count.ravel()),n)
        size=len(c)
        theta=polar_angle(rng,size,self.a)
        phi=rng.random(size)*(2*np.pi)
        phase=rng.random(size)*DT
        slot=rng.integers(self.sites,size=size)
        threshold=rng.random(size)
        midpoint=np.mean([p.position_mm for p in poses],axis=0)
        world=[np.empty_like(self.u) for _ in (self.u,self.e,self.b,self.offset)]
        for pose,mask in zip(poses,self.sides,strict=True):
            r=np.asarray(pose.rotation)
            for dest,src in zip(world,(self.u,self.e,self.b,self.offset),strict=True):
                dest[mask]=src[mask]@r.T
        u,e,b,d=world
        rays=np.cos(theta)[:,None]*u[c]+np.sin(theta)[:,None]*(
              np.cos(phi)[:,None]*e[c]+np.sin(phi)[:,None]*b[c])
        sample=optics.facet_samples(craft,rotation,target,midpoint+d[c],rays,regions=self.score)
        rgb,region=sample if self.score else (sample,None)
        value=rgb@_RGB_COEFFICIENTS
        if not np.isfinite(value).all() or np.any((value<0)|(value>1)):
            raise ValueError('scene exceeds the unit white envelope')
        accepted=threshold<value
        if self.score:
            # Private scorer evidence. No region, intensity, angle, or rejected
            # candidate is visible to the controller.
            self.last=(start,c,threshold,region,accepted,value)
        selected=np.flatnonzero(accepted)
        order=selected[np.lexsort((phase[selected],c[selected],tick[selected]))]
        buckets=[{} for _ in range(ticks)]
        for i in order:
            buckets[tick[i]].setdefault(int(c[i]),[]).append((float(phase[i]),int(slot[i])))
        rows=tuple(PhotonTick(start+j,tuple((k,tuple(v)) for k,v in dct.items()))
                   for j,dct in enumerate(buckets))
        return Packet(self.identity,start,rows)
