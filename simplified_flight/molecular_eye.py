"""Forward molecular drive on registered R1–R6, with explicit dark reference.

This is an opt-in short-path experiment. A camera rate is a hypothesis.
Do not pass through neural feedback until it has a membrane-current map.
"""
from hashlib import sha256
import math
import numpy as np

from reference.absorbed_photons import Receptor, membrane
from reference.grouped_vistrans import BASAL, DT
from .thermal_escape_replay import DT_MS, REST


class MolecularEye:
    def __init__(self, vision, receptors, white_rate_s):
        """receptors maps body IDs to states after dark conditioning."""
        keys=tuple(sorted(receptors))
        self.vision=vision
        supported=vision.registered_mask()
        lookup={int(b):i for i,b in enumerate(vision.body_ids) if supported[i]}
        if (vision.ray_profile!='mcns' or not keys or set(keys)-lookup.keys()
                or DT*1000!=DT_MS or not math.isfinite(white_rate_s) or white_rate_s<=0):
            raise ValueError('unsupported receptor, clock or optical rate')
        self.positions=np.array([lookup[b] for b in keys],np.intp)
        self.rows=vision.indices[self.positions]
        self.rows.flags.writeable=self.positions.flags.writeable=False
        self.white=float(white_rate_s)
        self.cells=tuple(Receptor.restore(receptors[b]) for b in keys)
        self.origin=self.cells[0].tick
        if any(c.tick!=self.origin or any(x[:5]!=BASAL[:5] or x[6] for x in c.population) for c in self.cells):
            raise ValueError('synchronized dark conditioning required')
        self.dark=tuple(c.state for c in self.cells)
        config=('registered-molecular-dark-translation-v1',vision.identity,keys,self.white,
                self.origin,tuple(c.sites for c in self.cells),self.dark)
        self.identity=sha256(repr(config).encode('utf-8')).hexdigest()
        self.bound=False
        self.last=()

    def bind(self,topology):
        if (self.bound or not np.array_equal(topology.ids[self.rows],self.vision.body_ids[self.positions])
                or topology.continuous[self.rows].any()
                or not np.isin(self.rows,topology.operators[0][0]).all()):
            raise ValueError('wrong graph or duplicate receptor owner')
        mask=np.zeros(len(topology.ids),bool)
        mask[self.rows]=True
        mask.flags.writeable=False
        self.bound=True
        return mask

    def rates(self,eyes):
        return self.white*self.vision.sample_relative(eyes)[self.positions]

    def _time(self,tick):
        if any(c.tick!=self.origin+tick for c in self.cells):
            raise ValueError('receptor and graph clocks disagree')

    def check(self,tick,drive,light):
        self._time(tick)
        if (not isinstance(light,np.ndarray) or light.dtype!=np.float64 or
                light.shape!=(len(drive),len(self.cells)) or not np.isfinite(light).all()
                or light.min()<0 or light.max()>self.white or drive[:,self.rows].any()):
            raise ValueError('bad molecular light window or duplicate point drive')

    @staticmethod
    def _reference(cells,dark):
        # The existing sigmoid is centered at the graph resting voltage.
        # Its input displacement is measured from an evolving dark membrane.
        return np.array([REST+(c.state[0]-d[0]) for c,d in zip(cells,dark,strict=True)])

    def advance(self,t,light,v):
        self.last=tuple(c.advance(self.origin+t,float(f)) for c,f in zip(self.cells,light,strict=True))
        self.dark=tuple(membrane(d,0) for d in self.dark)
        v[self.rows]=self._reference(self.cells,self.dark)

    def no_return(self,v):
        if not np.array_equal(v[self.rows],self._reference(self.cells,self.dark)):
            raise ValueError('graded feedback to a molecular cell requires a current map')

    def checkpoint(self,tick):
        self._time(tick)
        return self.dark,tuple(c.checkpoint() for c in self.cells)

    def restore(self,tick,saved,v):
        dark,items=saved
        cells=tuple(Receptor.restore(item) for item in items)
        if (len(cells)!=len(self.cells) or len(dark)!=len(cells) or
                any(c.tick!=self.origin+tick or c.sites!=old.sites
                    or c.spontaneous_rate_per_g!=old.spontaneous_rate_per_g
                    for c,old in zip(cells,self.cells,strict=True)) or
                any(len(d)!=len(c.state) or not all(map(math.isfinite,d)) or
                    any(not 0<=g<=1 for g in d[1:6]) or d[-1]<1.
                    for c,d in zip(cells,dark,strict=True)) or
                not np.array_equal(v[self.rows],self._reference(cells,dark))):
            raise ValueError('wrong molecular snapshot or voltage reference')
        self.cells=cells
        self.dark=tuple(tuple(d) for d in dark)
        self.last=()
