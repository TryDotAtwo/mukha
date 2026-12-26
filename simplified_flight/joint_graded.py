"""Integrate parallel graded inputs together at the existing delivery phase.

Hold each rate fixed for dt. Charge from the existing passive/point phase
is already in voltage. Subtract the tonic step at the same resting voltage.
This leaves the point-current integrator and point event ordering intact.
"""
import numpy as np

from .thermal_escape_replay import DT_MS,REST


def opening(rate):
    return -np.expm1(-DT_MS*rate)


class JointGraded:
    def __init__(self,owners,operators):
        self.targets=np.unique(np.concatenate([o.target_indices for o,_ in owners]))
        self.terms=tuple((np.searchsorted(self.targets,o.target_indices),config['chloride_mv']-REST)
                         for (o,_),(_,_,_,config) in zip(owners,operators,strict=True))
        self.g=np.empty(len(self.targets),float)
        self.current=np.empty_like(self.g)
        self.collect(owners,baseline=True)
        self.base=self.displacement()

    def collect(self,owners,*,baseline=False):
        self.g.fill(0.)
        self.current.fill(0.)
        for (route,_),(j,emf) in zip(owners,self.terms,strict=True):
            # Each route aggregates all parallel contacts per target before use.
            g=route.baseline_conductance_rate_per_ms if baseline else route.conductance_rate_per_ms
            self.g[j]+=g
            self.current[j]+=g*emf

    def displacement(self):
        return np.divide(opening(self.g)*self.current,self.g,out=np.zeros_like(self.g),where=self.g>0.)

    def deliver(self,t,owners,v,ready):
        for owner,_ in owners:
            owner.advance_channels(t,v[owner.source_indices])
        self.collect(owners)
        dst=self.targets
        step=(self.displacement()-self.base)-opening(self.g)*(v[dst]-REST)
        v[dst]+=step*(ready[dst]<=t)
