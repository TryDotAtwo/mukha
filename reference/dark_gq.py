"""An opt-in molecular source. No impulse current is added to the membrane."""
import math
import numpy as np
from .grouped_vistrans import BASAL

# Chu et al. 2013, Discussion. Inferred at high event rate in mutant cells.
RATE_PER_G=20./2_000_000
POOL=BASAL[1]


class Proposals:
    """Use a uniform slot of the original pool and thin at the event time."""
    def __init__(self,sites,hazard,seed):
        if type(sites) is not int or sites<=0 or not math.isfinite(hazard) or hazard<=0:
            raise ValueError('invalid spontaneous source')
        self.sites=sites
        self.hazard=float(hazard)
        self.mean_wait=1./(self.hazard*sites*POOL)
        if not math.isfinite(self.mean_wait) or self.mean_wait<=0.:
            raise ValueError('unrepresentable spontaneous rate')
        self.rng=np.random.Generator(np.random.PCG64(seed))
        self.next=self._after(0.)

    def _after(self,t):
        u=float(self.rng.exponential(self.mean_wait))
        if not t<t+u<math.inf:raise ArithmeticError('unrepresentable source clock')
        return t+u

    def before(self,end):
        if not math.isfinite(end) or end<0:raise ValueError('invalid interval')
        while self.next<end:
            when=self.next
            site,slot=divmod(int(self.rng.integers(self.sites*POOL)),POOL)
            self.next=self._after(when)
            yield when,site,slot

    def checkpoint(self):
        return dict(sites=self.sites,hazard=self.hazard,pending=self.next,
                    rng=self.rng.bit_generator.state)

    @classmethod
    def restore(cls,state,elapsed):
        obj=cls(state['sites'],state['hazard'],0)
        obj.next=float(state['pending'])
        if not 0<=elapsed<=obj.next<math.inf:raise ValueError('invalid pending dark proposal')
        obj.rng.bit_generator.state=state['rng']
        return obj
