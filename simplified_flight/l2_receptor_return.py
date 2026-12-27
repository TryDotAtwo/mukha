"""Opt-in L2 to R1–R6 return on the original MaleCNS body pairs.

This architecture test varies the share of a specified tonic background.
A cell with no matching incoming pair retains a constant background. There
is no synthetic edge, no signal sent through an untyped pair, no lifting
of an observed waveform to a feedback drive.
"""
from copy import deepcopy
from hashlib import sha256
import math
import numpy as np

from reference.dark_conductance import dark,slope
from .lamina_ort import LaminaOrt
from .molecular_eye import MolecularEye
from .retinal_vertical import PARAMETERS
from .thermal_escape_replay import REST,DELAY,DT_MS


def bind_return(a,vision,labels,point,bodies):
    chosen=tuple(sorted(bodies))
    registered=set(map(int,vision.body_ids[vision.registered_mask()]))
    if not chosen or set(chosen)-registered or len(set(chosen))!=len(chosen):
        raise ValueError('select unique registered receptors')
    pairs=[]
    for y in chosen:
        for x,e,count in a.inputs(y):
            i=a.lookup[x]
            if a.kind[x]=='L2' and labels[i]=='acetylcholine':
                if point[e]!=count or count<=0:
                    raise ValueError('return has another owner or invalid count')
                pairs.append((i,a.lookup[y],count,e))
    if not pairs:raise ValueError('no L2 cholinergic return on requested bodies')
    src,dst,n,edges=np.asarray(pairs,dtype=np.int64).T.copy()
    if len(np.unique(edges))!=len(edges):raise ValueError('duplicated return')
    point[edges]=0
    for x in (src,dst,n,edges):x.flags.writeable=False
    return chosen,src,dst,n,edges


class ReturnEye(MolecularEye):
    """Common equilibrium for both the modulated and the held return."""
    uses_l2_return=True

    def __init__(self,vision,receptors,white_rate_s,*,resting_mv,reversal_mv,share):
        super().__init__(vision,receptors,white_rate_s)
        if (not all(map(math.isfinite,(resting_mv,reversal_mv,share))) or
                not 0<=share<=1 or reversal_mv<=resting_mv):
            raise ValueError('invalid background or modulation share')
        self.share=float(share)
        self.reversal=float(reversal_mv)
        self.base_nS=float(slope(resting_mv)[0])/(reversal_mv-resting_mv)
        if not math.isfinite(self.base_nS) or self.base_nS<=0:
            raise ValueError('a positive tonic input cannot support this equilibrium')
        # Use the same conditioned chemical sample. This is a new initial
        # membrane, not a claimed continuation of the isolated membrane.
        self.dark=tuple(dark(float(resting_mv)) for _ in self.cells)
        for c,d in zip(self.cells,self.dark,strict=True):c.state=d
        self.route=None
        self.used=None

    def bind(self,topology):
        keys,src,dst,n,edges=topology.l2_return
        if tuple(map(int,topology.ids[self.rows]))!=keys:
            raise ValueError('mismatched return receptors')
        mask=super().bind(topology)
        # Use the same graded temporal filters as the rest of this profile.
        # Only fractional change is used. The common rate unit cancels.
        config=dict(PARAMETERS,chloride_mv=self.reversal)
        self.route=LaminaOrt(src,dst,n,dt_ms=DT_MS,delay_ticks=DELAY,baseline_pre_mv=REST,
            release_midpoint_mv=REST,**config)
        self.base_rate=self.route.baseline_conductance_rate_per_ms
        if np.any(self.base_rate<=0):raise ValueError('no tonic release')
        pos={int(i):k for k,i in enumerate(self.rows)}
        self.targets=np.array([pos[int(i)] for i in self.route.target_indices],np.intp)
        signature=('l2-return-fractional-v1',self.identity,self.dark[0],self.reversal,
                   self.share,self.base_nS,self.route.config_sha256)
        self.identity=sha256(repr(signature).encode('ascii')).hexdigest()
        return mask

    def incoming(self):
        # All positive L2 edges to a receptor share its budget in proportion
        # to the published contact counts, with resting release of one half.
        g=np.full(len(self.rows),self.base_nS)
        rel=self.route.conductance_rate_per_ms/self.base_rate
        g[self.targets]*=(1-self.share)+self.share*rel
        return g

    def advance(self,t,light,v):
        # A delivery at the END of t-1 is available through the duration
        # of t. Sample L2 before any same-step graded deliveries or resets.
        g=self.incoming()
        self.used=g
        self._step_cells(t,light,g)
        v[self.rows]=self._reference(self.cells,self.dark)
        self.route.advance_channels(t,v[self.route.source_indices])

    def _step_cells(self,t,light,g):
        self.last=tuple(c.advance(self.origin+t,float(f),tonic=(float(gi),self.reversal))
            for c,f,gi in zip(self.cells,light,g,strict=True))

    def checkpoint(self,tick):
        if self.route.tick!=tick:
            raise ValueError('unsynchronized return clock')
        return super().checkpoint(tick),self.route.checkpoint()

    def restore(self,tick,saved,v):
        optical,channels=saved
        temp=deepcopy(self.route)
        temp.restore(channels)
        if temp.tick!=tick or optical[0]!=self.dark:
            raise ValueError('wrong return clock or resting reference')
        super().restore(tick,optical,v)
        self.route=temp
        self.used=None
