"""Causal population calcium candidates. No current or force is inferred here."""
from dataclasses import dataclass
from math import exp, isfinite


@dataclass(frozen=True)
class CalciumProfile:
    branch: str
    fps: float
    rise_s: float
    fall_s: float
    reference_deg: float
    rho: float
    offset: float
    position: float
    history: float

    def __post_init__(self):
        if self.branch not in ('flex','extend','combined'):
            raise ValueError('invalid measurement branch')
        numbers = [v for k,v in vars(self).items() if k!='branch']
        if (not all(map(isfinite, numbers)) or min(self.fps,self.rise_s,self.fall_s)<=0
                or not 0<=self.rho<=1 or min(self.position,self.history)<0):
            raise ValueError('invalid optical profile')

    def input(self, angle):
        if not isfinite(angle):
            raise ValueError('angle measurement missing')
        x = angle-self.reference_deg
        if self.branch=='combined':
            # Dallmann et al. imaging_predict_gcamp.m. The reference angle
            # must be set for the actual camera used in the experiment.
            return (((-4.28350195279596e-09*x-3.08701145496934e-07)*x
                     +0.000123726627502515)*x+0.000474757347677466)*x-0.0357758464550021
        return max(0., x if self.branch=='extend' else -x)


@dataclass(frozen=True)
class CalciumState:
    profile: CalciumProfile
    frame: int
    previous: float
    memory: float
    rapid: float
    slow: float


class ClawCalcium:
    """Consume a measured angle per imaging frame, retaining history across calls."""

    def __init__(self, profile, state=None):
        if not isinstance(profile,CalciumProfile):
            raise TypeError('specify an optical profile')
        if state is not None:
            if (not isinstance(state,CalciumState) or state.profile!=profile or
                    type(state.frame)!=int or state.frame<=0 or not all(map(isfinite,
                    (state.previous,state.memory,state.rapid,state.slow)))):
                raise ValueError('incompatible optical history')
        self.profile = profile
        self.state = state
        self.a = exp(-1/(profile.fps*profile.rise_s))
        self.b = exp(-1/(profile.fps*profile.fall_s))

    def step(self, frame, degrees):
        p, s = self.profile, self.state
        if type(frame)!=int or frame!=(0 if s is None else s.frame):
            raise ValueError('discontinuous recording')
        x = p.input(float(degrees))
        if s is None:
            memory = 0.
            value = rapid = slow = p.offset + p.position*x
        else:
            memory = p.rho*s.memory + (x-s.previous)
            drive = p.offset + p.position*x + p.history*memory
            value = s.slow
            rapid = self.a*s.rapid + (1-self.a)*drive
            slow = self.b*s.slow + (1-self.b)*rapid
        self.state = CalciumState(p, frame+1, x, memory, rapid, slow)
        return value
