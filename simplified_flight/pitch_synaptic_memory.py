"""Opt-in engineering rule for an ordinary synapse in the pitch lesson.

The synapse sees its own pre/post events and a scalar reinforcement signal.
Its state is separate from gamma1 and has no access to attitude or commands.
"""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PitchSynapticMemory:
    tick: int = 0
    pre_trace: float = 0.
    eligibility: float = 0.
    change: float = 0.
    eligibility_baseline: float = 0.

    @property
    def gain(self):
        return 1. + self.change

    def advance(self, tick, *, pre=False, post=False, reinforcement=0., induction=False,
                center_eligibility=False):
        """Read the old gain for transmission, then advance one 0.1 ms tick."""
        if type(tick) is not int or tick != self.tick:
            raise ValueError("synaptic memory tick mismatch")
        if any(type(flag) is not bool for flag in (pre, post, induction, center_eligibility)):
            raise ValueError("expected binary events and induction switch")
        if not math.isfinite(reinforcement) or not -1. <= reinforcement <= 1.:
            raise ValueError("reinforcement must be finite and in [-1, 1]")
        pre_trace = self.pre_trace * _PRE_DECAY
        eligibility = self.eligibility * _ELIGIBILITY_DECAY
        if post:
            eligibility = min(1., eligibility + pre_trace)
        baseline = self.eligibility_baseline
        credit = eligibility
        if center_eligibility:
            credit -= baseline
            baseline += (1. - _ELIGIBILITY_DECAY) * (eligibility - baseline)
        change = self.change * _MEMORY_DECAY
        if induction and reinforcement:
            change = max(-.5, min(1., change + .25 * reinforcement * credit))
        return PitchSynapticMemory(tick + 1, min(1., pre_trace + pre), eligibility, change, baseline)


_DT_S = .0001
_PRE_DECAY = math.exp(-_DT_S / .05)
_ELIGIBILITY_DECAY = math.exp(-_DT_S / .15)
_MEMORY_DECAY = math.exp(-_DT_S / 60.)


class PitchPlasticRoute:
    """Add only the learned increment at ordinary point-event arrival."""

    def __init__(self, route, source, target, base_weight):
        self.route = route
        self.source = source
        self.target = target
        self.base_weight = base_weight
        self.state = PitchSynapticMemory()

    def __call__(self, activity, local_activity):
        graph, membrane = self.route(activity, local_activity)
        if self.state.change and activity[self.source]:
            graph[self.target] += self.base_weight * self.state.change * activity[self.source]
        return graph, membrane

    def restore(self, state, tick):
        if (not isinstance(state, PitchSynapticMemory) or state.tick != tick
                or not 0. <= state.pre_trace <= 1. or not 0. <= state.eligibility <= 1.
                or not 0. <= state.eligibility_baseline <= 1.
                or not -.5 <= state.change <= 1.):
            raise ValueError("invalid pitch synaptic checkpoint")
        self.state = state
