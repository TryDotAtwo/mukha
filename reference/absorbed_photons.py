"""Molecular receptor with an exogenous clock for effective absorptions.

The microvilli are exchangeable at fixed voltage, adaptation and uniform
illumination. A rank identifies one draw from the current histogram, not
a persistent physical label. Use a labeled solver for nonuniform subcell
illumination. Conditional chemistry is the archived VisTrans FP64 law.
"""
# BSD 3-Clause License
# 
# Copyright (c) 2021, FlyBrainLab
# All rights reserved.
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
# 
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
# 
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
# 
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
# 
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
from __future__ import annotations

from collections import Counter
import math
import random

import numpy as np

from .grouped_vistrans import BASAL, DT, apply_reaction, grouped_tick


def tick_input(clock, rate_per_s, sites):
    """Conditional on count, event times are ordered iid uniforms in [0, DT)."""
    if not math.isfinite(rate_per_s) or rate_per_s < 0:
        raise ValueError("expected finite nonnegative absorbed photons/s")
    count = int(clock.poisson(rate_per_s * DT))
    offsets = np.sort(clock.random(count)) * DT
    ranks = clock.integers(sites, size=count)
    return tuple((float(t), int(i)) for t, i in zip(offsets, ranks, strict=True))


def absorb(population, rank):
    """Move exactly one microvillus to its post-absorption chemical state."""
    if type(rank) is not int or rank < 0:
        raise ValueError("bad population rank")
    for x, count in population.items():
        if rank < count:
            break
        rank -= count
    else:
        raise ValueError("rank outside population")
    advanced = apply_reaction(x, 13)
    if count == 1:
        del population[x]
    else:
        population[x] -= 1
    population[advanced] += 1


def molecular_tick(population, voltage, ns, events, chemistry):
    """Tick with prescribed optical arrivals, never sampled inside chemistry."""
    start = 0.
    done = []
    for t, rank in events:
        if not start <= t < DT:
            raise ValueError("incident event outside tick or out of order")
        population = grouped_tick(population, voltage, ns, 0., chemistry,
                                  duration_s=t-start)
        absorb(population, rank)
        done.append((t, rank))
        start = t
    population = grouped_tick(population, voltage, ns, 0., chemistry,
                              duration_s=DT-start)
    return population, tuple(done)


# Source baseline in native/photon.cu. Exact scalar gates and substep TRP
# coupling match the choices documented in docs/PHOTON_NUMERICS.md.
DARK = (-81.9925, .2184, .9653, .0117, .9998, .0017, 1.)
SUBSTEPS = 10
G_TRP_PS = 8.
AREA_FACTOR = 15.7  # VisTrans pA to microampere/cm² conversion


def gate_targets(v):
    return (math.cbrt(1/(1+math.exp((-23.7-v)/12.8))),
            .9/(1+math.exp((-55-v)/-3.9))+.1/(1+math.exp((-74.8-v)/-10.7)),
            math.sqrt(1/(1+math.exp((-1-v)/9.1))),
            1/(1+math.exp((-25.7-v)/-6.4)),
            1/(1+math.exp((-12-v)/11)))


def adaptation_target(v):
    return 8.5652*(v+53)+5 if v >= -53 else max(1.,.2354*(v+70)+1)


def membrane(state, open_count, feedback=0., *, tonic=None):
    """External current density and optional fixed (nS, mV) conductance."""
    if tonic is not None:
        g, reversal = tonic
        if not math.isfinite(g) or not math.isfinite(reversal) or g<0:
            raise ValueError('invalid tonic conductance')
    v, sa, si, dra, dri, nov, ns = state
    h = DT * 1000 / SUBSTEPS
    for _ in range(SUBSTEPS):
        target = gate_targets(v)
        tau = (.13+3.39*math.exp(-(-73-v)**2/400),
               113*math.exp(-(-71-v)**2/841),
               .5+5.75*math.exp(-(-25-v)**2/1024),890.,
               3+166*math.exp(-(-20-v)**2/484))
        sa,si,dra,dri,nov = (a+(x-a)*math.exp(-h/t)
                              for x,a,t in zip((sa,si,dra,dri,nov),target,tau,strict=True))
        potassium = (.082+1.6*sa**3*si+3.5*dra**2*dri+3*nov)*(v+85)
        chloride = .006*(v+30)
        trp = open_count*G_TRP_PS*.001*max(-v,0.) / AREA_FACTOR
        external = feedback if tonic is None else feedback + g*(reversal-v)/AREA_FACTOR
        v += h*(external+trp-potassium-chloride)/4
    ns_inf = adaptation_target(v)
    ns += (ns_inf-ns)*DT
    result = (v,sa,si,dra,dri,nov,ns)
    if not all(map(math.isfinite,result)) or any(not 0<=g<=1 for g in result[1:6]):
        raise ArithmeticError("invalid photoreceptor state")
    return result


class Receptor:
    """One uniformly illuminated VisTrans cell, one rank per absorbed event."""
    def __init__(self, microvilli, seed):
        if type(microvilli) is not int or microvilli <= 0:
            raise ValueError("invalid cell size")
        self.sites = microvilli
        self.population = Counter({BASAL:microvilli})
        self.state = DARK
        light, chemistry = np.random.SeedSequence(seed).spawn(2)
        self.light = np.random.Generator(np.random.PCG64(light))
        self.chemistry = random.Random(int(chemistry.generate_state(1, dtype=np.uint64)[0]))
        self.tick = 0
        self.valid = True

    def advance(self, tick, rate_per_s, *, feedback=0., tonic=None):
        if not self.valid or tick != self.tick or not math.isfinite(feedback):
            raise ValueError("invalid receptor, clock or feedback")
        self.valid = False
        events = tick_input(self.light, rate_per_s, self.sites)
        self.population, consumed = molecular_tick(self.population, self.state[0],
                                                    self.state[-1], events, self.chemistry)
        opened = sum(state[6]*count for state,count in self.population.items())
        current_pa = G_TRP_PS*.001*max(-self.state[0],0.)*opened
        self.state = membrane(self.state, opened, feedback, tonic=tonic)
        self.tick += 1
        self.valid = True
        return consumed, opened, current_pa

    def checkpoint(self):
        if not self.valid:
            raise ValueError("cannot save an incomplete transition")
        # Preserve insertion order because ranks are resolved by that order.
        return dict(version="absorbed-photons-v1", sites=self.sites, state=self.state,
                    population=list(self.population.items()), tick=self.tick,
                    input_rng=self.light.bit_generator.state,
                    reactions_rng=self.chemistry.getstate())

    @classmethod
    def restore(cls, saved):
        if saved["version"] != "absorbed-photons-v1":
            raise ValueError("unknown receptor model")
        obj = cls(saved["sites"], 0)
        pop = Counter()
        for row, count in saved["population"]:
            row = tuple(row)
            if (len(row)!=len(BASAL) or row in pop or type(count) is not int or count<=0 or
                any(type(x) is not int or not 0<=x<=65535 for x in row) or
                sum(row[1:4])>BASAL[1] or row[6]>25 or row[5]*5.5353e-4>.5):
                raise ValueError("inconsistent microvillus")
            pop[row] = count
        obj.tick = saved["tick"]
        obj.state = tuple(saved["state"])
        if (type(obj.tick) is not int or obj.tick<0 or sum(pop.values())!=obj.sites or
            len(obj.state)!=len(DARK) or not all(map(math.isfinite,obj.state)) or
            any(not 0<=v<=1 for v in obj.state[1:6]) or obj.state[-1]<1.):
            raise ValueError("inconsistent receptor snapshot")
        obj.population = pop
        obj.light.bit_generator.state = saved["input_rng"]
        version, keys, cached = saved["reactions_rng"]
        obj.chemistry.setstate((version,tuple(keys),cached))
        return obj
