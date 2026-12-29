"""Compiled FP64 implementation of absorbed_photons.membrane for packed cells."""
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

from ctypes import CDLL,c_double
from ctypes.util import find_library
import math

from numba import njit
from .absorbed_photons import DT,SUBSTEPS,G_TRP_PS,AREA_FACTOR,adaptation_target,CAPACITANCE_UF_CM2
from .packed_receptor import PackedReceptor


def _libm(symbol,n):
    fn=getattr(CDLL(find_library('m')),symbol)
    fn.argtypes=(c_double,)*n
    fn.restype=c_double
    return fn


# Route power and cube root through the same library as CPython math.
# In particular x**3 with integer exponent in a JIT need not equal pow(x,3.).
_exp=_libm('exp',1)
_sqrt=_libm('sqrt',1)
_cbrt=_libm('cbrt',1)
_pow=_libm('pow',2)
_adapt=njit(adaptation_target)


@njit(fastmath=False)
def _integrate(state,opened,current,use_tonic,g,reversal):
    v,sa,si,dra,dri,nov,ns=state
    h=DT*1000/SUBSTEPS
    for _ in range(SUBSTEPS):
        a=_cbrt(1/(1+_exp((-23.7-v)/12.8)))
        b=.9/(1+_exp((-55-v)/-3.9))+.1/(1+_exp((-74.8-v)/-10.7))
        c=_sqrt(1/(1+_exp((-1-v)/9.1)))
        d=1/(1+_exp((-25.7-v)/-6.4))
        e=1/(1+_exp((-12-v)/11))
        ta=.13+3.39*_exp(-_pow(-73-v,2.)/400)
        tb=113*_exp(-_pow(-71-v,2.)/841)
        tc=.5+5.75*_exp(-_pow(-25-v,2.)/1024)
        te=3+166*_exp(-_pow(-20-v,2.)/484)
        sa=a+(sa-a)*_exp(-h/ta)
        si=b+(si-b)*_exp(-h/tb)
        dra=c+(dra-c)*_exp(-h/tc)
        dri=d+(dri-d)*_exp(-h/890.)
        nov=e+(nov-e)*_exp(-h/te)
        potassium=(.082+1.6*_pow(sa,3.)*si+3.5*_pow(dra,2.)*dri+3*nov)*(v+85)
        chloride=.006*(v+30)
        trp=opened*G_TRP_PS*.001*max(-v,0.)/AREA_FACTOR
        external=current+g*(reversal-v)/AREA_FACTOR if use_tonic else current
        v+=h*(external+trp-potassium-chloride)/CAPACITANCE_UF_CM2
    ns+=(_adapt(v)-ns)*DT
    result=(v,sa,si,dra,dri,nov,ns)
    for j in range(len(result)):
        if not math.isfinite(result[j]) or (1<=j<=5 and not 0.<=result[j]<=1.):
            raise ArithmeticError('invalid photoreceptor state')
    return result


def strict_step(state,opened,feedback=0.,*,tonic=None):
    if tonic is None:return _integrate(state,opened,feedback,False,0.,0.)
    g,reversal=tonic
    if not math.isfinite(g) or not math.isfinite(reversal) or g<0:
        raise ValueError('invalid tonic conductance')
    return _integrate(state,opened,feedback,True,g,reversal)


class CompiledReceptor(PackedReceptor):
    membrane_step=staticmethod(strict_step)
