"""Activation at a constant excitation during one physical tick.

MuJoCo computes force from the beginning-of-step activation when actearly
is off. Keep that timing, the passive contribution and the complete contact
solve. Only replace the *next* activation in the Euler integration.
"""
import math
import mujoco as mj
import numpy as np


def held_activation(a, u, dt, rise, fall):
    """Exact scalar flow for MuJoCo's unsmoothed muscle ODE on [0,1]."""
    if not (0 <= a <= 1 and 0 <= u <= 1 and 0 <= dt < math.inf
            and 0 < rise < math.inf and 0 < fall < math.inf):
        raise ValueError('activation domain or time constants')
    if dt==0 or u==a:
        return a
    su = .5 + 1.5*u
    if a>u:
        # w=a-u solves w'=-w*(s(u)+1.5*w)/fall.
        loss = -math.expm1(-su*dt/fall)
        return u + (a-u)*(1.-loss)/(1.+1.5*(a-u)*loss/su)
    # z=log((u-a0)/(u-a1)). Solve
    # s(u)*z + 1.5*(u-a0)*expm1(-z) = dt/rise.
    # This function is increasing and convex, slope >= .5 on z>=0.
    d = dt/rise
    k = 1.5*(u-a)
    lo,hi = d/su, (d+k)/su
    if math.isinf(hi):
        return u
    z = hi
    while lo < hi:
        residual = su*z + k*math.expm1(-z) - d
        if residual==0:
            break
        if residual>0:
            hi=z
        else:
            lo=z
        trial = z-residual/(su-k*math.exp(-z))
        if trial==z:
            break
        if not lo<trial<hi:
            trial = lo+(hi-lo)/2
            if trial==lo or trial==hi:
                break
        z=trial
    # Work with the remaining gap near saturation.
    return u-(u-a)*math.exp(-z) if z>math.log(2) else a-(u-a)*math.expm1(-z)


class HeldMuscles:
    """Check the model once, bind actual actuator and activation addresses."""
    def __init__(self, model):
        if (model.opt.integrator!=mj.mjtIntegrator.mjINT_EULER or
                model.opt.disableflags & mj.mjtDisableBit.mjDSBL_ACTUATION or
                getattr(model.opt,'disableactuator',0)):
            raise ValueError('requires Euler mechanics with active muscles')
        self.model = model
        self.dt = float(model.opt.timestep)
        self.entries = []
        for i in range(model.nu):
            if model.actuator_dyntype[i]!=mj.mjtDyn.mjDYN_MUSCLE:
                continue
            rise,fall,smooth = map(float,model.actuator_dynprm[i,:3])
            if (smooth!=0 or model.actuator_actearly[i] or model.actuator_actnum[i]!=1
                    or model.actuator_actlimited[i] or model.actuator_actadr[i]<0
                    or not model.actuator_ctrllimited[i]):
                raise ValueError('unsupported muscle integration mode')
            lower,upper = map(float,model.actuator_ctrlrange[i])
            if not 0<=lower<=upper<=1:
                raise ValueError('muscle control range')
            self.entries.append((i,int(model.actuator_actadr[i]),rise,fall,lower,upper))
        if not self.entries:
            raise ValueError('no muscles in model')

    def step(self, data):
        outputs = []
        for i,j,rise,fall,lower,upper in self.entries:
            a = float(data.act[j])
            u = float(data.ctrl[i])
            if not math.isfinite(u):
                raise ValueError('non-finite excitation')
            u = min(max(u,lower),upper)
            if a!=u:
                outputs.append((j,held_activation(a,u,self.dt,rise,fall)))
        mj.mj_step(self.model,data)
        for j,x in outputs:
            data.act[j] = x
