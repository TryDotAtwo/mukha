"""One neutral-pose intervention. Source XML and diagnostic excitation fixed in advance."""
import json
import math
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.integrate import solve_ivp

from .cockpit import DT_S, MotorActivation, PROXIMAL_NAMES
from .held_muscles import held_activation
from .passive_pitch_contact_check import prepare_passive_pitch_start
from .registered_gaze import source_body, MANIFEST
from .resident_pilot import SPIKE_ACTIVATION


def run():
    root = Path('resources')
    root.mkdir(exist_ok=True)
    xml = source_body(root)
    report = dict(engine=mj.__version__,dt=DT_S,condition='neutral pitch, isolated control step',
                  excitation=SPIKE_ACTIVATION,source='historical diagnostic, no neural simulation',cases={})
    targets = ('RFTibia_extensor_93932','RFC_pleural_remotor_and_abductor')
    identity = set()
    for mode in ('native','held'):
        body = prepare_passive_pitch_start(xml, MANIFEST, 0., right_knee_model='mirrored_muscles',
                                           muscle_step=mode)
        model = body.model
        identity.add(body.model_identity)
        state = body.snapshot()
        cases = report['cases'][mode] = {}
        for name in targets:
            body.restore(state)
            i = model.actuator(name).id
            adr = int(model.actuator_actadr[i])
            rise,fall = model.actuator_dynprm[i,:2]
            rest = float(model.actuator_ctrlrange[i,0])
            a = float(body.render_data().act[adr])
            cmd = MotorActivation(rf_tibia_extensor=SPIKE_ACTIVATION if name==targets[0] else 0.,
                    proximal=tuple(SPIKE_ACTIVATION if t==name else 0. for t in PROXIMAL_NAMES))
            # Probe active force separately from any passive length-related pull.
            data = mj.MjData(model)
            data.qpos[:] = body.render_data().qpos
            data.qvel[:] = 0
            def static_force(act):
                data.act[adr] = act
                mj.mj_forward(model,data)
                return float(data.actuator_force[i])
            force_zero,force_full = static_force(0.),static_force(1.)
            body.step(cmd)
            peak = float(body.render_data().act[adr])
            snap = body.snapshot()
            body.step(MotorActivation())
            decay = float(body.render_data().act[adr])
            if mode=='held':
                exact = body.snapshot()
                body.restore(snap)
                body.step(MotorActivation())
                if body.snapshot()!=exact:
                    raise ArithmeticError('restart changed the next physical state')
                if not (a<peak<SPIKE_ACTIVATION and rest<decay<peak):
                    raise ArithmeticError('held excitation produced a nonphysical reversal')
            def oracle(x,u):
                # Integrate the independent installed MuJoCo RHS, leaving
                # the solver its own step choice. Record errors, no fitted tolerance.
                data.ctrl[i] = u
                def rhs(t,y):
                    data.act[adr] = y[0]
                    mj.mj_forward(model,data)
                    return [float(data.act_dot[adr])]
                eps = np.finfo(float).eps
                return float(solve_ivp(rhs,(0.,DT_S),[x],method='DOP853',
                                       rtol=math.sqrt(eps),atol=eps).y[0,-1])
            ref = oracle(a,SPIKE_ACTIVATION)
            ref_fall = oracle(ref,rest)
            half = held_activation(a,SPIKE_ACTIVATION,DT_S/2,rise,fall)
            twice = held_activation(half,SPIKE_ACTIVATION,DT_S/2,rise,fall)
            row = dict(initial=a,rise_s=float(rise),fall_s=float(fall),rest=rest,
                       activation_after_one=peak,after_rest=decay,reference=ref,
                       activation_error=peak-ref,decay_error=decay-ref_fall,half_step_error=peak-twice,
                       passive_model_units=force_zero,full_minus_passive=force_full-force_zero,
                       after_one_minus_passive=static_force(peak)-force_zero)
            print('ACTIVATION',mode,name,json.dumps(row,allow_nan=False),flush=True)
            cases[name]=row
    if len(identity)!=2:
        raise ArithmeticError('checkpoint must distinguish integration rules')
    Path('muscle-flow.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run()
