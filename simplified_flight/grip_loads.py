"""Forces a throttle fixture had to transmit, independent of landing success.

The historical grip fixture uses an equality, not a unilateral contact.
Compute axial load from recorded motion and check sign and dimensions
against the 3D reaction on the actual physical slider.
"""
from io import BytesIO
from pathlib import Path
import json

import mujoco as mj
import numpy as np

from .cockpit import DT_S, _THROTTLE_JOINT
from .pad_geometry import body, source_body, replay_recorded, gravity, BODY, CRAFT
from .terminal_substitution import PAD, read_archive


def summarize(t, f, valid):
    if not valid.any() or not np.isfinite(f).all():
        raise ValueError('missing free slider sample')
    values = f[valid]
    ticks = t[valid]
    return dict(sample_count=len(values), min_axial=float(values.min()),
                min_tick=int(ticks[values.argmin()]), max_axial=float(values.max()),
                max_tick=int(ticks[values.argmax()]), stop_excluded=int((~valid).sum()),
                negative_impulse=float(-np.minimum(values,0.).sum()*DT_S),
                positive_impulse=float(np.maximum(values,0.).sum()*DT_S))


class Reaction:
    def __init__(self, rig):
        m = rig.model
        self.j = j = m.joint(_THROTTLE_JOINT).id
        self.dof = d = int(m.jnt_dofadr[j])
        self.eq = mj.mj_name2id(m, mj.mjtObj.mjOBJ_EQUALITY, 'throttle_grip')
        self.geom = m.geom('throttle_pad').id
        self.sites = [m.site(x).id for x in ('toe_grip','lever_grip')]
        self.mass = float(m.body_mass[m.jnt_bodyid[j]])
        self.k = float(m.jnt_stiffness[j])
        self.rest = float(m.qpos_spring[m.jnt_qposadr[j]])
        self.c = float(m.dof_damping[d])
        self.bounds = m.jnt_range[j].copy()
        if (self.eq < 0 or m.eq_type[self.eq] != mj.mjtEq.mjEQ_CONNECT
                or [int(m.eq_obj1id[self.eq]), int(m.eq_obj2id[self.eq])] != self.sites
                or m.jnt_type[j] != mj.mjtJoint.mjJNT_SLIDE or m.dof_armature[d] != 0
                or m.dof_frictionloss[d] or m.jnt_margin[j] or m.body_gravcomp[m.jnt_bodyid[j]]
                or m.opt.integrator != mj.mjtIntegrator.mjINT_EULER or m.opt.timestep != DT_S
                or m.opt.disableflags & int(mj.mjtDisableBit.mjDSBL_EULERDAMP)):
            raise ValueError('different reaction or integration contract')
        self.rows = []

    def record(self, rig, b):
        # _data holds the just-solved step. _view is an extra forward
        # evaluation at new positions and must not be used for this force.
        raw = rig._data
        idx = np.flatnonzero((raw.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY)
                             & (raw.efc_id == self.eq))
        if len(idx) != 3:
            raise ArithmeticError(('unavailable grip reaction',b.tick))
        world_force_on_slider = -raw.efc_force[idx]
        pad = raw.geom_xmat[self.geom].reshape(3,3)
        local = pad.T @ world_force_on_slider
        self.rows.append((b.tick-1, b.throttle_mm, *local, raw.qfrc_constraint[self.dof]))

    def inverse(self, history, axis, vehicle, dt, prior):
        x = history[:,1]
        if not np.array_equal(history[:,0], np.arange(len(x))+history[0,0]):
            raise ValueError('nonconsecutive positions')
        v = np.diff(x)/DT_S
        # Skip the first interval because the archive lacks pre-window velocity.
        g = np.asarray([gravity(r, vehicle[j-1] if j else prior, dt)
                        for j,r in enumerate(vehicle[:-1])]) @ axis
        stride = round(dt/DT_S)
        if len(v) != len(g)*stride or not np.array_equal(history[::stride,0],vehicle[:,0]*stride):
            raise ValueError('nonmatching motion and acceleration')
        f = self.mass*(np.diff(v)/DT_S - np.repeat(g,stride)[1:])
        f += self.k*(x[1:-1]-self.rest) + self.c*v[1:]
        low, high = self.bounds
        valid = (x[1:-1]>low) & (x[1:-1]<high)
        return history[1:-1,0], f, valid

    def validate(self, history, axis, vehicle, dt, prior, start_mm):
        raw = np.asarray(self.rows)
        self.rows.clear()
        trace = np.vstack([[history[0,0],start_mm], np.column_stack((raw[:,0]+1,raw[:,1]))])
        t,force,valid = self.inverse(trace,axis,vehicle,dt,prior)
        if not np.array_equal(t,raw[1:,0]) or not np.isfinite(raw).all():
            raise ArithmeticError('misaligned step force')
        # Include observed residuals. A sign ruling requires the negative
        # peak to survive BOTH cross-checks, away from travel stops.
        fx,fy,fz,generalized = raw[1:,2:].T
        eps = float(np.max(abs(force[valid]-fx[valid])))
        orientation = float(np.max(abs(fx[valid]-generalized[valid])))
        magnitude = np.hypot(fy,fz)
        residual = max(eps,orientation)
        pull = valid & (fx < -residual) & (force < 0) & (generalized < 0)
        intervals = np.diff(np.r_[0,pull.view(np.int8),0])
        starts,ends = np.flatnonzero(intervals>0), np.flatnonzero(intervals<0)
        i = np.argmin(np.where(valid,fx,np.inf))
        return dict(**summarize(t,fx,valid),
                    max_position_error_mm=float(abs(trace[:,1]-history[:,1]).max()),
                    max_inverse_disagreement=eps, max_projection_disagreement=orientation,
                    pull_ticks=int(pull.sum()), longest_pull_s=float(max(ends-starts,default=0)*DT_S),
                    force_at_most_negative=raw[i+1,2:5].tolist(),
                    peak_shear=float(magnitude[valid].max()),
                    peak_norm=float(np.hypot(magnitude[valid],fx[valid]).max()),
                    absent_unilateral_solution=bool(pull.any()))


def run():
    root = Path('resources')
    root.mkdir(exist_ok=True)
    rig = body(source_body(root),0.,throttle_damping='critical',throttle_axis='grip')
    reader = Reaction(rig)
    result = dict(archive=PAD,dt_s=DT_S,mass=reader.mass,k=reader.k,c=reader.c,
                  reference_mm=reader.rest,travel_mm=reader.bounds.tolist(),
                  solver=mj.__version__,units='MuJoCo model force and seconds',
                  inverse={}, measured={})
    with read_archive(PAD) as z:
        for name in sorted(n for n in z.namelist() if n.startswith('grip-') and n.endswith('/axes.json')):
            chem = name.split('/')[0].split('-',1)[1]
            axis = np.asarray(json.loads(z.read(name))['grip']['axis'])
            trial = 'display-'+chem+'/'
            info = json.loads(z.read(trial+'display.json'))
            if (info['body_fields']!=list(BODY) or info['vehicle_fields']!=list(CRAFT)
                    or info['context']['condition']!='sham-'+chem):
                raise ValueError('different motor or physical observation')
            dt = info['context']['vehicle_dt_s']
            result['inverse'][chem] = {}
            with np.load(BytesIO(z.read(name[:-4]+'npz')),allow_pickle=False) as original:
                previous = None
                for branch in ('wait','display','dark','no_more_left_events'):
                    key = 'display' if branch=='no_more_left_events' else branch
                    with np.load(BytesIO(z.read(trial+key+'.npz')),allow_pickle=False) as rec:
                        vehicle = rec['vehicle']
                        path = original['grip_'+branch]
                        vals = reader.inverse(path,axis,vehicle,dt,previous)
                        result['inverse'][chem][branch] = summarize(*vals)
                        if chem=='no_current' and branch in ('wait','display'):
                            start_mm = rig.observe().throttle_mm
                            replay_recorded(rig,rec['body'],vehicle,dt,prior=previous,observe=reader.record)
                            row = reader.validate(path,rig._data.xaxis[reader.j],vehicle,dt,previous,start_mm)
                            result['measured'][branch] = row
                            print('MEASURED',branch,json.dumps(row,allow_nan=False),flush=True)
                        if branch=='wait':
                            previous = vehicle[-2].copy()
    if not result['measured']:
        raise ValueError('missing same-profile observation')
    print('LOADS',json.dumps(result,allow_nan=False))
    Path('grip_loads.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    run()
