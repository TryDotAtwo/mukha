"""Same held-muscle histories, poses, and instrument mounts across passive laws."""
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZipFile

import mujoco as mj
import numpy as np

from .cockpit import _RIGHT_KNEE_LANDMARKS
from .foreleg_census import MECHANICAL
from .mirrored_foreleg_replay import replay,MANIFEST,prepare_passive_pitch_start
from .registered_gaze import XML


def measure(body):
    """Cross-check against the independently transformed Cartesian landmarks."""
    s=body.t1_spring
    m=body.model
    d=body.render_data()
    f,t,y=[d.xpos[m.body(n).id] for n in _RIGHT_KNEE_LANDMARKS]
    a,b=t-f,y-t
    normal=np.cross(a,b)
    mag=np.linalg.norm(normal)
    psi=math.atan2(mag,float(a@b))
    j=float(d.xaxis[s.joint]@(normal/mag))
    expected=s.k*(s.neutral-psi)*j
    observed=s.moment(d.qpos[s.position])
    if (expected*observed<=0. or d.qfrc_applied[s.dof]!=0. or
            not np.all(m.actuator_biastype[s.actuators]==mj.mjtBias.mjBIAS_NONE)):
        raise ArithmeticError('invalid passive replacement')
    return dict(psi_deg=math.degrees(psi),landmark_moment=float(expected),
                hinge_moment=float(observed),absolute_error=float(abs(observed-expected)))


def metrics(p,c):
    return dict(opening_range_deg=np.degrees([p[:,3].min(),p[:,3].max()]).tolist(),
                peak_forces=p[:,4:6].max(0).tolist(),
                loaded_samples=(p[:,4:6]>0).sum(0).tolist(),
                pitch_range=[float(c[:,1].min()),float(c[:,1].max())],
                first_command=float(c[0,1]),final_pitch_deg=float(np.degrees(c[-1,2])))


class Settlement:
    """Read the current mesh from the ordinary assembly, before motor activity."""
    def __init__(self):
        self.rows=[]

    def __call__(self,body,pose):
        from .t1_fork_setup import bounds
        m=body.model
        if not self.rows:
            self.foot=m.geom('RFTarsus5_geom').id
            i=m.geom_dataid[self.foot]
            base=m.mesh_vertadr[i]
            self.verts=m.mesh_vert[base:base+m.mesh_vertnum[i]].astype(float)
            self.pads=[m.geom(n).id for n in ('stick_handle','stick_fork_back')]
            self.mount=m.body('cockpit_stick').pos.tolist()
        d=body._view
        self.rows.append([pose.right_knee_opening_rad,pose.controls.pitch,
                          *map(sum,pose.pitch_contact_normal_force_model_units),
                          *bounds(m,d,self.foot,self.verts,self.pads[0],1),
                          *bounds(m,d,self.foot,self.verts,self.pads[1],-1)])

    def summarize(self):
        from .t1_fork_setup import describe,SETTLE_TICKS,DT_S
        z=np.asarray(self.rows)
        if z.shape!=(SETTLE_TICKS+1,20) or not np.isfinite(z).all():
            raise ValueError('incomplete settlement')
        return dict(pivot_mm=self.mount,dt_s=DT_S,
                    opening_deg=np.degrees(z[[0,-1],0]).tolist(),
                    command_range=[float(z[:,1].min()),float(z[:,1].max())],
                    front=describe(z[:,4:12],z[:,2]),rear=describe(z[:,12:20],z[:,3]))


def run(archive,resources,out,*,continuous=False):
    if sha256(archive.read_bytes()).hexdigest()!=MECHANICAL[1]:
        raise ValueError('changed history')
    xml=resources/'flymimic/assets/models'/XML
    out.mkdir(exist_ok=True)
    report=dict(archive=MECHANICAL,engine=mj.__version__,live_neural=False,
                held=True,physiology_validated=False,cases={})
    with ZipFile(archive) as z:
        meta=json.loads(z.read('mirrored-foreleg/muscle.json'))
        inputs=np.load(BytesIO(z.read('mirrored-foreleg/muscle.npz')),allow_pickle=False)
    resume_required=True
    mount=None
    for name,info in meta['cases'].items():
        if not name.endswith('_linked'):
            continue
        tilt=info['angle_deg']
        act=inputs[name+'_recorded_body'][:,1:3]
        if np.any(act[:,1]) or not np.any(act[:,0]):
            raise ArithmeticError('expected nonempty pure extensor history')
        case=report['cases'][name]=dict(tilt=tilt,ticks=len(act)-1)
        t0=int(np.flatnonzero(act[:,0])[0])
        case['first_excitation_tick']=t0
        laws=('published-continuous',) if continuous else ('source','published-median')
        for law in laws:
            watcher=Settlement() if continuous else None
            dest=out/(name+'-'+law+'.npz')
            body=prepare_passive_pitch_start(xml,MANIFEST,tilt,
                right_knee_model='mirrored_muscles',muscle_step='held',t1_passive=law,on_settle=watcher)
            start=body.snapshot()
            if continuous:
                if mount is None:
                    mount=body.model_identity
                elif mount!=body.model_identity:
                    raise ArithmeticError('tilt-dependent mounting')
                case['stationary_check']=measure(body)
                case['assembly']=watcher.summarize()
                report['reference_binding']=body.t1_spring.binding
            elif law=='source':
                baseline=body.model
                original=start
            else:
                for field in ('body_pos','body_quat','geom_pos','geom_size','geom_quat','jnt_pos',
                              'jnt_axis','actuator_gainprm','actuator_dynprm','dof_damping','dof_armature'):
                    if not np.array_equal(getattr(baseline,field),getattr(body.model,field)):
                        raise ArithmeticError(('changed hardware',field))
                try:
                    body.restore(original)
                except ValueError as error:
                    if 'another model' not in str(error):raise
                else:
                    raise ArithmeticError('accepted a state from another law')
                case['stationary_check']=measure(body)
                report['reference_binding']=body.t1_spring.binding
            saved=dict(model=body.model_identity)
            arrays={'setup':np.asarray(watcher.rows)} if continuous else {}
            for branch,u in (('silent',np.zeros_like(act)),('recorded',act)):
                body.restore(start)
                resume=resume_required and law!='source' and branch=='recorded'
                if dest.is_file():
                    with np.load(dest,allow_pickle=False) as f:
                        if f['model'].item()!=body.model_identity or resume and not bool(f['restart']):
                            raise ValueError('stale mechanical result')
                        p,c=f[branch+'_body'],f[branch+'_craft']
                else:
                    p,c=replay(body,tilt,u,resume=resume)
                if resume:
                    resume_required=False
                    saved['restart_equal']=True
                if not np.array_equal(p[:,1:3],u):
                    raise ArithmeticError('input changed')
                arrays[branch+'_body']=p
                arrays[branch+'_craft']=c
                saved[branch]=metrics(p,c)
                if branch=='silent':
                    off=c
                    continue
                if not np.array_equal(p[:t0],arrays['silent_body'][:t0]):
                    raise ArithmeticError('difference before intervention')
                delta=c[:,1]-off[:,1]
                i=int(np.argmax(np.abs(delta)))
                saved['extreme_applied_delta']=float(delta[i])
                saved['first_changed_step']=int(c[np.flatnonzero(delta)[0],0]) if np.any(delta) else None
                saved['same_start']=True
            case[law]=saved
            if not dest.exists():
                np.savez_compressed(dest,model=body.model_identity,
                    restart=saved.get('restart_equal',False),**arrays)
            print('PHYSICAL',name,law,saved['extreme_applied_delta'],flush=True)
    if resume_required:
        raise ValueError('no active restart')
    (out/'summary.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    from argparse import ArgumentParser
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('archive',type=Path)
    cli.add_argument('resources',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--continuous',action='store_true',
                     help='Only the prespecified continuous-law assembly, no baseline rerun')
    run(**vars(cli.parse_args()))
