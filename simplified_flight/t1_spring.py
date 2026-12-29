"""A right T1 passive spring, conditional on the population reference in Fig 3C.

Mounting is independent of the force law. No world state, sensed error
or action enters the force law. Use the derivative of the segment angle,
not an additional spring in the existing hinge coordinate.
"""
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from .t1_passive import PAPER,TORQUE_SI,TABLE_MNM_PER_DEG,EXTENT_DEG


class CohortSpring:
    def __init__(self,m):
        from .cockpit import _RIGHT_KNEE,_RIGHT_KNEE_LANDMARKS
        data=json.loads((Path(__file__).resolve().parents[1]/'reports/t1_passive.json').read_text())
        source=data['measurement']
        if (source['sha256']!=PAPER or source['table_mNm_per_deg']!=TABLE_MNM_PER_DEG
                or data['torque_unit_Nm']!=TORQUE_SI):
            raise ValueError('inconsistent static reference')
        self.neutral=math.radians(source['angle_deg']['median']['value'])
        self.k=TABLE_MNM_PER_DEG*1.e-3/TORQUE_SI*math.degrees(1.)
        self.limit=math.radians(EXTENT_DEG)
        self.binding=('right-t1-forward-marginal-medians-v1',PAPER,self.neutral,self.k,self.limit)
        j=m.joint(_RIGHT_KNEE).id
        self.joint=j
        self.dof=int(m.jnt_dofadr[j])
        self.position=int(m.jnt_qposadr[j])
        self.q0=float(m.qpos0[self.position])
        f,t,foot=[m.body(name).id for name in _RIGHT_KNEE_LANDMARKS]
        if (m.jnt_type[j]!=mj.mjtJoint.mjJNT_HINGE or m.jnt_bodyid[j]!=t
                or m.body_parentid[t]!=f or m.body_parentid[foot]!=t
                or m.body_jntnum[t]!=1 or m.body_jntnum[foot]!=0
                or np.any(m.jnt_pos[j]) or m.jnt_stiffness[j]):
            raise ValueError('expected the mirrored single hinge without any extra spring')
        # With the pivot at the tibia origin, these dot products are
        # invariant to every rotation upstream of the femur.
        d=mj.MjData(m)
        mj.mj_kinematics(m,d)
        a=d.xpos[t]-d.xpos[f]
        b=d.xpos[foot]-d.xpos[t]
        a/=np.linalg.norm(a)
        b/=np.linalg.norm(b)
        h=d.xaxis[j]
        self.offset=float((a@h)*(b@h))
        self.cosine=float(a@b)-self.offset
        self.sine=float(a@np.cross(h,b))
        # The two monoarticular muscle paths cross exactly this hinge.
        # Disable only Fp, preserving gain, kinematics and activation.
        self.actuators=[]
        for name in ('RFTibia_extensor_93932','RFTibia_flex_93434'):
            i=m.actuator(name).id
            if (m.actuator_biastype[i]!=mj.mjtBias.mjBIAS_MUSCLE or
                    m.actuator_gaintype[i]!=mj.mjtGain.mjGAIN_MUSCLE or
                    m.actuator_trntype[i]!=mj.mjtTrn.mjTRN_TENDON):
                raise ValueError('unexpected muscle transmission')
            tendon=m.actuator_trnid[i,0]
            start=m.tendon_adr[tendon]
            bodies=set()
            for w in range(start,start+m.tendon_num[tendon]):
                if m.wrap_type[w]!=mj.mjtWrap.mjWRAP_SITE:
                    raise ValueError('unsupported wrapping surface')
                bodies.add(int(m.site_bodyid[m.wrap_objid[w]]))
            if bodies!={f,t}:
                raise ValueError('a passive bias spans another joint')
            self.actuators.append(i)
        m.actuator_biastype[self.actuators]=mj.mjtBias.mjBIAS_NONE

    def rest_coordinate(self,m):
        """Invert the anatomical rest angle within the physical joint limits.

        This uses only geometry. It never evaluates the spring outside the
        measured interval. An ambiguous branch needs an observed pose.
        """
        if not m.jnt_limited[self.joint]:
            raise ValueError('T1 requires anatomical hinge limits')
        lo,hi=map(float,m.jnt_range[self.joint])
        phase=self.q0+math.atan2(self.sine,self.cosine)
        amplitude=math.hypot(self.cosine,self.sine)
        target=math.cos(self.neutral)-self.offset
        if not abs(target)<amplitude:
            raise ValueError('no regular T1 rest pose')
        delta=math.acos(target/amplitude)
        solutions=[]
        for a in (phase-delta,phase+delta):
            for k in range(math.ceil((lo-a)/math.tau),math.floor((hi-a)/math.tau)+1):
                solutions.append(a+k*math.tau)
        if len(solutions)!=1 or not lo<solutions[0]<hi:
            raise ValueError('no unique interior T1 rest pose')
        return solutions[0]

    def moment(self,q):
        dq=q-self.q0
        s,c=math.sin(dq),math.cos(dq)
        z=self.offset+self.cosine*c+self.sine*s
        if not -1.<z<1.:
            raise ValueError('undefined T1 angle derivative')
        psi=math.acos(z)
        if abs(psi-self.neutral)>self.limit:
            raise ValueError(f'T1 angle {math.degrees(psi)} deg outside measured linear domain')
        jac=(self.cosine*s-self.sine*c)/math.sqrt(1.-z*z)
        # -d/dq [ k (psi(q)-psi0)^2 / 2 ]
        return self.k*(self.neutral-psi)*jac

    def install(self,d):
        if d.qfrc_applied[self.dof]!=0.:
            raise ValueError('external torque conflicts with passive knee')
        d.qfrc_applied[self.dof]=self.moment(float(d.qpos[self.position]))

    def clear(self,d):
        # No stale force or extra control channel in the snapshot.
        d.qfrc_applied[self.dof]=0.
