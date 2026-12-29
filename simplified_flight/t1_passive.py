"""Static, zero-velocity torque balance of the ordinary mirrored right T1 knee.

The reader works on the published vector elements. No figure pixel is
chosen using a model output. The mechanical task imports MuJoCo separately.
"""
from hashlib import sha256
from itertools import product
import json
from math import degrees, radians
from pathlib import Path
import sys

PAPER='82a6e72adb90e7f1c433d96da9685c1d382a581b26eb0ba065aaa57e8a1a54e8'
SOURCE='https://pmc-oa-opendata.s3.amazonaws.com/PMC12324252.2/PMC12324252.2.pdf'
TABLE_MNM_PER_DEG=1.7e-8
# Extent about rest described in the Discussion of the measured spring.
EXTENT_DEG=40.
# NeuroMechFly base units of g, mm, s. 1 model torque unit in N m.
TORQUE_SI=1.e-3*(1.e-3)**2
# Nominal extra mass, tibia and tarsus lengths in Table 2 (micrometres).
WEIGHT_KG=.19e-6
G_SI=9.80665
REACH_M=(452.4+571.4)*1e-6


def figure(path):
    import pymupdf
    if sha256(path.read_bytes()).hexdigest()!=PAPER:
        raise ValueError('use version 2 of the PMC manuscript')
    doc=pymupdf.open(path)
    # Page 42, Fig 3C. Each set of indices identifies the zero tick,
    # last labelled tick and the lower, median, upper horizontal strokes
    # of the third category in the prothoracic panel. Plot y increases down.
    lines=doc[41].get_drawings()
    def at(i):
        p=lines[i]
        if len(p['items'])!=1 or p['items'][0][0]!='l' or p['rect'].height:
            raise ValueError(('expected horizontal stroke',i))
        return float(p['rect'].y0),float(p['width'])/2
    def triplet(a,b,full,ids):
        (zero,d0),(top,d1)=at(a),at(b)
        def value(i):
            y,dy=at(i)
            bounds=[full*(z-p)/(z-t) for z,t,p in product((zero-d0,zero+d0),
                       (top-d1,top+d1),(y-dy,y+dy))]
            return dict(value=full*(zero-y)/(zero-top),range=[min(bounds),max(bounds)],
                        stroke=i,y_pt=y)
        lo,mid,hi=map(value,ids)
        if not lo['value']<mid['value']<hi['value']:
            raise ValueError('inconsistent panel order')
        return dict(lower=lo,median=mid,upper=hi,ticks=[zero,top],full=full)
    k=triplet(355,358,1.5e-7,[407,406,405])
    psi=triplet(433,435,200.,[479,478,477])
    return dict(source=SOURCE,sha256=PAPER,page=42,renderer=pymupdf.__version__,n=9,
                angle_deg=psi,stiffness_mNm_per_deg=k,
                table_mNm_per_deg=TABLE_MNM_PER_DEG,
                nominal_mass_max_moment_Nm=WEIGHT_KG*G_SI*REACH_M,
                # Compare the manuscript's own 10 degree illustration.
                moment_10deg_Nm_if_mNm=10*TABLE_MNM_PER_DEG*1e-3,
                moment_10deg_Nm_if_Nm=10*TABLE_MNM_PER_DEG)


def angle_probe(root):
    import mujoco as mj
    import numpy as np
    from scipy.optimize import brentq
    from .cockpit import _RIGHT_KNEE,_RIGHT_KNEE_LANDMARKS,knee_opening
    from .registered_gaze import MANIFEST,XML
    from .passive_pitch_contact_check import _cockpit
    rig=_cockpit(root/'flymimic/assets/models'/XML,MANIFEST,0.,
                 right_knee_model='mirrored_muscles',stick_contact=False,muscle_step='held')
    m=rig.model
    d=mj.MjData(m)
    # The cockpit deletes the XML keyframes when it inserts its joints.
    # Read the mirrored source key before that edit and join by name.
    import xml.etree.ElementTree as ET
    from .mirrored_foreleg import bilateral
    from .cockpit import _source_assets
    xml=root/'flymimic/assets/models'/XML
    tree=ET.fromstring(xml.read_bytes())
    assets=_source_assets(xml,tree,MANIFEST)
    bilateral(tree)
    author=mj.MjModel.from_xml_string(ET.tostring(tree,encoding='unicode'),assets)
    saved=mj.MjData(author)
    mj.mj_resetDataKeyframe(author,saved,author.key('default-pose').id)
    for j in range(author.njnt):
        name=author.joint(j).name
        d.joint(name).qpos[:]=saved.joint(j).qpos
    m.opt.gravity.fill(0.)
    d.qvel.fill(0.)
    d.ctrl.fill(0.)
    ji=m.joint(_RIGHT_KNEE).id
    dof=m.jnt_dofadr[ji]
    addr=m.jnt_qposadr[ji]
    limits=tuple(map(float,m.jnt_range[ji]))
    landmarks=[m.body(n).id for n in _RIGHT_KNEE_LANDMARKS]
    if m.jnt_type[ji]!=mj.mjtJoint.mjJNT_HINGE or not m.jnt_limited[ji]:
        raise ValueError('expected single bounded knee hinge')
    def pose(q):
        d.qpos[addr]=q
        mj.mj_forward(m,d)
        f,k,t=d.xpos[landmarks]
        a,b=k-f,t-k
        axis=np.cross(a,b)
        # In radians d psi / d q = h . (F x Ti) / |F x Ti|.
        jac=float(d.xaxis[ji]@axis/np.linalg.norm(axis))
        return knee_opening(a,b),jac
    angles=[float(degrees(pose(q)[0])) for q in limits]
    def read(theta,flip,act):
        psi=radians(180.-theta if flip else theta)
        d.act.fill(act)
        if not min(angles)<=degrees(psi)<=max(angles):
            return dict(angle_deg=theta,supported=False)
        q=brentq(lambda x:pose(x)[0]-psi,*limits)
        _,jac=pose(q)
        if flip:
            jac=-jac
        u=float(d.qfrc_actuator[dof])
        j=float(d.qfrc_passive[dof])
        if not np.isfinite([u,j,jac]).all() or not jac:
            raise ValueError('undefined virtual work')
        torque=(u+j)/jac
        return dict(angle_deg=theta,supported=True,q_rad=q,jacobian=jac,
               passive_hinge=j,muscle_hinge=u,internal_nNm=torque*TORQUE_SI*1e9,
               muscle_force_uN={m.actuator(int(i)).name:float(d.actuator_force[i])
                                for i in rig._right_muscles})

    return read,dict(body=rig.model_identity,mujoco=mj.__version__,
        torque_unit_Nm=TORQUE_SI,hinge_range=limits,forward_angles_deg=angles,
        hinge_stiffness=float(m.jnt_stiffness[ji]),body_mass_g={
            n:float(m.body_mass[i]) for n,i in zip(_RIGHT_KNEE_LANDMARKS,landmarks)})


def compare(source,root):
    from scipy.optimize import brentq
    from .cockpit import _MUSCLE_REST
    if source['sha256']!=PAPER:
        raise ValueError('source identity')
    read,model=angle_probe(root)
    def condition(flip,act):
        angle=source['angle_deg']
        k=source['stiffness_mNm_per_deg']
        def stiffness(lo,hi):
            # Internal torque in nN m. Report positive restoring slopes.
            return 1e-6*(lo['internal_nNm']-hi['internal_nNm'])/(hi['angle_deg']-lo['angle_deg'])
        lo,mid,hi=[read(angle[key]['value'],flip,act) for key in ('lower','median','upper')]
        res=dict(activation=act,angle='opening' if flip else 'forward',samples=[lo,mid,hi])
        if not all(v['supported'] for v in res['samples']):
            res['status']='missing_angle'
            return res
        stab=lo['internal_nNm']>0>hi['internal_nNm']
        res['opposed']=stab
        if stab:
            def force(v):return read(v,flip,act)['internal_nNm']
            res['equilibrium_deg']=brentq(force,lo['angle_deg'],hi['angle_deg'])
        s=stiffness(lo,hi)
        res['secant_mNm_per_deg']=s
        res['ratio_to_table']=s/TABLE_MNM_PER_DEG
        res['status']='within_box' if k['lower']['value']<=s<=k['upper']['value'] else 'outside_box'
        # Endpoint cases are sensitivity observations, not a bound on a
        # continuous nonlinear function or CI for unobserved individuals.
        checks=[]
        for l,h in product(angle['lower']['range'],angle['upper']['range']):
            a,b=read(l,flip,act),read(h,flip,act)
            if a['supported'] and b['supported']:
                checks.append(dict(lower=l,upper=h,secant=stiffness(a,b),
                                   opposed=a['internal_nNm']>0>b['internal_nNm']))
        res['stroke_corners']=checks
        return res
    results=[condition(flip,act) for flip in (False,True) for act in (0.,_MUSCLE_REST)]
    return dict(measurement=source,**model,observations=results,
                active_force_inferred=False,physiology_validated=False)


if __name__=='__main__':
    action,path=sys.argv[1:3]
    if action=='figure':
        result=figure(Path(path))
    elif action=='body':
        result=compare(json.loads(Path(path).read_text()),Path(sys.argv[3]))
    else:
        raise ValueError('figure <PDF> or body <figure.json> <resources>')
    print(json.dumps(result,allow_nan=False,indent=2))
