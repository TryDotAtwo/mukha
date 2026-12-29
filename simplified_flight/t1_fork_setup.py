"""Locate loss of a physical fork contact before neural tick zero.

Use all foot mesh vertices in each moving pad's local coordinates.
Projection gaps certify separation. Overlap in projection alone is not
a collision. A strict vertex inside the solid certifies penetration.
"""
import json
from pathlib import Path
import sys

import numpy as np
import mujoco as mj

from .passive_pitch_contact_check import (_cockpit, DT_S, MotorActivation, SETTLE_TICKS,
                                          rotation, PitchBench, GRAVITY)
from .registered_gaze import XML,MANIFEST


def bounds(m,d,foot,verts,face,side):
    center=d.geom_xpos[face]
    rot=d.geom_xmat[face].reshape(3,3)
    pos=(verts@d.geom_xmat[foot].reshape(3,3).T+(d.geom_xpos[foot]-center))@rot
    pos[:,0]*=side
    r=m.geom_size[face]
    lo,hi=pos.min(0),pos.max(0)
    gaps=np.maximum(lo-r,-r-hi)
    contact=[float(a.dist) for a in d.contact if {a.geom1,a.geom2}=={foot,face}]
    return np.array((hi[0]+r[0],lo[0]-r[0],*gaps[1:],
                    float(np.min(r-np.abs(pos),axis=1).max()),
                    min(contact,default=0.),float(len(contact)),2*r[0]))


def ranges(index):
    x=np.flatnonzero(index)
    if not len(x):
        return []
    return [[int(g[0]),int(g[-1])] for g in np.split(x,np.flatnonzero(np.diff(x)!=1)+1)]


def describe(x,force):
    inner,outer,y,z,inside,separation,contacts,thickness=x.T
    transverse=(y>0)|(z>0)
    active=ranges(force>0.)
    def first(mask):
        return int(np.flatnonzero(mask)[0]) if np.any(mask) else None
    return dict(half_space='positive towards outside',pad_thickness_mm=float(thickness[0]),
        min_contact_distance_mm=float(separation.min()),max_normal_force=float(force.max()),
        face_contact_count=int(np.count_nonzero(contacts)),loaded_count=int(np.count_nonzero(force)),
        first_loaded=active[0][0] if active else None,last_loaded=active[-1][1] if active else None,
        inside_vertex_samples=int(np.count_nonzero(inside>0.)),
        deepest_vertex_mm=float(max(0.,inside.max())),first_transverse_clear=first(transverse),
        first_beyond_outer=first(outer>0.),first_normal_overlap=first((inner>=0.)&(outer<=0.)),
        transition_ordered=dict(inside_before_first=bool(inner[0]<0),outside_after_last=bool(outer[-1]>0)),
        start_signed_distances=x[0,:4].tolist(),end_signed_distances=x[-1,:4].tolist(),
        transverse_gaps_at_exit=x[first(outer>0.),2:4].tolist() if np.any(outer>0.) else None,
        largest_per_tick_normal_change_mm=float(np.abs(np.diff(x[:,:2],axis=0)).max()))


def run(resources,out):
    parent=json.loads(Path('reports/t1_passive_replay.json').read_text())
    src=resources/'flymimic/assets/models'/XML
    summary={}
    out.mkdir(exist_ok=True)
    for name,case in parent['cases'].items():
        tilt=case['tilt']
        law='published-median'
        body=_cockpit(src,MANIFEST,0.,right_knee_model='mirrored_muscles',
                      muscle_step='held',t1_passive=law)
        if body.model_identity!=case[law]['model']:
            raise ValueError('different hardware')
        m=body.model
        foot=m.geom('RFTarsus5_geom').id
        mesh=m.geom_dataid[foot]
        base=m.mesh_vertadr[mesh]
        verts=m.mesh_vert[base:base+m.mesh_vertnum[mesh]].astype(float)
        pads=[m.geom(n).id for n in ('stick_handle','stick_fork_back')]
        gravity=rotation(PitchBench(np.radians(tilt)).state().quaternion).T@(0.,0.,-1000*GRAVITY)
        zero=MotorActivation()
        pose=body.observe()
        rows=[]
        for t in range(SETTLE_TICKS+1):
            if t:
                pose=body.step(zero,effective_gravity_mm_s2=gravity)
            d=body._view  # observe() evaluated the current coordinates here
            rows.append([pose.right_knee_opening_rad,pose.controls.pitch,
                         *map(sum,pose.pitch_contact_normal_force_model_units),
                         *bounds(m,d,foot,verts,pads[0],1),*bounds(m,d,foot,verts,pads[1],-1)])
        if pose.controls.pitch!=case[law]['silent']['first_command']:
            raise ValueError('different terminal command')
        data=np.asarray(rows)
        if not np.isfinite(data).all():
            raise ValueError('nonfinite physical state')
        np.savez_compressed(out/(name+'.npz'),path=data)
        summary[name]=dict(tilt_deg=tilt,opening_deg=np.degrees(data[[0,-1],0]).tolist(),
              command_range=[float(data[:,1].min()),float(data[:,1].max())],
              front=describe(data[:,4:12],data[:,2]),rear=describe(data[:,12:20],data[:,3]))
    evidence=dict(dt_s=DT_S,settle_ticks=SETTLE_TICKS,poses=summary,neural_steps=0,
           columns=['opening_rad','command','front_load','rear_load'],
           per_face=['nearest_inner_plane_crossing','outer_clearance','y_gap','z_gap',
                     'inside_vertex_depth','min_contact_or_zero','contacts','pad_thickness'])
    (out/'setup.json').write_text(json.dumps(evidence,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
