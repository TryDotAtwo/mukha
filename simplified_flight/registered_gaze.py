"""Which visible cockpit columns survive the R1-6 selection?

Use an all-column optical census as a counterfactual only. The motion
experiment sees exactly the actual registered cells. Commanded neck
torques are physical visibility controls, never a learned action.
"""
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import mujoco
import numpy as np

from .binocular_gaze_envelope import (DURATION_TICKS, FLOOR_MV, reached_gazes,
                                       panel_component)
from .binocular_reafference_check import WindowBlocked, fly_prefix
from .column_rays import read_map, SOURCE
from .flight_vision import FlightVision, _EyeSampler
from .retinal_vertical import (ARMS, GRAPH_ID, TOLERANCE, camera, pitch_exposures, published,
                               reference)
from .resident_ort_pilot import AdaptedFlightVision
from .right_pitch_train_check import _cockpit


ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/'reports/flymimic_public_restore.json'
XML='best_combined_cvt3.xml'


def source_body(root):
    """Only the public source XML and its named STL files are inputs."""
    data=json.loads(MANIFEST.read_text(encoding='utf8'))
    files={}
    for row in data['files']:
        rel=PurePosixPath(row['path']).relative_to('data/reference/flymimic')
        if rel.name==XML or rel.suffix=='.stl':
            if rel.is_absolute() or '..' in rel.parts:
                raise ValueError(rel)
            files[rel]=row['bytes']
    with urlopen('https://codeload.github.com/gizemozd/FlyMimic/tar.gz/'+data['commit'],
                 timeout=120) as raw,tarfile.open(fileobj=raw,mode='r|gz') as archive:
        for member in archive:
            rel=PurePosixPath(*PurePosixPath(member.name).parts[1:])
            if rel not in files:
                continue
            if not member.isfile() or files.pop(rel)!=member.size:
                raise ValueError('public model member '+str(rel))
            dest=root/rel
            dest.parent.mkdir(exist_ok=True,parents=True)
            with archive.extractfile(member) as src,dest.open('xb') as f:
                f.write(src.read())
            if not files:
                break
    if files:
        raise ValueError(('missing public model files',list(files)[:2]))
    # Cockpit checks the XML and each referenced mesh against the hashes.
    return root/'flymimic/assets/models'/XML


def restore_body(root):
    return _cockpit(source_body(root),MANIFEST,True,True)


def project_all(rays,image_shape):
    result={}
    for side in ('L','R'):
        keys=sorted(k for k in rays if k[0]==side)
        x,y,z=np.array([rays[k] for k in keys]).T
        angles=np.rad2deg(np.array([np.arctan2(y,x),np.arctan2(z,np.hypot(x,y))]).T)
        result[side]=keys,angles,_EyeSampler(angles,image_shape)
    return result


def atlas_metrics(anat,atlas,vision,scenes,covered,gain):
    """Count one contribution per column, then per original receptor.

    'Exterior' and 'panel' are contrasts evaluated at identical pose,
    with a blocked window as the intervention. A changed RGB pixel may
    share interpolation weights with an unchanged one at the boundary.
    """
    panels=[[panel_component(scenes[0][t],f,covered[0][t],covered[i][t])
             for t,f in enumerate(arm)] for i,arm in enumerate(scenes)]
    r16=[anat.receptors[int(x)] for x in vision.body_ids]
    lookup={}
    for cell,k in anat.hexes.items():
        family=anat.kind[cell]
        if k is not None and family in ('L1','L2','L3'):
            lookup.setdefault(k,set()).add(family)
    report={}
    traces={}
    for side,attribute,mask in [('L','left_rgb',vision._left),('R','right_rgb',vision._right)]:
        keys,angles,sampler=atlas[side]
        where={k:j for j,k in enumerate(keys)}
        selected=[where[k] for k in r16 if k[0]==side and k in where]
        amount=np.bincount(selected,minlength=len(keys))
        if int(amount.sum())!=int(np.sum(vision._known & mask)):
            raise ValueError('retinal binding')
        lamina=np.array([{'L1','L2'}<=lookup.get(k,set()) for k in keys])
        def sample(seq):
            return np.array([[sampler.sample(getattr(f,attribute))*vision.drive_max_mv
                              for f in arm] for arm in seq])
        full=sample(scenes)
        panel=sample(panels)
        drive=gain*(full[1:]-full[0])
        p=gain*(panel[1:]-full[0])
        external=drive-p
        eye={}
        for tag,signal in [('full',drive),('window',external),('panel',p)]:
            hit=np.max(abs(signal),axis=1)>FLOOR_MV
            merged=np.vstack([hit,hit.all(0)])
            eye[tag]=dict(all_columns=merged.sum(1).tolist(),
                          with_l1_l2=(merged & lamina).sum(1).tolist(),
                          with_r16=(merged & (amount>0)).sum(1).tolist(),
                          r16=(merged@amount).tolist())
        eye['different_signs_r16']=int((np.max(abs(drive[0]-drive[1]),axis=0)>FLOOR_MV)@amount)
        eye['any_nonzero_r16']=(np.any(drive!=0.,axis=1)@amount).tolist()
        report[side]=eye
        traces[side]=dict(angles=angles,amount=amount,window=external,panel=p,full=drive)
    return report,traces


def compare_input(scenes,opt,vision):
    """Validate the actual consumer, including projection order and full held input."""
    path,=Path('recorded').rglob('mcns.npz')
    projector=AdaptedFlightVision(vision,scenes[0][0],
                baseline_scope=opt['projector']['baseline_scope'],
                contrast_gain=opt['projector']['contrast_gain'])
    errors={}
    with np.load(path,allow_pickle=False) as parent:
        if not np.array_equal(parent['retina'],vision.body_ids) or not np.array_equal(
                parent['mapped'],vision._known):
            raise ValueError('different input ordering or column mask')
        for name,movie in zip(ARMS,scenes,strict=True):
            drive=np.array([projector.project(f)[1] for f in movie])
            target=parent[name+'_drive']
            if (drive.dtype!=target.dtype or drive.shape!=target.shape):
                raise ValueError(('different input layout',name))
            delta=abs(drive-target)
            i,j=np.unravel_index(delta.argmax(),delta.shape)
            if not delta[i,j]<=TOLERANCE:
                raise ValueError(('input disagreement',name,int(movie[i].tick),int(vision.body_ids[j]),
                                  float(target[i,j]),float(drive[i,j])))
            errors[name]=dict(shape=list(drive.shape),max_abs_error_mv=float(delta[i,j]))
    print('PROJECTED_INPUT',json.dumps(errors),flush=True)
    return errors


def measure(opt,frames,pose,center,anat,atlas,vision,*,original):
    geometry={**opt,'camera_origin_mm':[p.position_mm for p in pose],
              'camera_rotation':[p.rotation for p in pose],'optical_center_mm':list(center)}
    blocked=WindowBlocked(center)
    # Replay the exact launch schedule and neutral control in this eye pose.
    scenes=pitch_exposures(geometry,frames,check_parent=original)
    covered=pitch_exposures(geometry,frames,check_parent=False,optics_override=blocked)
    checks=compare_input(scenes,opt,vision) if original else None
    return (*atlas_metrics(anat,atlas,vision,scenes,covered,opt['projector']['contrast_gain']),checks)


def draw(poses,output):
    """Plot the actual distribution and exposure changes. No motor inference."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    paper='#faf9f4'
    dark='#192f39'
    ink='#58717c'
    fig,axes=plt.subplots(2,2,figsize=(13.4,7.7),facecolor=paper)
    fig.subplots_adjust(left=.066,right=.974,bottom=.169,top=.803,hspace=.32,wspace=.125)
    fig.text(.066,.927,'Что видят глаза при наклоне кабины',size=23,color=dark,weight='bold')
    fig.text(.066,.873,'Одна точка на колонку. Сравнение с неподвижной кабиной при той же позе головы, наклон ±8°.',size=12,color=ink)
    names=['Исходная поза','Заданный поворот головы влево']
    legend=[('вне выбранного входа','#d7ddde'),('R1–6 без изменения','#658290'),
            ('иллюминатор','#07896f'),('приборная панель','#d26336'),('оба источника','#843a9c')]
    for row,key in enumerate(('original','yaw_left')):
        for col,side in enumerate(('L','R')):
            ax=axes[row,col]
            data=poses[key][side]
            lon,elev=data['angles'].T
            eligible=data['amount']>0
            window=np.max(abs(data['window']),axis=(0,1))>FLOOR_MV
            panel=np.max(abs(data['panel']),axis=(0,1))>FLOOR_MV
            mask=np.where(eligible,1+window.astype(int)+2*panel.astype(int),0)
            for i,(_,color) in enumerate(legend):
                use=mask==i
                ax.scatter(lon[use],elev[use],s=9 if i<=1 else 22,lw=0,c=color,zorder=i+2)
            ax.set(xlim=(-180,180),ylim=(-90,90),xticks=np.arange(-180,181,60),yticks=(-60,0,60))
            ax.set_facecolor('#ffffff')
            for spine in ax.spines.values():
                spine.set_color('#d3dcdd')
            ax.set_axisbelow(True)
            ax.grid(color='#edf1ef',linewidth=.8)
            ax.tick_params(colors=ink,length=0,labelsize=9,pad=5)
            ax.axvline(0,c='#b7c8cf',lw=1)
            eye='левый глаз' if side=='L' else 'правый глаз'
            ax.set_title(f'{names[row]} · {eye}',loc='left',fontsize=12,color=dark,pad=8)
            if not col:
                ax.set_ylabel('Высота, °',color=ink)
            if row:
                ax.set_xlabel('Азимут, °     ·     0° прямо',color=ink)
    icons=[Line2D([0],[0],marker='o',color='none',markeredgecolor='none',
                  markerfacecolor=c,markersize=8,label=k) for k,c in legend]
    fig.legend(handles=icons,loc='lower left',bbox_to_anchor=(.052,.057),frameon=False,
               ncol=5,labelcolor=dark,columnspacing=1.25,handletextpad=.3,fontsize=10)
    fig.text(.066,.028,'Проекция Eyemap Archive · Arthur Zhao / Reiser Lab · CC BY-SA 4.0   /   MaleCNS v1.0   /   Опыт с заданными движениями шеи',size=9,color=ink)
    fig.savefig(output/'gaze.png',dpi=140)
    plt.close(fig)


def run(root,output):
    anat,_,paths,endpoints=published(root)
    opt,_,frames,*_=reference(paths,endpoints)
    vision=FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    atlas=project_all(read_map(),vision.image_shape)
    optics,pose=camera(opt)
    old=json.loads((ROOT/'remote_work/flight_vertical_20261226/ray_transfer.json').read_text())
    # Unknown columns are tuples in memory and arrays on the wire.
    actual=json.loads(json.dumps(vision.metadata()['registration'],allow_nan=False))
    if vision.registration_configuration(actual)!=vision.registration_configuration(old['registration']):
        raise ValueError('changed source or selection')
    previous=vision.metadata()
    previous['registration']=old['registration']
    if sha256(json.dumps(previous,sort_keys=True).encode()).hexdigest()!=old['vision_identity']:
        raise ValueError('non-summary field of the original calibration changed')
    changes={}
    for side,spec in actual['coverage'].items():
        for k,v in spec.items():
            ref=old['registration']['coverage'][side][k]
            if v!=ref:
                changes[side+'_'+k]=[ref,v]
    print('ANGLE_STATS',json.dumps(changes),flush=True)
    evidence={}
    report=dict(graph=GRAPH_ID,mujoco=mujoco.__version__,atlas=SOURCE,license='CC BY-SA 4.0',
                order=['positive','negative','both arms'],window='above floor on at least one exposure',
                floor_mv=FLOOR_MV,arm_order=ARMS,poses=evidence,learned_gaze=False)
    output.mkdir(exist_ok=True)
    report.update(eye_identity=vision.identity,angle_summary_changes=changes)
    images={}
    def save(name,pose,center,state=None,motor=None):
        info,scenes,checks=measure(opt,frames,pose,center,anat,atlas,vision,original=name=='original')
        entry=dict(eyes=info,neck_rad=list(state.neck_rad) if state is not None else opt['fixed_neck_rad'],
                   command=[motor.neck_yaw,motor.neck_pitch] if motor is not None else None,
                   origin=[p.position_mm for p in pose],rotation=[p.rotation for p in pose])
        if name=='original':
            report['projection_comparison']=checks
            actual=np.stack([r['any_nonzero_r16'] for r in info.values()],axis=1)
            target=old['profiles']['mcns']['retina']
            if not np.array_equal(actual,[target['positive'],target['negative']]):
                raise ValueError(('unmatched original exposure',actual.tolist(),target))
        if name in ('original','yaw_left'):
            images[name]=scenes
        evidence[name]=entry
        print('GAZE',name,json.dumps(entry),flush=True)
        (output/'gaze.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')

    save('original',pose,optics.center)
    actor=restore_body(root)
    flight,_,settled=fly_prefix(actor,np.load(root/'body_ids.npy',allow_pickle=False))
    start=actor.observe()
    errors=[np.max(abs(np.array(a.rotation)-np.array(b.rotation))) for a,b in
            zip(pose,(start.left_eye,start.right_eye),strict=True)]
    distance=[np.linalg.norm(np.array(a.position_mm)-b.position_mm) for a,b in
              zip(pose,(start.left_eye,start.right_eye),strict=True)]
    report['body']=dict(model_identity=settled.body.model_identity,
         same_model=settled.body.model_identity==opt['cockpit_model_identity'],
         max_rotation_error=float(max(errors)),max_distance_mm=float(max(distance)),
         initial_tick=settled.body.tick,neck_pulse_ticks=DURATION_TICKS)
    print('GAZE_BODY',json.dumps(report['body']),flush=True)
    for name,cmd,state in reached_gazes(actor,settled.body,settled.effective_gravity_mm_s2):
        save(name,(state.left_eye,state.right_eye),flight.optics.center,state,cmd)
    draw(images,output)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('vertical'))
