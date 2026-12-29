"""Falsifiable symmetric muscle hypothesis, driven only by stored activation."""
from io import BytesIO
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from .cockpit import MotorActivation, DT_S
from .embodied import EmbodiedFlight
from .passive_pitch_contact_check import prepare_passive_pitch_start
from .pitch_bench import PitchBench
from .pitch_crossed import GRAPH_ID, SUSTAINED, read_archive
from .registered_gaze import source_body, MANIFEST
from .thermal_stick import trace


class RecordedActivation:
    """A mechanical intervention. No inference, vision or feedback."""
    def __init__(self, stream):
        self.stream = stream
        self.restore(0)

    def restore(self, tick):
        self.tick = tick
        self.activation = tuple(self.stream[tick])

    def checkpoint(self):
        return self.tick

    def advance(self, tick, observation, *, induction):
        if induction or tick != self.tick:
            raise ValueError('unexpected state or induction in mechanical replay')
        self.restore(tick + 1)
        return MotorActivation(rf_tibia_extensor=self.activation[0],
                               rf_tibia_flexor=self.activation[1])


def reflect_error(body):
    # Use the left pose for both legs. This compares geometry and
    # kinematics, without any solver-driven contact transient.
    m = body.model
    d = mj.MjData(m)
    d.qpos[:] = body.render_data().qpos
    for i in range(m.njnt):
        name = m.joint(i).name
        if name.startswith('joint_LF'):
            d.joint(name.replace('LF','RF')).qpos[:] = d.joint(name).qpos
    mj.mj_forward(m, d)
    base = d.body('Thorax')
    def local(name):
        return (d.body(name).xpos-base.xpos) @ base.xmat.reshape(3,3)
    err = []
    for i in range(m.nbody):
        name = m.body(i).name
        if name.startswith(('LFCoxa','LFTrochanter','LFFemur','LFTibia','LFTarsus')):
            err.extend(abs(local(name)*[1,-1,1] - local(name.replace('LF','RF'))))
    lengths = []
    for i in range(m.ntendon):
        name = m.tendon(i).name
        if name.startswith('LF'):
            lengths.append(abs(d.ten_length[i]-d.ten_length[m.tendon(name.replace('LF','RF')).id]))
    if len(lengths)*2 != m.ntendon or not lengths:
        raise ArithmeticError('missing contralateral tendons')
    header = dict(pairs=len(lengths), max_tendon_delta_mm=float(max(lengths)),
                  max_joint_origin_delta_mm=float(max(err)))
    print('MIRROR',json.dumps(header),flush=True)
    return header


def replay(body, angle, stream, resume=False):
    bench = PitchBench(math.radians(angle))
    pilot = RecordedActivation(stream)
    run = EmbodiedFlight(bench, body, pilot, (5.,3.))
    steps, remainder = divmod(len(stream)-1, run.neural_ticks)
    if remainder:
        raise ValueError('partial plant interval')
    if not resume:
        return trace(run,steps)
    # The first plant boundary with an active motor command.
    split = int(math.ceil(np.flatnonzero(np.any(stream,axis=1))[0]/run.neural_ticks))
    first, x = trace(run, split)
    snapshot = run.checkpoint()
    second, y = trace(run, steps-split)
    run.restore(snapshot)
    restored, z = trace(run, steps-split)
    if second.tobytes()!=restored.tobytes() or y.tobytes()!=z.tobytes():
        raise ArithmeticError('physical restart changed measured samples')
    print('RESTART', angle, split, snapshot.body.tick, flush=True)
    return np.concatenate((first,second[1:])), np.concatenate((x,y))


def run():
    out, root = Path('vertical'), Path('resources')
    for folder in (out, root):
        folder.mkdir(exist_ok=True)
    xml = source_body(root)
    report = dict(parent=SUSTAINED, model='mirrored_muscles', engine=mj.__version__,
                  live_neural_simulation=False, flight_accepted=False, cases={})
    arrays = {}
    with read_archive(SUSTAINED) as archive:
        meta = json.loads(archive.read('sustained_manifest.json'))
        for folder in meta['members']:
            info = json.loads(archive.read(folder+'/live.json'))
            a = info['angle_deg']
            name = info['name']
            if info['graph']!=GRAPH_ID or info['dt_ms']!=DT_S*1000 or info['induction']:
                raise ValueError('different exposure')
            with np.load(BytesIO(archive.read(folder+'/live.npz')), allow_pickle=False) as z:
                recorded = z['posture'][:,1:3]
                old_opening = z['posture'][:,3]
            if len(recorded)!=info['end_tick']+1 or recorded[0].any() or not recorded[:,0].any() or recorded[:,1].any():
                raise ValueError('expected a nonzero extensor-only envelope')
            print('PREPARE',a,'archived opening',np.degrees([old_opening.min(),old_opening.max()]),flush=True)
            for coupled in (True,False):
                body = prepare_passive_pitch_start(xml, MANIFEST, a, stick_contact=coupled,
                          right_knee_model='mirrored_muscles',spring_reference_rad=0.)
                label = name+('_linked' if coupled else '_detached')
                if 'symmetry' not in report:
                    report['symmetry'] = reflect_error(body)
                start = body.snapshot()
                cases = report['cases'][label] = dict(model=body.model_identity, angle_deg=a)
                for mode, stream in [('silent',np.zeros_like(recorded)),('recorded',recorded),
                                     ('other_muscle',recorded[:,::-1])]:
                    body.restore(start)
                    pose, craft = replay(body, a, stream, resume=coupled and mode=='recorded')
                    if not np.array_equal(pose[:,1:3], stream):
                        raise ValueError('motor samples not presented in order')
                    if mode=='silent':
                        base, off = pose, craft
                    dc = craft[:,1]-off[:,1]
                    error = np.degrees(abs(craft[:,2])-abs(off[:,2]))
                    opening = np.degrees(pose[:,3]-base[:,3])
                    key = label+'_'+mode
                    arrays[key+'_body'] = pose
                    arrays[key+'_craft'] = craft
                    metrics = dict(activation=float(stream.max()),
                        opening_range_deg=np.degrees([pose[:,3].min(),pose[:,3].max()]).tolist(),
                        opening_change_deg=[float(opening.min()),float(opening.max())],
                        contact_peak=pose[:,4:6].max(0).tolist(),
                        applied_range=[float(craft[:,1].min()),float(craft[:,1].max())],
                        applied_delta=[float(dc.min()),float(dc.max())],
                        mean_error_change_deg=float(error.mean()),final_error_change_deg=float(error[-1]))
                    cases[mode] = metrics
                    print('MUSCLE',key,json.dumps(metrics,allow_nan=False),flush=True)
                    if not coupled and (np.any(pose[:,4:6]) or np.any(dc)):
                        raise ArithmeticError('disconnected pitch intervention changed lever')
                (out/'muscle.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/'muscle.npz', **arrays)


if __name__ == '__main__':
    run()
