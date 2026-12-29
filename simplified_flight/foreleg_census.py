"""Census and physical interventions using unchanged full-graph event journals."""
from io import BytesIO
from pathlib import Path
import json
import math

import numpy as np

from .cockpit import DT_S
from .embodied import EmbodiedFlight
from .foreleg_readout import MUSCLES, ForelegPilot, inventory, target
from .passive_pitch_contact_check import prepare_passive_pitch_start
from .pitch_bench import PitchBench
from .pitch_crossed import GRAPH_ID, SUSTAINED, read_archive
from .registered_gaze import source_body, MANIFEST
from .retinal_vertical import published
from .right_pitch_pulse_check import SilentProjection
from .thermal_stick import Recorded


MECHANICAL = ('https://github.com/TryDotAtwo/mukha/releases/download/pitch-muscle-20261229/pitch-muscle.zip',
              '6cd25d12a7ee7af081788def12fb289be3124a640a2fecf9af498944beba74a7')
SCOPES = ('tibia','group','label')


class Journal(Recorded):
    def __init__(self, anatomy, end, events):
        self.tick = 0
        self.anatomy = anatomy
        self.end = end
        self.events = events

    def bind(self, columns):
        self.columns = np.asarray(columns,dtype=np.intp)
        ids = {int(b):i for i,b in enumerate(self.anatomy.ids[self.columns])}
        self.raster = np.zeros((self.end,len(ids)),np.uint8)
        for t,b in self.events:
            if not 0<=t<self.end or self.raster[t,ids[b]]:
                raise ValueError('invalid event time or duplicate unit emission')
            self.raster[t,ids[b]]=1


def measure(sim, n):
    body, craft = [], []
    pilot = sim.pilot
    def observe(state):
        if state.tick!=pilot.circuit.tick:
            raise ValueError('recorded event and body clocks diverged')
        forces = [sum(face) for face in state.pitch_contact_normal_force_model_units]
        body.append([state.tick,*pilot.decoder.levels,state.right_knee_opening_rad,
                     *forces,state.controls.pitch,state.controls.throttle])
    observe(sim.cockpit.observe())
    for _ in range(n):
        vehicle,_ = sim.advance(observe_body_step=observe)
        if (vehicle.applied[1], vehicle.applied[0])!=tuple(body[-1-sim.neural_ticks][-2:]):
            raise ArithmeticError('applied inputs differ from last measured boundary')
        craft.append([vehicle.tick, vehicle.applied[1], sim.plant.pitch_rad, vehicle.applied[0]])
    return np.array(body),np.array(craft)


def run():
    rows = inventory()
    out, root = Path('vertical'), Path('resources')
    for d in (out,root):
        d.mkdir(exist_ok=True)
    report = dict(source=SUSTAINED, mechanical=MECHANICAL, graph=GRAPH_ID,
        frame='archived events without sensory feedback or induction',
        body_fields=['tick',*MUSCLES,'opening_rad','front','rear','pitch','throttle'],
        vehicle_fields=['step','applied_pitch','pitch_rad','sampled_throttle'],
        cells={}, trials={})
    for b,r in sorted(rows.items()):
        report['cells'][b] = dict(source=r['source_type_label'],side=r['somaSide'],
            evidence=r['curated_evidence_status'],projection={s:target(r,s) for s in SCOPES},
            ticks={})
    def save():
        (out/'foreleg.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    inputs = {}
    with read_archive(SUSTAINED) as z:
        meta = json.loads(z.read('sustained_manifest.json'))
        for folder in meta['members']:
            info = json.loads(z.read(folder+'/live.json'))
            if (info['graph']!=GRAPH_ID or info['model']!=meta['point_model'] or info['induction']
                    or info['spatial_apl'] or info['dt_ms']!=DT_S*1000):
                raise ValueError('different parent')
            name = info['name']
            with np.load(BytesIO(z.read(folder+'/live.npz')),allow_pickle=False) as f:
                ev = f['events']
            if len(ev)!=info['events']:
                raise ValueError('short journal')
            events = [(int(t),int(b)) for t,b in ev if b in rows]
            inputs[name]=(info,events)
            for b,cell in report['cells'].items():
                ticks = [t for t,u in events if b==u]
                cell['ticks'][name] = ticks
                if ticks:
                    print('UNIT',name,b,cell['side'],cell['source'] or '?',len(ticks),
                          cell['projection']['group'],cell['projection']['label'],flush=True)
            print('COVERAGE',name,len(rows),len({b for t,b in events}),len(events),
                  {s:sum(target(rows[b],s) is not None for t,b in events) for s in SCOPES},flush=True)
            save()
    with read_archive(MECHANICAL) as z:
        ref = np.load(BytesIO(z.read('mirrored-foreleg/muscle.npz')),allow_pickle=False)
    a,_,_,_ = published(root)
    xml = source_body(root)
    arrays = {}
    for name,(info,events) in inputs.items():
        angle, end = info['angle_deg'],info['end_tick']
        mech = prepare_passive_pitch_start(xml, MANIFEST,angle,right_knee_model='mirrored_muscles')
        initial = mech.snapshot()
        baseline = ref[name+'_linked_silent_craft']
        cases = report['trials'][name] = {}
        seen = {}
        for s in SCOPES:
            projection = tuple((t,b,target(rows[b],s)) for t,b in events if target(rows[b],s))
            if projection in seen:
                cases[s] = dict(same_active_projection=seen[projection])
                print('SHARED',name,s,seen[projection],flush=True)
                continue
            seen[projection] = s
            mech.restore(initial)
            circuit = Journal(a,end,events)
            pilot = ForelegPilot(circuit,a.ids,SilentProjection(),thermal=None,scope=s,drive="archived_twitch")
            circuit.bind(pilot.observe)
            sim = EmbodiedFlight(PitchBench(math.radians(angle)),mech,pilot,(5.,3.))
            steps, rem = divmod(end,sim.neural_ticks)
            if rem:
                raise ValueError('partial vehicle interval')
            # Cover a non-tibial twitch at its first available vehicle boundary.
            active = [t for t,b,m in projection if 'Tibia' not in m]
            if active and (split:=min(active)//sim.neural_ticks+1)<steps:
                x,y = measure(sim,split)
                before = sim.checkpoint()
                u,v = measure(sim,steps-split)
                sim.restore(before)
                uu,vv = measure(sim,steps-split)
                if uu.tobytes()!=u.tobytes() or vv.tobytes()!=v.tobytes():
                    raise ArithmeticError('decoder/body continuation')
                pose,vehicle = np.vstack([x,u[1:]]), np.vstack([y,v])
                print('RESUME',name,s,before.body.tick,flush=True)
            else:
                pose,vehicle = measure(sim,steps)
            if (not np.isfinite(pose).all() or not np.isfinite(vehicle).all()
                    or not np.array_equal(vehicle[:,0],baseline[:,0])):
                raise ValueError('invalid mechanical replay')
            if s=='tibia' and not np.array_equal(pose[:,1:3],ref[name+'_linked_recorded_body'][:,1:3]):
                raise ValueError('primary right activation differs from the parent')
            arrays[name+'_'+s+'_body']=pose
            arrays[name+'_'+s+'_craft']=vehicle
            dc = vehicle[:,1]-baseline[:,1]
            de = np.degrees(abs(vehicle[:,2])-abs(baseline[:,2]))
            dt = vehicle[:,1]-arrays[name+'_tibia_craft'][:,1]
            cases[s]=dict(events=len(projection),peak_force=pose[:,-4:-2].max(0).tolist(),
                applied_delta=[float(dc.min()),float(dc.max())],tibia_delta=[float(dt.min()),float(dt.max())],
                sampled_throttle=[float(vehicle[:,3].min()),float(vehicle[:,3].max())],
                final_error_change_deg=float(de[-1]),mean_error_change_deg=float(de.mean()))
            print('MAPPED',name,s,json.dumps(cases[s],allow_nan=False),flush=True)
            save()
    save()
    np.savez_compressed(out/'foreleg.npz',**arrays)


if __name__=='__main__':
    run()
