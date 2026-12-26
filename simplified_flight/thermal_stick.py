"""Recorded neural spikes to FlyMimic contacts and a fixed pivot. No feedback."""
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco
import numpy as np

from .cockpit import DT_S
from .embodied import EmbodiedFlight
from .passive_pitch_contact_check import prepare_passive_pitch_start,SPRING_REFERENCES_RAD
from .pitch_bench import PitchBench
from .registered_gaze import source_body,MANIFEST
from .resident_pilot import ResidentPilot,MOTOR_BODIES
from .retinal_vertical import GRAPH_ID,published
from .right_pitch_pulse_check import SilentProjection


class Recorded:
    """Keep every motor column and tick separate, including coincidences."""
    def __init__(self,a,end):
        self.tick=0
        self.columns=np.array([a.lookup[b] for b in MOTOR_BODIES])
        self.raster=np.zeros((end,len(self.columns)),np.uint8)

    def load(self,pattern):
        self.raster.fill(0)
        for t,b in pattern:
            self.raster[t,MOTOR_BODIES.index(b)]=1
        if self.raster.sum()!=len(pattern):
            raise ValueError('duplicate recorded motor')

    def advance(self,tick,drive,*,induction,observe_nodes):
        if induction or self.tick!=tick or not np.array_equal(observe_nodes,self.columns):
            raise ValueError('recording clock, order or induction')
        self.tick+=len(drive)
        return dict(spikes=self.raster[tick:self.tick])

    def checkpoint(self):
        return self.tick

    def restore(self,tick):
        self.tick=tick


def schedules(folder):
    d=json.loads((folder/'withdrawal.json').read_text())
    if d['graph']!=GRAPH_ID or d['induction'] or d['dt_s']!=DT_S:
        raise ValueError('thermal recording mismatch')
    plans={():['motor_off']}
    with np.load(folder/'withdrawal.npz') as z:
        for variant in d['variants']:
            for name,row in d['results'][variant].items():
                stem=variant+'_'+name.split('_')[0]
                key=variant+'_'+name
                events=np.vstack((z[stem+'_events'],z[key+'_events']))
                pattern=tuple((int(t),int(b)) for t,b in events if b in MOTOR_BODIES)
                if len(pattern)!=sum(row['motors'][str(b)] for b in MOTOR_BODIES):
                    raise ValueError('lost events')
                plans.setdefault(pattern,[]).append(key)
    return d['end'],plans


def trace(flight,n):
    values=[]
    bench=[]
    def sample(body):
        forces=[sum(v) for v in body.pitch_contact_normal_force_model_units]
        values.append([body.tick,*flight.pilot.activation,body.right_knee_opening_rad,
                       *forces,body.stick_rad[1],body.controls.pitch])
    sample(flight.cockpit.observe())
    for _ in range(n):
        applied=values[-1][-1]
        craft,_=flight.advance(observe_body_step=sample)
        if applied!=craft.applied[1]:
            raise ValueError('stick-plant timing')
        bench.append([craft.tick,applied,flight.plant.pitch_rad,flight.plant.velocity])
    return np.array(values),np.array(bench)


def run(root,folder,out):
    end,plans=schedules(folder)
    a,_,_,_=published(root)
    xml=source_body(root)
    body_fields=('tick','extensor','flexor','opening_rad','front','rear','stick_rad','pitch_control')
    craft_fields=('tick','applied','pitch_rad','angular_velocity')
    summary=dict(graph=GRAPH_ID,mujoco=mujoco.__version__,recorded_end=end,dt_s=DT_S,
                 vehicle_dt_s=PitchBench.dt,body_fields=body_fields,craft_fields=craft_fields,
                 observation='passive mechanics driven by recorded point events only',
                 spring_reference_rad=0.,traces={})
    data={}
    # Reuse the historical tilt set, never its sign-dependent preload.
    for angle in sorted(SPRING_REFERENCES_RAD):
        body=prepare_passive_pitch_start(xml,MANIFEST,angle,spring_reference_rad=0.)
        motor=Recorded(a,end)
        pilot=ResidentPilot(motor,a.ids,SilentProjection())
        flight=EmbodiedFlight(PitchBench(math.radians(angle)),body,pilot,(5.,3.))
        start=flight.checkpoint()
        steps=end//flight.neural_ticks
        for i,(pattern,labels) in enumerate(plans.items()):
            flight.restore(start)
            motor.load(pattern)
            m,r=trace(flight,steps)
            if motor.tick!=steps*flight.neural_ticks:
                raise ValueError('coverage')
            if not pattern:
                base_m,base_r=m,r
            elif not np.any(m[:,1:3]):
                raise ArithmeticError('no recorded activity reached the decoder')
            delta=m-base_m
            vehicle=r-base_r
            metrics=dict(tilt_deg=angle,events=pattern,arms=labels,stop=motor.tick,
                peaks=dict(zip(body_fields,abs(delta).max(0).tolist(),strict=True)),
                contact_max=m[:,4:6].max(0).tolist(),
                applied_peak=float(abs(vehicle[:,1]).max()),
                pitch_delta_deg=math.degrees(vehicle[-1,2]),
                abs_tilt_reduction_deg=math.degrees(abs(base_r[-1,2])-abs(r[-1,2])),
                omega_delta=float(vehicle[-1,3]))
            tag=f'angle{angle}_sequence{i}'
            summary['traces'][tag]=metrics
            data[tag+'_body']=m
            data[tag+'_vehicle']=r
            print('STICK',tag,json.dumps(metrics,allow_nan=False),flush=True)
    out.mkdir(exist_ok=True)
    (out/'stick.json').write_text(json.dumps(summary,allow_nan=False,indent=2)+'\n')
    np.savez_compressed(out/'stick.npz',**data)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('recorded'),Path('vertical'))
