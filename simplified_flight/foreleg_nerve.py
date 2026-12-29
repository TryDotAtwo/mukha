"""Do archived motor schedules reverse the stick with a nerve-consistent projection?"""
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np

from .foreleg_census import (EmbodiedFlight, ForelegPilot, GRAPH_ID, Journal, MANIFEST,
    MECHANICAL, MUSCLES, PitchBench, SUSTAINED, SilentProjection, inventory, measure,
    prepare_passive_pitch_start, published, read_archive, source_body, target)


def run():
    parent,root,out = Path('parent'),Path('resources'),Path('vertical')
    out.mkdir(exist_ok=True)
    root.mkdir(exist_ok=True)
    report = json.loads((parent/'foreleg.json').read_text())
    if (report['graph']!=GRAPH_ID or report['source']!=list(SUSTAINED)
            or report['mechanical']!=list(MECHANICAL) or report['body_fields'][1:1+len(MUSCLES)]!=list(MUSCLES)):
        raise ValueError('different history or channel order')
    rows = inventory()
    cells = {int(k):v for k,v in report['cells'].items()}
    if set(rows)!=set(cells):
        raise ValueError('different foreleg inventory')
    for b,row in rows.items():
        if target(row,'group')!=cells[b]['projection']['group']:
            raise ValueError('different anatomical projection')
    targets = {b:target(row,'nerve') for b,row in rows.items()}
    conflicts = {b:row['exitNerve'] for b,row in rows.items() if target(row,'group') and not targets[b]}
    print('NERVE_EXCLUSIONS',conflicts,flush=True)
    with read_archive(MECHANICAL) as z:
        base = np.load(BytesIO(z.read('mirrored-foreleg/muscle.npz')),allow_pickle=False)
        geometry = json.loads(z.read('mirrored-foreleg/muscle.json'))
    controls = np.load(parent/'foreleg.npz',allow_pickle=False)
    data = dict(parent=report['source'],mechanical=MECHANICAL,graph=GRAPH_ID,
        interpretation='motor replay, no neural feedback or learning',targets=targets,conflicts=conflicts,
        body_fields=report['body_fields'],vehicle_fields=report['vehicle_fields'],cases={})
    arrays={}
    a,_,_,_ = published(root)
    xml = source_body(root)
    for pose in report['trials']:
        original = geometry['cases'][pose+'_linked']
        angle = original['angle_deg']
        mech = prepare_passive_pitch_start(xml, MANIFEST, angle, right_knee_model='mirrored_muscles')
        if mech.model_identity!=original['model']:
            raise ValueError('different mechanical model')
        start = mech.snapshot()
        baseline = base[pose+'_linked_silent_craft']
        for schedule in report['trials']:
            events = sorted((t,b) for b,row in cells.items() for t in row['ticks'][schedule])
            end = len(controls[schedule+'_tibia_body'])-1
            for mode in ('intact','remove_remotor'):
                # Diagnostic cut at the muscle interface. The original event raster remains intact.
                deleted = [(t,b) for t,b in events if mode=='remove_remotor' and
                           rows[b]['source_type_label']=='Pleural remotor/abductor MN']
                omitted = set(deleted)
                kept = [e for e in events if e not in omitted]
                effective = [(t,b,targets[b]) for t,b in kept if targets[b]]
                tibia = [(t,b,target(rows[b],'tibia')) for t,b in events if target(rows[b],'tibia')]
                tag = pose+'_'+schedule+'_'+mode
                reuse = pose==schedule and effective==tibia
                if reuse:
                    pose_trace = controls[pose+'_tibia_body']
                    vehicle = controls[pose+'_tibia_craft']
                else:
                    mech.restore(start)
                    circuit = Journal(a,end,kept)
                    pilot = ForelegPilot(circuit,a.ids,SilentProjection(),thermal=None,scope='nerve',drive='archived_twitch')
                    circuit.bind(pilot.observe)
                    sim = EmbodiedFlight(PitchBench(math.radians(angle)),mech,pilot,(5.,3.))
                    steps, rem = divmod(end,sim.neural_ticks)
                    if rem:
                        raise ValueError('incomplete vehicle interval')
                    pose_trace,vehicle = measure(sim,steps)
                arrays[tag+'_body'] = pose_trace
                arrays[tag+'_craft'] = vehicle
                if not np.array_equal(vehicle[:,0],baseline[:,0]) or not np.isfinite(vehicle).all():
                    raise ValueError('invalid vehicle times or samples')
                dc = vehicle[:,1]-baseline[:,1]
                de = np.degrees(abs(vehicle[:,2])-abs(baseline[:,2]))
                result = dict(pose_deg=angle,schedule=schedule,deleted=deleted,events=len(effective),
                    reused_tibia=reuse,applied_delta=[float(dc.min()),float(dc.max())],
                    late_delta=float(de[-1]),mean_delta=float(de.mean()),
                    actual_final_deg=float(np.degrees(vehicle[-1,2])),
                    silent_final_deg=float(np.degrees(baseline[-1,2])),
                    peak_force=pose_trace[:,-4:-2].max(0).tolist())
                data['cases'][tag]=result
                print('NERVE',tag,json.dumps(result,allow_nan=False),flush=True)
    (out/'nerve.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/'nerve.npz',**arrays)


if __name__=='__main__':
    run()
