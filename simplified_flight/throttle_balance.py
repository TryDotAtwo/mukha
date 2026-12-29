"""Is the throttle loading the fly, or the fly loading the throttle?"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import math

import mujoco as mj
import numpy as np

from .cockpit_check import check_wiring
from .molecular_session import prepare_cabin
from .registered_gaze import MANIFEST, XML
from .plant import GRAVITY
from .passive_pitch_contact_check import SETTLE_TICKS


def trial(xml, tilt, balance, connected):
    contact_count = limit_count = 0
    max_normal = 0.
    positions = []
    scratch = np.empty(6)

    def observe(cabin, state):
        nonlocal contact_count, limit_count, max_normal
        positions.append(state.throttle_mm)
        if state.tick == 0:
            return
        # Solved constraints on this step, not a recomputed observation.
        model, data = cabin.model, cabin._data
        pad = model.geom('throttle_pad').id
        joint = model.joint('throttle_slide').id
        limit_count += int(np.any((data.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_JOINT) &
                                  (data.efc_id == joint)))
        for i, entry in enumerate(data.contact):
            if pad in entry.geom:
                contact_count += 1
                mj.mj_contactForce(model, data, i, scratch)
                max_normal = max(max_normal, float(scratch[0]))

    body = prepare_cabin(xml, SimpleNamespace(tilt=tilt, throttle_balance=balance),
                         throttle_contact=connected, on_settle=observe)
    model = body.model
    slider = model.body('throttle_slider')
    joint = model.joint('throttle_slide')
    field = GRAVITY*1000*math.sin(math.radians(tilt))
    free = model.body_mass[slider.id]*field/model.jnt_stiffness[joint.id]
    comp = model.body_gravcomp[slider.id]
    if len(positions) != SETTLE_TICKS+1 or (not connected and contact_count):
        raise ValueError('preparation length or cut failed')
    final = body.observe()
    if final.tick or final.throttle_mm != positions[-1]:
        raise ValueError('discontinuous mount')
    return dict(tilt_deg=tilt, balance=balance, contact_enabled=connected,
                model_id=body.model_identity, projected_field_mm_s2=field,
                single_unconstrained_mm=float(free), reduced_equilibrium_mm=float((1-comp)*free),
                limits_mm=joint.range.tolist(), min_mm=min(positions), max_mm=max(positions),
                contact_samples=contact_count, peak_normal_force=max_normal,
                limit_ticks=limit_count, final_mm=final.throttle_mm, command=final.controls.throttle,
                pitch=final.controls.pitch, left_opening_rad=final.left_knee_opening_rad)


def main(args):
    xml = args.inputs/'flymimic/assets/models'/XML
    rows = []
    for angle in args.tilts:
        for connected in (False, True):
            for balance in ('single', 'opposed'):
                row = trial(xml, angle, balance, connected)
                print(angle, connected, balance, row['final_mm'], row['command'],
                      row['limit_ticks'], row['contact_samples'], row['peak_normal_force'], flush=True)
                rows.append(row)
    # Reuse the upright fixed pulse, cut and full plant restore scenario.
    wiring = check_wiring(xml, MANIFEST, throttle_balance='opposed')
    unloaded = [r for r in rows if not r['contact_enabled']]
    silent = all(r['min_mm']==r['max_mm']==0 and not r['limit_ticks']
                 for r in unloaded if r['balance']=='opposed')
    loaded = all(r['limit_ticks'] > 0 for r in unloaded if r['balance']=='single')
    result = dict(mujoco=mj.__version__, rows=rows, settle_ticks=SETTLE_TICKS, wiring=wiring,
                  opposed_neutral_when_cut=silent, single_hits_limits_when_cut=loaded,
                  controlled_flight=False, biological_motor_drive=False)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print('CUT_NEUTRAL', silent, 'OLD_LIMIT', loaded, 'PULSE_WIRING', wiring['throttle_actuated_plant'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('tilts', type=float, nargs='+')
    main(p.parse_args())
