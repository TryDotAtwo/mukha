"""Control of the point-event observer on a single, unchanged visual exposure."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from simplified_flight.binocular_full_boundary import Exposure, run, same_bytes, HOLD, FLOOR_MV
from simplified_flight.resident_pilot import compact_indices


def first(x):
    k = np.flatnonzero(abs(x) > FLOOR_MV)
    return int(k[0]) if k.size else None


def probe(pilot, fork, ids, bodies, frame, parent, original):
    ref, owner = pilot.circuit.reference, pilot.circuit._cuda
    idx = list(compact_indices(ids, bodies))
    tap = Exposure(owner, len(ids))
    pairs = ({10112:(10059,11872)} if 'population_route' in original else
             {11215:(903152,804343),12069:(801678,813696)})
    out = dict(tick=fork.tick,delay=ref.delay,rest_mv=ref.rest,threshold_mv=ref.threshold,
               dt_ms=ref.dt,subthreshold_delta_mv=1.,spike_initial_mv=ref.threshold+1.,
               graph=original['graph_sha256'],parent=original['traces_sha256'],samples=HOLD,
               gpu=torch.cuda.get_device_name(),induction=False,frame='positive',cases=[])

    def sample(pre=None,fire=False):
        pilot.restore(fork)
        if pre is not None:
            with torch.cuda.stream(owner.stream):
                v = owner.workspace['point_v']
                i = idx[bodies.index(pre)]
                if fire:
                    v[i] = ref.threshold+1.
                else:
                    v[i] += 1.
        tap.advance(pilot,frame)
        x = {k:pilot.last_trace[k].copy() for k in ('spikes','point_voltage','point_synapse')}
        for field,device in [('spikes',tap.s),('point_voltage',tap.v)]:
            if not same_bytes(device[:,idx].cpu().numpy(),x[field]):
                raise RuntimeError('hook mismatch '+field)
        x['total'] = int(tap.s.sum().item())
        return x

    sham = sample()
    if any(not same_bytes(sham[k],parent['positive',k][:HOLD])
           for k in ('spikes','point_voltage','point_synapse')):
        raise RuntimeError('sham differs from original')
    out.update(sham_bitwise=True,sham_total_spikes=sham['total'])
    for pre,targets in pairs.items():
        for fire in (False,True):
            x = sample(pre,fire)
            j = bodies.index(pre)
            case = dict(pre=pre,above=fire,emit=np.flatnonzero(x['spikes'][:,j]).tolist(),
                        source_delta_mv=float(x['point_voltage'][0,j]-sham['point_voltage'][0,j]),
                        all_events=x['total'],targets={})
            for b in targets:
                k = bodies.index(b)
                dv = x['point_voltage'][:,k]-sham['point_voltage'][:,k]
                dg = x['point_synapse'][:,k]-sham['point_synapse'][:,k]
                case['targets'][b] = dict(first_g=first(dg),first_v=first(dv),
                    delta_g_at_delay=float(dg[ref.delay]),signed_peak_delta_mv=float(dv[np.argmax(abs(dv))]),
                    spikes=int(x['spikes'][:,k].sum()))
            out['cases'].append(case)
    out['hook_matches_selected'] = True
    out['pass'] = sham['total']==0 and all(
        c['emit']==([0] if c['above'] else []) and
        all((t['first_g'],t['first_v']) == ((ref.delay,ref.delay+1) if c['above'] else (None,None))
            for t in c['targets'].values()) for c in out['cases'])
    print(json.dumps(out,indent=2,allow_nan=False))
    return out['pass']


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('branch',choices=('population','yaw'))
    root = Path('/workspace/flight_dual')
    p.set_defaults(parents=root/'incoming',evidence=root/'evidence/result')
    raise SystemExit(0 if run(p.parse_args(),fork_probe=probe) else 1)
