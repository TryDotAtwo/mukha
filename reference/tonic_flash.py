"""Recompute the optical pulse from a dark membrane with tonic feedback."""
import json
from pathlib import Path
import numpy as np
from .absorbed_light_assay import WIDTH,DARK,SEED
from .bright_response import EXPECTED,DURATION_S,STRIDE,instrument
from .dark_conductance import LI_V, E_SYN, dark, operating_point
from .grouped_vistrans import DT
from .labelled_vistrans import Labelled


def run():
    path=Path('vertical')
    path.mkdir(exist_ok=True)
    source=json.loads(Path('reference_run/before.json').read_text())
    cell=Labelled(source,np.random.SeedSequence(SEED).spawn(2)[1])
    cell.state=dark(LI_V)
    tonic=(operating_point(LI_V)['tonic_nS'],E_SYN)
    start=cell.tick
    rows=[(LI_V,0,0)]
    for i in range(WIDTH+DARK):
        events,opened=cell.advance(start+i,EXPECTED/DURATION_S if i<WIDTH else 0.,tonic=tonic)
        rows.append((cell.state[0],opened,len(events)))
    v,o,p=np.asarray(rows).T
    with np.load('bright_run/bright.npz',allow_pickle=False) as base:
        if not np.array_equal(p,base['photons']):raise AssertionError('illumination differs')
        changed=int((o!=base['opened']).sum())
        parent=float(np.max(base['Vm_mv']-base['dark_mv']))
    if not changed:raise AssertionError('fixed opening history reused')
    y=instrument(v-LI_V)
    peaks=[float(y[k::STRIDE].max()) for k in range(STRIDE)]
    times=[float((k+int(y[k::STRIDE].argmax())*STRIDE)*DT*1000) for k in range(STRIDE)]
    data=dict(tick=DT,origin=start,conductance_nS=tonic[0],reversal_mv=tonic[1],
              resting_mv=LI_V,initial_molecules='same histogram as bright reference',
              peak_mv=float(v.max()),delta_peak_mv=float(v.max()-LI_V),
              peak_ms=float(v.argmax()*DT*1000),peak_change_mv=float(v.max()-LI_V-parent),
              peak_open=int(o.max()),changed_open_ticks=changed,phase_peaks_mv=peaks,
              phase_ms=times,typical_all_phases=bool(min(peaks)>=40 and max(peaks)<=60),
              same_optical_counts=True,induction=0,biological_acceptance=False)
    (path/'tonic_flash.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(path/'tonic_flash.npz',Vm_mv=v,opened=o.astype(int),filtered_delta_mv=y)
    print('COUPLED_FLASH',int(p.sum()),changed,max(o),max(v),max(v)-LI_V,
          min(peaks),max(peaks),min(times),max(times),data['typical_all_phases'],flush=True)


if __name__=='__main__':run()
