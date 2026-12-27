"""Single nominal saturating input, with and without the measurement bandwidth."""
from copy import deepcopy
import json
import math
from pathlib import Path
import numpy as np
from scipy import signal

from .absorbed_light_assay import SEED, WIDTH, DARK
from .absorbed_photons import membrane
from .grouped_vistrans import DT, LA, apply_reaction, reaction_rates, select_reaction
from .labelled_vistrans import Labelled

# Randall et al. 2015 Fig. 5A and in vivo electrophysiology.
EXPECTED=100_000.
DURATION_S=.010
CUTOFF=500.
POLES=6
SAMPLE=1000.
STRIDE=round(1./DT/SAMPLE)


def independent_step(x,v,ns,events,rng):
    # Scalar audit on actual high-flux molecules. Group by a separate
    # dictionary so an unstable sort or a dropped repeat would be visible.
    by_site={}
    for t,i in events:by_site.setdefault(i,[]).append(t)
    for i,arr in enumerate(x):
        state=tuple(map(int,arr))
        t=0.
        for end in (*by_site.get(i,()),DT):
            if t<end:
                while True:
                    r=reaction_rates(state,v,ns,0.)
                    wait=-math.log(1-rng.random())/(LA+r.compact)
                    if wait>end-t:break
                    t+=wait
                    state=apply_reaction(state,select_reaction(r,1-rng.random()))
            if end<DT:state=apply_reaction(state,13)
            t=end
        x[i]=state


def instrument(x):
    # Continuous causal 6-pole Bessel. Scale the time axis, keeping the
    # transfer function near unit frequency for the state-space solve.
    b,a=signal.bessel(POLES,1.,analog=True,norm='mag')
    _,filtered,_=signal.lsim((b,a),x,np.arange(len(x))*(DT*2*np.pi*CUTOFF),interp=True)
    return filtered


def run():
    path=Path('vertical')
    path.mkdir(exist_ok=True)
    source=json.loads(Path('reference_run/before.json').read_text())
    stream=np.random.SeedSequence(SEED).spawn(2)[1]
    cell=Labelled(source,stream)
    if WIDTH*DT!=DURATION_S or STRIDE*DT*SAMPLE!=1:raise ValueError('inexact sample clock')
    dark=cell.state
    start=cell.tick
    rows=[(cell.state[0],dark[0],0,0)]
    total=0
    repeated=0
    for i in range(WIDTH+DARK):
        if i==WIDTH-1:
            ref=cell.population.copy()
            v,ns=cell.state[0],cell.state[-1]
            rng=deepcopy(cell.chemistry)
        events,opened=cell.advance(start+i,EXPECTED/DURATION_S if i<WIDTH else 0.)
        dark=membrane(dark,0)
        if i==WIDTH-1:
            independent_step(ref,v,ns,events,rng)
            if (not np.array_equal(ref,cell.population) or
                    rng.bit_generator.state!=cell.chemistry.bit_generator.state):
                raise AssertionError('scalar site comparison failed')
            print('BRIGHT_CHEMISTRY',len(ref),len(events),opened,'scalar equality and same RNG',flush=True)
        total+=len(events)
        repeated+=len(events)-len({j for t,j in events})
        rows.append((cell.state[0],dark[0],opened,len(events)))
    x=np.array(rows)
    delta=x[:,0]-x[:,1]
    filtered=instrument(delta)
    phases=[filtered[k::STRIDE] for k in range(STRIDE)]
    peaks=[float(a.max()) for a in phases]
    times=[float((k+int(a.argmax())*STRIDE)*DT*1000) for k,a in enumerate(phases)]
    # For any ADC phase between grid points the two adjacent 0.1-ms
    # samples bracketing the peak are a separate discretization question.
    if not np.isfinite(filtered).all() or total==0 or not repeated or not x[:,2].any():
        raise AssertionError('inactive or nonfinite response')
    summary=dict(scope='single simulated cell at nominal dose, selected-cell scale comparison only',
        source='https://pmc.ncbi.nlm.nih.gov/articles/PMC4323538/',panel='5A',dt_s=DT,
        microvilli=len(cell.population),seed=SEED,origin=start,expected=EXPECTED,realized=total,
        repeated_within_site_tick=repeated,flash_ms=WIDTH*DT*1000,chemical_scalar_tick=WIDTH-1,
        scalar_match=True,baseline_mv=x[0,0],max_open=int(x[:,2].max()),peak_vm_mv=float(x[:,0].max()),
        raw_peak_delta_mv=float(delta.max()),raw_peak_ms=float(delta.argmax()*DT*1000),
        filter='continuous Bessel, -3 dB convention, interpolated Vm',poles=POLES,
        cutoff_hz=CUTOFF,sampling_hz=SAMPLE,phase_peaks_mv=peaks,phase_peak_ms=times,
        typical_selected_mv=[40,60],above_typical_all_grid_phases=bool(min(peaks)>60),
        last_delta_mv=float(delta[-1]),biological_acceptance=False)
    (path/'bright.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(path/'bright.npz',time_ms=np.arange(len(x))*DT*1000,
        Vm_mv=x[:,0],dark_mv=x[:,1],opened=x[:,2].astype(int),photons=x[:,3].astype(int),
        filtered_delta_mv=filtered)
    print('BRIGHT_EVENTS',total,repeated,summary['max_open'],flush=True)
    print('BRIGHT_PEAK',x[0,0],x[:,0].max(),delta.max(),summary['raw_peak_ms'],
          min(peaks),max(peaks),min(times),max(times),delta[-1],flush=True)


if __name__=='__main__':
    run()
