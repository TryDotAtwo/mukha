"""Bounds conditional on one opening history, and the dark operating point."""
import json
from pathlib import Path
import numpy as np
from .absorbed_photons import AREA_FACTOR, SUBSTEPS, G_TRP_PS, gate_targets, adaptation_target, membrane
from .bright_response import instrument,STRIDE
from .grouped_vistrans import DT

LI_V=-57.2
LI_R=124.8
E_SYN=-5.  # parameter 9, Li et al. WT example. Not a measured reversal.


def dark(v):
    return v,*gate_targets(v),adaptation_target(v)


def slope(v):
    """pA, frozen nS, DC nS, analytic derivative at a stationary point."""
    a,h,d,i,n=gate_targets(v)
    u=1/(1+np.exp((v+55)/3.9))
    w=1/(1+np.exp((v+74.8)/10.7))
    k=.082+1.6*a**3*h+3.5*d*d*i+3*n
    dk=1.6*a**3*(h*(1-a**3)/12.8-.9*u*(1-u)/3.9-.1*w*(1-w)/10.7)
    dk+=3.5*d*d*i*((1-d*d)/9.1-(1-i)/6.4)+3*n*(1-n)/11
    return (AREA_FACTOR*(k*(v+85)+.006*(v+30)),AREA_FACTOR*(k+.006),
            AREA_FACTOR*(k+.006+(v+85)*dk))


def operating_point(v):
    charge,frozen,dc=slope(v)
    g=charge/(E_SYN-v)
    extra=1000/LI_R-dc
    eq=dark(v)
    if g>=0:
        nxt=membrane(eq,0,tonic=(g,E_SYN))
        if nxt!=eq:raise AssertionError(('not stationary',eq,nxt))
    return dict(v_mv=v,current_pa=charge,instant_nS=frozen,steady_nS=dc,
                current_only_dc_MOhm=1000/dc,tonic_nS=g,
                tonic_dc_MOhm=1000/(dc+g),tonic_instant_MOhm=1000/(frozen+g),
                extra_nS_for_group_dc=extra,implied_reversal_if_dc_mv=v+charge/extra if extra>0 else None)


def run():
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    with np.load('bright_run/bright.npz',allow_pickle=False) as src:
        opened=src['opened']
        observed=src['Vm_mv']
        observed_filter=src['filtered_delta_mv']
        control=src['dark_mv']
    initial=float(control[0])
    a,_,d,_,n=gate_targets(0.)
    max_k=.082+1.6*a**3+3.5*d*d+3*n
    h=DT*1000/SUBSTEPS
    conductance=opened*G_TRP_PS*.001/AREA_FACTOR
    factor=1-h*(max_k+.006+conductance)/4
    if factor.min()<0:raise ValueError('comparison map not monotone')
    lower=np.full(len(opened),-85.)
    for k in range(1,len(opened)):
        l=lower[k-1]
        for _ in range(SUBSTEPS):
            l=factor[k]*l-h*(85*max_k+.006*30)/4
        lower[k]=l
    if lower.min()<-85 or np.any(lower>observed) or np.any(observed>0):
        raise AssertionError('original path outside comparison interval')
    # For piecewise linear interpolation, a unit interior sample has a
    # triangular basis. Delta at t=0 is identically zero for every branch.
    impulse=np.zeros_like(observed)
    impulse[1]=1.
    weights=instrument(impulse)[1:]
    def conv(x,w):return np.convolve(x[1:],w)[:len(w)]
    check=conv(observed-control,weights)
    err=float(max(abs(check-observed_filter[1:])))
    np.testing.assert_allclose(check,observed_filter[1:],rtol=1e-10,atol=1e-8)
    def envelope(v):
        b=conv(lower-v,weights.clip(min=0))+conv(np.full_like(lower,-v),weights.clip(max=0))
        values=np.r_[0.,b]
        minima=[float(values[j::STRIDE].max()) for j in range(STRIDE)]
        return dict(v_dark=v,raw_peak_floor_mv=float(max(lower)-v),
                    filtered_peak_floor_mv=min(minima),each_phase=minima,
                    typical_upper_exceeded=bool(min(minima)>60))
    names=[('Zheng_2006_warm_vs_WT',initial+15),
           ('Dau_2016_warm_vs_cool',initial+20),
           ('Li_2019_mean',LI_V)]
    bounds={name:envelope(v) for name,v in names}
    state=operating_point(LI_V)
    raw=operating_point(initial)
    print('DARK_POINT',state,flush=True)
    print('DARK_ORIGINAL',raw,flush=True)
    for name,b in bounds.items():
        print('BRIGHT_FLOOR',name,b['v_dark'],b['raw_peak_floor_mv'],b['filtered_peak_floor_mv'],flush=True)
    print('K_ENVELOPE',max_k,min(factor),max(lower),err,flush=True)
    data=dict(terms='K activation bounded at 0 mV; both inactivations bounded by 1',
        max_potassium=max_k,min_step_derivative=float(min(factor)),max_lower_mv=float(max(lower)),
        filtered_reconstruction_error_mv=err,bounds=bounds,isolated=raw,group=state,
        li_mean_voltage_mv=LI_V,li_input_resistance_MOhm=LI_R,hypothesis_reversal_mv=E_SYN,
        fixed_openings=True,biological_acceptance=False)
    (out/'bounds.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/'bounds.npz',voltage_floor_mv=lower,interior_kernel=weights)


if __name__=='__main__':run()
