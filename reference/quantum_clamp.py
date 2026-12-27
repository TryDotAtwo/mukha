"""Two molecular interventions in a single voltage-clamped microvillus.

Use the historical conditional chemistry without additional light. The other
microvilli have zero TRP current by the dark invariant, so no sum is omitted
in this fixed-voltage, one-event diagnostic. Repeated trials are simulation
draws, not measurements on animals.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
from .grouped_vistrans import BASAL, DT, EPS, LA, apply_reaction, reaction_rates, select_reaction

VM = -70.0  # mV, Henderson et al. 2000, WT
NS = 1.0    # exact fixed point of the VisTrans adaptation update at -70 mV
G_TRP = 8.0 # pS, native/photocurrent_safe.cuh, E=0
PA = -G_TRP*VM*1e-3
CUTOFF_PA = 2.0  # reported amplitude exclusion, not the complete DETECT5 operator
MICROVILLI = 30_000  # one default model cell, one independent intervention per trial
STATES = {"pigment":apply_reaction(BASAL, 13),
          "gq":(0, BASAL[1]-1, 1, 0, 0, 0, 0)}
RAW = ("peak_raw_pa","peak_tick_pa","charge_pa_ms","gq_activations",
       "latency_to_channel_ms","latency_to_cutoff_ms","peak_half_span_ms",
       "tick_half_span_ms","half_connected_ms","gq_to_plc")


def risk(state, lam):
    rates = reaction_rates(state, VM, NS, lam)
    s = rates.compact
    if not s:
        return 0.
    # U*S in (EPS, EPS+lam] -> reaction 13. Unit uniforms in the
    # mathematical law, without finite RNG quantization.
    return (s+LA)*max(0., min(lam,s-EPS))/s


def clock():
    # Identical illumination. Contrast a basal state with the state
    # immediately after a real source transition 13.
    flux = 50_000.0  # photons/s, previous matched profiling case
    lam = flux/MICROVILLI
    result = dict(photons_per_cell_s=flux, per_microvillus_s=lam, effective_per_s={})
    for key,state in (("basal",BASAL),("pigment",STATES["pigment"])):
        eff = risk(state,lam)
        result["effective_per_s"][key] = eff
        rates=reaction_rates(state, VM, NS, lam)
        if (select_reaction(rates,(EPS+lam/2)/rates.compact)!=13 or
                select_reaction(rates,EPS/(2*rates.compact))==13 or risk(state,0)!=0):
            raise AssertionError("event order or null interval changed")
    result["basal_dim_limit_ratio"]=1+LA/reaction_rates(BASAL,VM,NS,0).compact
    result["r12_selection_per_bound"]=round(5.5*1806.6)*5.5353e-4
    result["r12_compact_per_bound"]=5.5
    print("SOURCE_CLOCK",result,flush=True)
    return result


def episode(start,rng):
    # At -70 mV both V and ns stay constant. The exponential residual is
    # memoryless. Integrate event to event until no future opening is possible.
    state=STATES[start]
    t=0.
    gq,plc=int(start=="gq"),0
    runs=[]
    while state[0] or state[2] or state[3] or state[4]>=2 or state[6]:
        rates=reaction_rates(state,VM,NS,0.)
        end=t-math.log1p(-rng.random())/(LA+rates.compact)
        code=select_reaction(rates,1.-rng.random())
        if code==13:
            raise AssertionError("light after initial intervention")
        gq+=int(code==2)
        plc+=int(code==3)
        new=apply_reaction(state,code)
        if new[6]!=state[6]:
            if state[6]:
                runs.append((opened,end,state[6]))
            opened=end
        state,t=new,end
    if not runs:
        return (0.,0.,0.,gq,math.nan,math.nan,math.nan,math.nan,math.nan,plc)
    peak=max(n for _,_,n in runs)
    half=[(x,y) for x,y,n in runs if n*2>=peak]
    spans=[]
    for x,y in half:
        if spans and x==spans[-1][1]:
            spans[-1]=(spans[-1][0],y)
        else:
            spans.append((x,y))
    top=next(x for x,_,n in runs if n==peak)
    width=next(y-x for x,y in spans if x<=top<y)
    # Right-continuous state, read only on the native 0.1 ms grid.
    samples=[(math.ceil(x/DT), math.ceil(y/DT)-1, n) for x,y,n in runs]
    visible=[(lo,hi,n) for lo,hi,n in samples if hi>=lo]
    grid=max((n for _,_,n in visible),default=0)
    gridhalf=[(lo,hi) for lo,hi,n in visible if 2*n>=grid]
    span=(gridhalf[-1][1]-gridhalf[0][0]+1)*DT if gridhalf else math.nan
    lat=next((lo*DT for lo,_,n in visible if n*PA>=CUTOFF_PA),math.nan)
    return (peak*PA,grid*PA,math.fsum((y-x)*n for x,y,n in runs)*PA*1000,
            gq,runs[0][0]*1000,lat*1000,(half[-1][1]-half[0][0])*1000,
            span*1000,width*1000,plc)


def stats(vals):
    x=vals[np.isfinite(vals)]
    row={"n":len(x)}
    if len(x):
        row.update(mean=float(x.mean()),median=float(np.median(x)),
                   mc_se=float(x.std(ddof=1)/math.sqrt(len(x))) if len(x)>1 else None)
    return row


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("event",choices=STATES)
    event=parser.parse_args().event
    out=Path("vertical")
    out.mkdir(exist_ok=True)
    seed=int.from_bytes(hashlib.sha256(("VisTrans/conditional/"+event).encode()).digest(),"big")
    record=dict(event=event,clamp_mv=VM,ns=NS,dt_s=DT,trials=MICROVILLI,
                seed_hex=hex(seed),initial=STATES[event],clock=clock(),cutoff_pa=CUTOFF_PA,
                dark_baseline_current_from_reset_pa=0,
                physiology_accepted=False, native_model_changed=False)
    rng=random.Random(seed)
    arr=np.array([episode(event,rng) for _ in range(MICROVILLI)])
    cols=dict(zip(RAW,arr.T,strict=True))
    detected=cols["peak_tick_pa"]>=CUTOFF_PA
    counts=dict(any_open=int(np.count_nonzero(cols["peak_raw_pa"])),
                detectable=int(detected.sum()),simulated=MICROVILLI)
    record.update(counts=counts,all={k:stats(col) for k,col in cols.items()},
                  detected={k:stats(col[detected]) for k,col in cols.items()})
    print("BUMP_COUNTS",event,counts,flush=True)
    for k in ("peak_tick_pa","gq_activations","tick_half_span_ms","half_connected_ms",
              "latency_to_cutoff_ms","charge_pa_ms"):
        print("BUMP_STAT",event,k,record["all"][k],record["detected"][k],flush=True)
    (out/(event+".json")).write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    np.savez_compressed(out/(event+".npz"),**cols)


if __name__=="__main__":
    main()
