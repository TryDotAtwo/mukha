"""Exercise the absorbed-light entry, intracellular effects and saved continuation."""
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np

from .absorbed_photons import Receptor, absorb, molecular_tick
from .grouped_vistrans import BASAL, DT
from .quantum_clamp import MICROVILLI, risk

# First dose, timing, cell size and seed of tools/photon_dark_flash_range.py.
DARK = round(.500/DT)
WIDTH = round(.010/DT)
FLUX = 10_000.
SEED = 19503
MID = DARK + WIDTH//2
OFF = DARK + WIDTH
END = OFF + DARK


def dump(cell):
    return json.dumps(cell.checkpoint(), separators=(",", ":"), allow_nan=False)


def record(cell, stop, lit=True):
    history, log = [], []
    while cell.tick < stop:
        t = cell.tick
        arrivals, opened, current = cell.advance(t, FLUX if lit and DARK<=t<OFF else 0.)
        log.extend((t, time, rank) for time, rank in arrivals)
        pigment = sum(row[0]*count for row,count in cell.population.items())
        history.append((*cell.state, opened, current, pigment))
    return np.array(history), log


def run():
    out = Path("vertical")
    out.mkdir(exist_ok=True)
    # A simultaneous pair on one microvillus must never collapse to one bit.
    # Place it immediately before the boundary so both events remain visible.
    at = float(np.nextafter(DT, 0.))
    pair = ((at,0),(at,0))
    pop,done = molecular_tick(Counter({BASAL:1}),-70.,1.,pair,random.Random(SEED))
    if done!=pair or pop!=Counter({(2,*BASAL[1:]):1}):
        raise AssertionError("event multiplicity not preserved")
    cell = Receptor(MICROVILLI, SEED)
    pre, none = record(cell,DARK)
    if none or pre[:,7:].any():
        raise AssertionError("spurious optical or channel event")
    dark_state = dump(cell)
    (out/"before.json").write_text(dark_state)
    head, a = record(cell,MID)
    split = dump(cell)
    (out/"during.json").write_text(split)
    tail, b = record(cell,END)
    live = np.vstack((head,tail))
    events = a+b
    if not a or not b or not head[-1,9] or not live[:,7].any():
        raise AssertionError("inactive split or pulse")
    resumed = Receptor.restore(json.loads((out/"during.json").read_text()))
    # Include the rest of the exposure and every later internal state.
    replay, replay_events = record(resumed,END)
    if replay_events!=b or replay.tobytes()!=tail.tobytes() or dump(cell)!=dump(resumed):
        raise AssertionError("saved continuation differs")
    changed = Receptor.restore(json.loads(dark_state))
    absorb(changed.population,0)  # diagnostic preactivation, preceding the pulse
    alternate, alt_events = record(changed,OFF)
    if alt_events!=events or np.array_equal(alternate,live[:WIDTH]):
        raise AssertionError("input depended on chemistry or perturbation did not register")
    dark = Receptor.restore(json.loads(dark_state))
    control, zero = record(dark,END,lit=False)
    if zero or control[:,7:].any():
        raise AssertionError("unexpected dark event")
    delta = live[:,0]-control[:,0]
    start = int(np.flatnonzero(live[:,7])[0])
    if delta[:start].any() or delta[start]<=0:
        raise AssertionError("unexplained voltage before first open channel")
    old = [risk(state,FLUX/MICROVILLI)*MICROVILLI for state in
           (BASAL, (1,*BASAL[1:]))]
    if old[0]==old[1]:
        raise AssertionError("historical contrast did not distinguish the source")
    np.savez_compressed(out/"response.npz", baseline=pre, light=live, dark=control,
                        preactivated_during_flash=alternate, event_tick=np.array([v[0] for v in events]),
                        event_offset_s=np.array([v[1] for v in events]),
                        population_rank=np.array([v[2] for v in events]))
    result=dict(scope="single uniformly illuminated receptor, independent effective absorption clock",
                seed=SEED,sites=MICROVILLI,dt_s=DT,photon_rate_s=FLUX,
                historical_instantaneous_equivalent_rates_s=old,ticks=[DARK,MID,OFF,END],
                columns=["V_mV","sa","si","dra","dri","nov","ns","open","pre_HH_TRP_pA","pigment"],
                baseline_mV=float(pre[-1,0]),effective_mean=FLUX*(OFF-DARK)*DT,
                realized=len(events),before_split=len(a),after_split=len(b),
                active_pigment_at_split=int(head[-1,9]),dark_channel_count=0,
                max_open=int(live[:,7].max()),peak_pA=float(live[:,8].max()),
                first_TRP_end_ms=(start+1)*DT*1000,
                peak_delta_mV=float(delta.max()),peak_end_ms=(int(delta.argmax())+1)*DT*1000,
                last_delta_mV=float(delta[-1]),clock_identical_after_private_perturbation=True,
                preactivation_changed_intracellular_state=True,pair_on_one_site=2,
                continued_history_and_state_bitwise=True,
                biological_acceptance=False,graph_integrated=False)
    (out/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("ABSORPTION",len(events),len(a),len(b),head[-1,9],old,flush=True)
    print("VOLTAGE",result["baseline_mV"],start+1,result["max_open"],result["peak_pA"],
          result["peak_delta_mV"],result["peak_end_ms"],result["last_delta_mV"],flush=True)
    print("RECEPTOR_OK primary and preactivated branches received identical times and ranks; restart exact")


if __name__=="__main__":
    run()
