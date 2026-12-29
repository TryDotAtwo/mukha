"""Prospective choice for the first two-sided foreleg observation.

The mission names a physical pitch handle. Rank structural eligibility
before attaching probabilities. A recording can calibrate two-sided
replay only if its identified source was active in both input histories.
The other units and all unresolved events remain in the result.
"""
from collections import defaultdict
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path
import argparse
import json

from .decisions import Decisions
from .motor_gaps import certificate,window_certificate
from .cockpit import DT_S
from .foreleg_readout import MUSCLES,inventory
from .pitch_session import resolve_transfer
from .pitch_crossed import GRAPH_ID,SUSTAINED,read_archive


ARCHIVE=('https://github.com/TryDotAtwo/mukha/releases/download/pitch-foreleg-20261229/pitch-foreleg.zip',
         '03b34383a2cf0d927ca35ddec2f2a8a1835e23af1bb0e0524b95dc020319fcca')


def schedules():
    with read_archive(ARCHIVE) as z:
        parent=json.loads(z.read('foreleg-coverage/foreleg.json'))
    if parent['graph']!=GRAPH_ID or parent['source']!=list(SUSTAINED):
        raise ValueError('unexpected anatomy or recording')
    rows=inventory()
    records={int(b):cell for b,cell in parent['cells'].items()}
    if records.keys()!=rows.keys():
        raise ValueError('different motor census')
    names=set(next(iter(records.values()))['ticks'])
    events={n:defaultdict(list) for n in sorted(names)}
    for b,row in sorted(records.items()):
        if (row['source']!=rows[b]['source_type_label'] or row['side']!=rows[b]['somaSide']
                or set(row['ticks'])!=names):
            raise ValueError('mismatched annotation or missing history')
        for n,ticks in row['ticks'].items():
            if list(ticks)!=sorted(set(ticks)) or any(type(t) is not int or t<0 for t in ticks):
                raise ValueError('invalid motor spike time')
            for t in ticks:
                events[n][t].append(b)
    clock=json.loads((Path(__file__).resolve().parents[1]/'reports/afferent_access.json').read_text())
    if (clock['graph']!=GRAPH_ID or tuple(clock['parent'])!=SUSTAINED or
            clock['dt_ms']*0.001!=DT_S or set(clock['histories'])!=set(events)):
        raise ValueError('motor clock from a different recording')
    end={x['ticks'] for x in clock['histories'].values()}
    if len(end)!=1 or any(max(slots,default=-1)>=next(iter(end)) for slots in events.values()):
        raise ValueError('recording endpoints disagree')
    return events,end.pop()


def cost(parts):
    # One common loss unit. Zero is explicit for an inapplicable component.
    need={'preparation','compile','acquire','rent','retries','analysis'}
    if set(parts)!=need or any(type(t) is not int or t<0 for t in parts.values()):
        raise ValueError('incomplete incremental cost')
    return sum(parts.values())


def choose_protocol(context,study):
    """Price only alternative routes to the same admissible measurement.

    One joint record per independently identified animal. A route's
    loss includes recovery if the first attempt was inconclusive. All
    actions return the same measurement contract. Screen outcomes must
    be observable prior to the acquisition decision. Reject flight
    objective fields. The next test uses the conditional empirical law.
    """
    rows=[]
    for r in study.get('animals',()):
        if r['context']!=context:
            continue
        if set(r)!={'context','animal','routes','screens'}:
            raise ValueError('unrecognized decision input')
        loss={a:cost(spec) for a,spec in r['routes'].items()}
        probes={p:(q['outcome'],cost(q['cost'])) for p,q in r['screens'].items()}
        rows.append((r['animal'],loss,probes))
    state=Decisions(rows)
    budget=study.get('remaining_screen_cost')
    for observed in study.get('observed',()):
        test=observed['test']
        if test!=state.choose(max_increment=budget).next_observation or test is None:
            raise ValueError('observation was not the prospective choice')
        actual=cost(observed['cost'])
        if budget is not None:
            budget-=actual
            if budget<0:
                raise ValueError('exceeded study budget')
        state=state.condition(test,observed['outcome'])
        if not state.rows:
            break
    choice=state.choose(max_increment=budget)
    return {k:str(v) if isinstance(v,Fraction) else v for k,v in asdict(choice).items()}


def summarize(events,observations=(),study=None,*,stop=None):
    """Only motor IDs, clocks, anatomy and independent evidence enter this choice."""
    study={} if study is None else study
    lo=resolve_transfer('lower',observations)
    hi=resolve_transfer('upper',observations)
    stats={}
    active=defaultdict(dict)
    for name,slots in events.items():
        lo.levels=hi.levels=(0.,)*len(MUSCLES)
        unknown=defaultdict(int)
        count=0
        envelope={}
        last=max(slots,default=-1)
        if stop is not None and stop<=last:
            raise ValueError('truncated motor history')
        for t in range(stop if stop is not None else last+1):
            unit_ids=slots.get(t,())
            lo.step(unit_ids)
            hi.step(unit_ids)
            for b in unit_ids:
                if b not in lo.channels:
                    unknown[b]+=1
                else:
                    count+=1
                    active[b].setdefault(name,[]).append(t)
            for m,a,b in zip(MUSCLES,lo.levels,hi.levels,strict=True):
                if not 0<=a<=b<=1:
                    raise ArithmeticError('lost monotone enclosure')
                if a!=b and m not in envelope:
                    envelope[m]=dict(first_tick=t,excitation=[a,b])
        stats[name]=dict(assigned=count,unresolved=sum(unknown.values()),
                         unresolved_by_id=dict(unknown),first_divergence=envelope)
    eligible=[]
    for b,history in sorted(active.items()):
        k=lo.channels[b]
        muscle=MUSCLES[k]
        if not (muscle.startswith('RF') and set(history)==set(events)):
            continue
        gain_unknown=lo.gains[b]!=hi.gains[b]
        survival_unknown=lo.survival[k]!=hi.survival[k] and hi.gains[b]>0
        if not (gain_unknown or survival_unknown):
            continue
        context=dict(body_id=b,muscle=muscle,dt_s=DT_S,protocol='rest-isolated-pulse-and-tail',
                     observable='normalized_excitation',load=study.get('load'),
                     instrument=study.get('instrument'),cost_unit=study.get('cost_unit'))
        matched=all(context[k] for k in ('load','instrument','cost_unit'))
        decision=choose_protocol(context,study if matched else {})
        contrast={}
        window=None
        if set(history)=={'minus','plus'}:
            if stop is not None:
                window=window_certificate(history['minus'],history['plus'],DT_S,stop)
            contrast=certificate(history['minus'],history['plus'],DT_S)
            for diagnostic in (contrast,window):
                if not diagnostic or 'survival_fast' not in diagnostic:
                    continue
                # Sufficient signs only. Do not declare a direction when the
                # observations straddle a crossover, include zero, or include
                # a non-decaying pulse. This is a single-unit diagnostic.
                a,d=lo.survival[k],hi.survival[k]
                sign=None
                if lo.gains[b]>0 and 0<a<=d<1:
                    if d<diagnostic['survival_fast'][0]:
                        sign=diagnostic['sign_fast']
                    elif a>diagnostic['survival_slow'][1]:
                        sign=diagnostic['sign_slow']
                diagnostic['sign_from_evidence']=sign
        eligible.append(dict(context=context,unknown_gain=gain_unknown,unknown_survival=survival_unknown,
                             isolated_contrast=contrast,recorded_contrast=window,protocol_choice=decision))
    covered_events=not any(s['unresolved'] for s in stats.values())
    covered_muscles=not lo.support.missing
    return dict(source=ARCHIVE,graph=GRAPH_ID,scope='candidate nerve map, archived spikes only',
                assignments=stats,active_assigned=dict(active),
                two_sided_right_pitch_targets=eligible,
                calibration='check effector identity, sham and isolated event with silent decay',
                falsification='independent two-event trace with measured interval and same load',
                unique_excitation_on_recorded_prefix=not any(s['first_divergence'] for s in stats.values()),
                motor_projection=lo.coverage,
                complete_event_coverage=covered_events,complete_muscle_coverage=covered_muscles,
                complete_coverage=covered_events and covered_muscles,
                biological_validation=False)


def run():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path)
    p.add_argument('--observations',type=Path)
    p.add_argument('--output',type=Path,default=Path('motor-study.json'))
    args=p.parse_args()
    events,stop=schedules()
    out=summarize(events,json.loads(args.observations.read_text()) if args.observations else (),
                  json.loads(args.study.read_text()) if args.study else {},stop=stop)
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('IDENTIFICATION',json.dumps(out,allow_nan=False),flush=True)


if __name__=='__main__':
    run()
