"""Replay timing and the motor inputs separately. No neural rerun or fit."""
from collections import defaultdict
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np

from .bilateral_tibia import primary_pools
from .learning_gate import DELAY_NS, MODEL_TICK_NS
from .live_thermal_bench import DT_S, GRAPH_ID, mechanical_control, published, source_body
from .pitch_response import assign
from .pitch_synaptic_memory import _DT_S, _MEMORY_DECAY
from .point_frontier import chemistry
from .resident_pilot import MOTOR_BODIES
from .thermal_escape_replay import A, B, C, DELAY, DT_MS, REFRACTORY, RESET, REST, THRESHOLD
from .vertical_archives import read_archive

SUSTAINED = ('https://github.com/TryDotAtwo/mukha/releases/download/visual-sustained-20261229/visual-sustained.zip',
             '09fd62369710c9803bcbfe845bcc5a0477c716e25616c8a3152a68bbebe0590b')


def histories():
    result = {}
    with read_archive(SUSTAINED) as z:
        meta = json.loads(z.read('sustained_manifest.json'))
        for d in meta['members']:
            info = json.loads(z.read(d+'/live.json'))
            if (info['graph'] != GRAPH_ID or info['model'] != meta['point_model'] or
                    info['induction'] or info['spatial_apl'] or info['dt_ms'] != DT_MS):
                raise ValueError('different neural configuration')
            with np.load(BytesIO(z.read(d+'/live.npz')), allow_pickle=False) as f:
                row = {k: f[k] for k in ('events','monitor','volts','vehicle','posture','motor_ids')}
            row['info'] = info
            row['motor'] = row['events'][np.isin(row['events'][:,1], MOTOR_BODIES)]
            if row['motor'].tolist() != info['motor'] or row['motor_ids'].tolist() != list(MOTOR_BODIES):
                raise ValueError('motor schedule')
            result[info['name']] = row
    with read_archive(meta['pulse_and_motor_off']) as z:
        with np.load(BytesIO(z.read('ambient-response/ambient.npz')), allow_pickle=False) as f:
            for name, row in result.items():
                row['off'] = f[name+'_motor_off_craft']
    return result


def compare(replay, measured):
    if replay.shape != measured.shape or not np.isfinite(replay).all():
        raise ArithmeticError('replay contains invalid samples')
    diff = np.argwhere(replay != measured)
    if not len(diff):
        return dict(matched=True)
    i, j = map(int, diff[0])
    return dict(matched=False, first=[i, j, float(measured[i,j]), float(replay[i,j])],
                count_by_column=(replay != measured).sum(0).tolist(),
                max_abs_by_column=abs(replay - measured).max(0).tolist())


def physical(a, xml, hist, out):
    result = {}
    for pose, row in hist.items():
        angle, n = row['info']['angle_deg'], row['info']['end_tick']
        _, silent = mechanical_control(a, xml, angle, row['motor'][:0], n)
        off = compare(silent, row['off'])
        out[pose+'_silent_vehicle'] = silent
        print('OFF', pose, json.dumps(off), flush=True)
        for source in [pose]+[k for k in hist if k != pose]:
            other = hist[source]
            if other['info']['end_tick'] != n:
                raise ValueError('exposure')
            posture, vehicle = mechanical_control(a, xml, angle, other['motor'], n)
            key = pose+'_'+source
            diagonal = None
            if source == pose:
                diagonal = {k:compare(r,row[k]) for k,r in [('posture',posture),('vehicle',vehicle)]}
                print('DIAGONAL', key, json.dumps(diagonal), flush=True)
            if not np.array_equal(vehicle[:,0], silent[:,0]):
                raise ValueError('plant clock')
            err = np.degrees(abs(vehicle[:,2]) - abs(silent[:,2]))
            applied = vehicle[:,1] - silent[:,1]
            hits = np.flatnonzero(applied)
            result[key] = dict(pose_deg=angle, recorded_at_deg=other['info']['angle_deg'],
                diagonal=diagonal, off=off,
                contact_peak=posture[:,4:6].max(0).tolist(),
                first_applied_plant_tick=int(vehicle[hits[0],0]) if len(hits) else None,
                applied_min=float(applied.min()), applied_max=float(applied.max()),
                mean_abs_error_delta_deg=float(err.mean()), end_abs_error_delta_deg=float(err[-1]))
            print('POSE', key, json.dumps(result[key]), flush=True)
            out[key+'_posture'] = posture
            out[key+'_vehicle'] = vehicle
    return result


def terminal(a, units, labels, row, y, by, retained):
    column, = np.flatnonzero(row['monitor'] == y)
    voltage = row['volts'][:, column]
    n = len(voltage)
    net, pos, neg, bonus = np.zeros((4, n))
    sources = []
    ignore = defaultdict(int)
    for x, edge, contacts in a.inputs(y):
        if x not in by:
            continue
        w = float(units[a.lookup[x]]) * contacts
        arrivals = [t + DELAY for t in by[x] if t + DELAY < n]
        if not arrivals:
            continue
        if w == 0:
            ignore[labels[a.lookup[x]]] += len(arrivals) * contacts
            continue
        net[arrivals] += w
        if w > 0:
            pos[arrivals] += w
        else:
            neg[arrivals] += w
        # PitchSynapticMemory clips change in [-.5, 1]. Relax each
        # incoming gain independently, even without a presynaptic writer.
        factor = w if w > 0 else -w * .5
        addition = np.nextafter(retained[arrivals] * factor, np.inf)
        bonus[arrivals] = np.nextafter(bonus[arrivals] + addition, np.inf)
        sources.append((x, int(edge), contacts, w, len(arrivals), a.kind[x]))
    v, g, ready = REST, 0., 0
    spiked = []
    peak = REST
    for t, addition in enumerate(net):
        if t >= ready:
            v = REST + A*(v - REST) + C*g
            peak = max(peak, v)
            if v > THRESHOLD:
                spiked.append(t)
                v, g, ready = RESET, 0., t+REFRACTORY
            else:
                g = B*g + addition
        if v != voltage[t]:
            raise ArithmeticError(('motor replay', y, t, float(voltage[t]), float(v)))
    if spiked != by.get(y, []):
        raise ArithmeticError(('motor spikes', y, by.get(y), spiked))
    report = dict(spikes=spiked, voltage_samples_matched=n, peak_before_reset_mv=float(peak),
                  positive_sources=sum(w>0 for _,_,_,w,_,_ in sources),
                  negative_sources=sum(w<0 for _,_,_,w,_,_ in sources),
                  zero_weight_contact_arrivals=dict(ignore), arriving_sources=sources)
    if spiked:
        return report
    # Until the first spike the linear filter is monotone in every
    # signed current. The net sum is the one observed above. Add an
    # optimistic increment and round intermediate bounds upward.
    def up(value):
        return math.nextafter(float(value), math.inf)
    best = np.empty(n)
    v, g = REST, 0.
    p, pg, i, ig = 0., 0., 0., 0.
    required = math.inf
    for t in range(n):
        v = up(up(REST + up(A * up(v - REST))) + up(C*g))
        best[t] = v
        g = up(up(B*g) + up(net[t] + bonus[t]))
        # A distinct real-arithmetic diagnostic, fixed inhibition.
        p, i = A*p + C*pg, A*i + C*ig
        if p > 0:
            required = min(required, (THRESHOLD - REST - i)/p)
        pg, ig = B*pg + pos[t], B*ig + neg[t]
    crosses = np.flatnonzero(best > THRESHOLD)
    report.update(first_possible_tick=int(crosses[0]) if len(crosses) else None,
                  upper_peak_mv=float(best.max()), upper_tick=int(best.argmax()),
                  fixed_inhibition_excitatory_gain_infimum=float(required) if math.isfinite(required) else None)
    return report


def main():
    if (DT_S != _DT_S or DT_S*1e9 != MODEL_TICK_NS or DT_MS != DT_S*1000 or
            DELAY_NS % MODEL_TICK_NS or min(A,B,C) < 0):
        raise ValueError('clock or monotone response changed')
    root, out = Path('resources'), Path('vertical')
    root.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    hist = histories()
    a, _, _, _ = published(root)
    data = {}
    report = dict(graph=GRAPH_ID, source=SUSTAINED, threshold_mv=THRESHOLD, delay_ns=DELAY_NS,
                  biological_acceptance=False, learning_tested=False)
    report['physical'] = physical(a, source_body(root), hist, data)
    np.savez_compressed(out/'crossed.npz', **data)
    def save():
        (out/'crossed.json').write_text(json.dumps(report, allow_nan=False, indent=2)+'\n')
    save()
    spec, labels, lock = chemistry(a, root)
    units, _ = assign(a, root, spec, labels, lock, 'no_current')
    n = max(row['info']['end_tick'] for row in hist.values())
    retained = np.empty(n)
    limit = 1.
    for _ in range(DELAY_NS // MODEL_TICK_NS):
        limit = math.nextafter(limit * _MEMORY_DECAY, math.inf)
    for t in range(n):
        retained[t] = limit
        limit = math.nextafter(limit * _MEMORY_DECAY, math.inf)
    report['retained_change_upper'] = float(retained[0])
    report['terminals'] = {}
    report['pool_spikes'] = {}
    groups = primary_pools(a.ids)
    for name, row in hist.items():
        by = defaultdict(list)
        for t, x in row['events']:
            by[int(x)].append(int(t))
        report['pool_spikes'][name] = extra = {
            k: {str(b):by.get(b,[]) for b in group}
            for k,group in zip(('right_ext','right_flex','left_ext','left_flex'),groups,strict=True)}
        print('POOLS', name, json.dumps(extra), flush=True)
        cells = report['terminals'][name] = {}
        for y in MOTOR_BODIES:
            cells[y] = r = terminal(a, units, labels, row, y, by, retained)
            brief = {k:v for k,v in r.items() if k!='arriving_sources'}
            print('MOTOR', name, y, json.dumps(brief, allow_nan=False), flush=True)
        save()


if __name__ == '__main__':
    main()
