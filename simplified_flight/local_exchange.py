"""Matched heat schedules. Isolate PPL timing at the actual selected MBON11 inputs.

This is a local frozen-input experiment. Contingent and yoked denote
two archived sensory histories. Neither arm learned when recorded.
"""
from collections import defaultdict
from io import BytesIO
import json
from hashlib import sha256
from .thermal_access import NONREFRACTORY_ID
from .live_signed_point import LivePoint, A, B, C, REST, RESET, THRESHOLD
from pathlib import Path

import numpy as np

from .leg_sources import SIGNS, conditional, fetch, CLOCK, LABELS
from .terminal_events import EXCHANGE, read_archive
from .local_expression import (GRAPH_ID, PAIRS_SHA, parent, bindings_for, partition,
    published, assign, FlightVision, Topology, DT_MS, DELAY, REFRACTORY, compare, delta)

ARMS = ('contingent', 'yoked')


def schedules(spec, unit, variant, top):
    # exchange.npz starts at heater availability. Take the earlier physical
    # history from the sustained warm arm, only after agreement over the
    # entire overlapping interval before schedules separate.
    with read_archive(SIGNS) as z:
        warm, = [name for name in z.namelist() if name.endswith('/response.json')
                 and json.loads(z.read(name))['condition'] == 'warm-' + variant]
        meta = json.loads(z.read(warm))
        if (meta['graph'] != GRAPH_ID or meta['profile'] != spec or meta['induction']
                or meta['graded_pairs'] != top.owned or meta['dt_s'] != DT_MS / 1000):
            raise ValueError('incompatible prehistory')
        with np.load(BytesIO(z.read(warm[:-4] + 'npz')), allow_pickle=False) as data:
            if not np.array_equal(data['effective_point_mv_per_contact'], unit):
                raise ValueError('different point chemistry')
            old = {float(k):data[k + '_events'] for k in meta['episodes'] if k != 'blind'}
    # The archived publisher (ab526d3) binds its exception and clock
    # inside the circuit, before explicit context fields were introduced.
    owners = LivePoint(top, unit, ()).owners
    config = (GRAPH_ID,A,B,C,REST,RESET,THRESHOLD,REFRACTORY,DT_MS,DELAY,
              NONREFRACTORY_ID,tuple(o.config_sha256 for o,_ in owners))
    digest = sha256(repr(config).encode('utf8'))
    digest.update(unit.astype('<f8',copy=False))
    with read_archive(EXCHANGE) as z:
        for name in sorted(k for k in z.namelist() if k.endswith('/exchange.json')):
            info = json.loads(z.read(name))
            c = info['context']
            if (c['graph'] != GRAPH_ID or c['condition'] != 'sham-' + variant or c['occluded']
                    or c['dt_s'] != meta['dt_s'] or c['circuit'] != digest.hexdigest()
                    or c['mode'] != 'induction-off' or info['mode'] != 'induction-off'
                    or info['yoke_follows_own_threshold'] is not None):
                raise ValueError('different exchange context')
            cmds = info['commands']
            s, t = cmds
            stride = round(c['vehicle_dt_s']/c['dt_s'])
            start = round(c['heating'][0]/c['dt_s'])
            n = start + len(s)*stride
            fork = info['first_tick']
            if (len(s) != len(t) or sorted(s) != sorted(t) or s == t or n != meta['ticks']
                    or fork <= start or any(set(u[:(fork-start)//stride]) != {'1'} for u in cmds)
                    or fork != start + stride*next(i for i in range(len(s)) if s[i] != t[i])):
                raise ValueError('nonmatched schedules')
            reference = old[float(info['tilt'])]
            shared = reference[(reference[:,0] >= start) & (reference[:,0] < fork)]
            earlier = reference[reference[:,0] < start]
            rows = []
            with np.load(BytesIO(z.read(name[:-4] + 'npz')), allow_pickle=False) as f:
                for arm in ARMS:
                    events = f[arm + '_events']
                    if not np.array_equal(events[events[:,0] < fork], shared):
                        raise ValueError(('warm overlap differs', name, arm, len(shared)))
                    by = defaultdict(list)
                    for tick, b in np.concatenate([earlier, events]):
                        by[int(b)].append(int(tick))
                    if any(v[0] < 0 or v[-1] >= n or v != sorted(set(v)) for v in by.values()):
                        raise ValueError('nonbinary or unordered spikes')
                    rows.append(by)
            yield dict(tilt_deg=float(info['tilt']), commands=cmds, dose_s=info['dose_s'],
                       thermal_start=start, fork=fork, stop=n, prefix_events=len(earlier),
                       overlap_events=len(shared), actuators=c['actuators']), rows


def schedule_stats(teachers, group, n, h):
    # Exact integral up to n*h for a rectangular drive of one tick per
    # event followed by first-order clearance. Independent of eligibility.
    from math import exp, expm1, fsum
    tau, gain = group[1], group[6]
    at_end = gain/h * (-expm1(-h/tau))
    tail = fsum(at_end*tau*exp(-((n-1)-t)*h/tau) for t in teachers)
    return dict(count=len(teachers), total=gain*len(teachers),
                area_at_end=gain*len(teachers)-tail, remaining_area=tail)


def first(a, b):
    return min(set(a)^set(b), default=None)


def contrast(a, unit, target, roles, inputs, schedules, n, groups, coeff, h):
    # Row 0 replays static weights. Row 1 depletes the same selected
    # resources. Rows 2,3 use identical inputs apart from the local
    # modulator channel. Even direct point input from PPL is held fixed.
    net = np.zeros((4,n))
    first_arrival = None
    first_pre = None
    affected = 0
    absolute = np.zeros(2)
    largest = np.zeros(2)
    final = np.zeros(3)
    active = 0
    for x, edge, m in a.inputs(target):
        pre = [t for t in inputs[x] if t + DELAY < n]
        if not inputs[x]:
            continue
        at = np.asarray(pre, dtype=np.intp) + DELAY
        w = float(unit[a.lookup[x]])
        full = w*m
        net[0,at] += full
        if edge not in roles:
            net[1:,at] += full
            continue
        source, teacher, k, s = roles[edge]
        if x != source:
            raise ValueError('selected pair')
        g = groups[k]
        cf = coeff[k]
        us, alt = schedules[teacher]
        active += 1
        p = set(pre)
        # Preserve local molecular states through the last recorded tick,
        # even for releases that would arrive after the recording ends.
        all_pre = set(inputs[x])
        off = left = right = (0.,0.,0.,1.,0.)
        pair_changed = False
        for t in range(n):
            b = int(t in all_pre)
            off, u = parent._step(off, t, b, int(t in us), False, g, cf, h)
            left, v = parent._step(left, t, b, int(t in us), True, g, cf, h)
            right, z = parent._step(right, t, b, int(t in alt), True, g, cf, h)
            if t not in p:
                continue
            arrived = t + DELAY
            net[1:,arrived] += full + s*w*(np.array([u,v,z])-1.)
            dif = np.array([abs(v-u),abs(v-z)])
            absolute += dif*s
            largest = np.maximum(largest,dif)
            if w and v != z:
                pair_changed = True
                if first_arrival is None or first_arrival > arrived:
                    first_arrival = arrived
                    first_pre = x
        final += s*np.array([left[2], right[2], abs(left[2]-right[2])])
        affected += int(pair_changed)
    old, base, on, swap = compare(net)
    if old[0] != inputs[target]:
        raise ArithmeticError(('static mismatch', target, first(old[0], inputs[target])))
    effect = delta(on, swap)
    if effect['first_changed_spike'] is not None and (
            first_arrival is None or effect['first_changed_spike'] <= first_arrival):
        raise ArithmeticError('postsynaptic event precedes potential input')
    return dict(static_spikes=old[0], depletion_spikes=base[0], induced_spikes=on[0],
                swap_spikes=swap[0], static_match=True, recruited_pairs=active,
                induced_vs_depletion=delta(on,base), swap_vs_induced=effect,
                changed_pairs=affected, first_arrival=first_arrival, first_pre=first_pre,
                absolute_contact_release=absolute.tolist(), peak_release=largest.tolist(),
                end_mark_contact_sum=final.tolist())


def main():
    root = Path('resources')
    root.mkdir(exist_ok=True)
    with bindings_for(Path(parent.__file__).parent) as folder:
        h, groups, coeff = parent._load_inputs(folder)
    groups = [list(map(float,g)) for g in groups]
    coeff = [list(map(float,r)) for r in coeff]
    a, _, paths, _ = published(root)
    roles = partition(a)
    if NONREFRACTORY_ID in roles:
        raise ValueError('target lacks standard refractory period')
    fetch(CLOCK,LABELS,root)
    spec, original, labels, lock = conditional(root,a,root)
    variant = 'no_current'  # only archived exchange with distinct, equal-dose schedules
    unit, _ = assign(a,root,spec,labels,lock,variant)
    vision = FlightVision.from_files(root/'status.csv',root/'body_ids.npy',ray_profile='mcns')
    top = Topology(a,paths,vision,original)
    dest = {a.lookup[y] for y in roles}
    if any(dest.intersection(map(int, ix)) for op in top.operators for ix in op[:2]):
        raise ValueError('non-point target')
    report = dict(graph=GRAPH_ID, mask_sha256=PAIRS_SHA, sources=[SIGNS,EXCHANGE],
                  legacy_refractory_exception=NONREFRACTORY_ID, dt_s=h, point_delay=DELAY, chemistry=variant, parameters=groups,
                  scope='conditional local replay only, historical point vision and recorded movement',
                  release_columns=['original induction vs depletion','teacher swap vs original induction'],
                  mark_columns=['original induction','teacher swap','absolute contrast'],
                  cases=[])
    print('ORIGINS',json.dumps(report,allow_nan=False))
    for case, rows in schedules(spec,unit,variant,top):
        n = case['stop']
        case['motor_first'] = min((t for b in case['actuators']
            if (t:=first(rows[0][b],rows[1][b])) is not None),default=None)
        case['outputs'] = {}
        for y, role in sorted(roles.items()):
            teachers = {(b,k) for x,b,k,s in role.values()}
            info = {}
            for b,k in teachers:
                x,z = (r[b] for r in rows)
                info[b] = dict(first=first(x,z),common=len(set(x)&set(z)),
                               trains=[x,z], drive=[schedule_stats(v,groups[k],n,h) for v in (x,z)])
            details = {}
            for j, arm in enumerate(ARMS):
                trains = {b:(set(rows[j][b]),set(rows[1-j][b])) for b,k in teachers}
                details[arm] = contrast(a,unit,y,role,rows[j],trains,n,groups,coeff,h)
            summary = dict(kind=a.kind[y],teachers=info,
                     recorded_first=first(rows[0][y],rows[1][y]),
                     selected_kc_first=min((t for x,b,k,s in role.values()
                          if (t:=first(rows[0][x],rows[1][x])) is not None),default=None),
                     arms=details)
            print('SWAP',case['tilt_deg'],y,json.dumps(summary,allow_nan=False),flush=True)
            case['outputs'][y] = summary
        print('CHRONOLOGY',json.dumps({k:v for k,v in case.items() if k!='outputs'},allow_nan=False))
        report['cases'].append(case)
    if not {np.sign(r['tilt_deg']) for r in report['cases']} >= {-1,1}:
        raise ValueError('opposed recipients unavailable')
    Path('exchange_local.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
