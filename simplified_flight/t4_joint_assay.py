"""Compare simultaneous T4 conductances on CUDA with a passive CPU solution."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from .lamina_ort import LaminaOrt
from .native_t4_input_check import Anatomy, GRAPH_ID, IV_SOURCE_SHA, digest, exact
from .t4_joint_membrane import passive_step


TARGET = 99863
FAMILIES = ('Mi9', 'Mi1', 'Tm3')
BASELINE = (-52., -70.)
LEAK_MV = -56.
END_MS = 100.
SPLIT_MS = 38.
DELAY_MS = 1.8
RELEASE = {'release_tau_ms': 2., 'rise_mv': 2., 'release_midpoint_mv': -52., 'receptor_tau_ms': 4.}
STEPS = (.1, .05)
TOLERANCES = {'parity_mv': 2e-10, 'halving_mv': .15, 'halving_rin_gohm': .04, 'effect_floor': .001}
ARMS = {
    'base': (False, None, 0.), 'glu': (True, None, 0.),
    'ach': (False, 20., 0.), 'both': (True, 20., 0.),
    'late_ach': (False, 70., 0.), 'staggered': (True, 70., 0.),
    'ach_i': (False, 20., -1.), 'both_i': (True, 20., -1.),
}


def resolve(graph_dir, receptor_table, sources):
    anatomy = Anatomy(graph_dir, receptor_table)
    if anatomy.kind[TARGET] != 'T4d' or (TARGET, 174242, 29) not in anatomy.inputs(10112):
        raise ValueError('different T4d to VS witness')
    incoming = anatomy.inputs(TARGET)
    groups = {family: anatomy.typed(incoming, family) for family in FAMILIES}
    for family, witness in zip(FAMILIES, ((89949, 15305639, 14), (37568, 15305620, 3), (120016, 15305654, 3))):
        if witness not in groups[family]:
            raise ValueError(f'missing pinned {family} witness')
    anatomy.inputs.cache_clear()
    iv_path, dark_path = (sources / name for name in ('glu_iv_by_cell.json', 'dark_conductance.json'))
    iv, dark = (json.loads(path.read_bytes()) for path in (iv_path, dark_path))
    if iv['fig2f_source_sha256'] != IV_SOURCE_SHA or dark['source_sha256'] != IV_SOURCE_SHA:
        raise ValueError('different conductance source')
    leak = dark['mean_conductance_nS'][1]
    reversal = (iv['summary']['GFP']['somatic_reversal_mv_median'], -21.)
    maximum = (2. * dark['between_group_GFP_minus_RNAi_nS'], .10)
    parameters = {'capacitance_pf': 20. * leak, 'leak_ns': leak, 'leak_reversal_mv': LEAK_MV,
                  'reversal_mv': reversal}
    return groups, parameters, maximum, {path.name: digest(path) for path in (iv_path, dark_path)}


def specification(groups, parameters, maximum, dt):
    contacts = (groups['Mi9'], groups['Mi1'] + groups['Tm3'])
    bodies = tuple(sorted(pre for pairs in contacts for pre, _, _ in pairs))
    if len(set(bodies)) != len(bodies):
        raise ValueError('sources must be unique across receptor paths')
    index = {body: i for i, body in enumerate(bodies)}
    routes = []
    for pairs, reversal, baseline, total in zip(contacts, parameters['reversal_mv'], BASELINE, maximum):
        counts = [count for _, _, count in pairs]
        routes.append(LaminaOrt([index[pre] for pre, _, _ in pairs], [len(bodies)] * len(pairs), counts,
                                dt_ms=dt, delay_ticks=round(DELAY_MS / dt), chloride_mv=reversal, **RELEASE,
                                baseline_pre_mv=baseline, max_rate_per_contact_ms=(
                                    total / parameters['capacitance_pf'] / sum(counts))))
    return routes, bodies


def stimulus(routes, n, dt, withdraw, excite):
    voltage = np.empty((round(END_MS / dt), n), dtype=np.float64)
    glu, ach = (route.source_indices for route in routes)
    voltage[:, glu], voltage[:, ach] = BASELINE
    if withdraw:
        voltage[round(10. / dt):round(55. / dt), glu] = -56.
    if excite is not None:
        voltage[round(excite / dt):round((excite + 25.) / dt), ach] = -48.
    return voltage


def equilibrium(routes, parameters, current):
    g = parameters['capacitance_pf'] * np.array([route.baseline_conductance_rate_per_ms[0] for route in routes])
    return ((parameters['leak_ns'] * LEAK_MV + np.dot(g, parameters['reversal_mv']) + current)
            / (parameters['leak_ns'] + g.sum()))


def cpu_trial(routes, voltage, start, current, parameters, dt):
    states = [route.checkpoint() for route in routes]
    trace = np.empty(len(voltage))
    old = start
    for tick, sources in enumerate(voltage):
        for route in routes:
            route.advance(tick, sources[route.source_indices], np.array([old]))
        g = parameters['capacitance_pf'] * np.array([route.conductance_rate_per_ms[0] for route in routes])
        old = passive_step(old, dt_ms=dt, conductance_ns=g, current_pa=current, **parameters)
        trace[tick] = old
    for route, state in zip(routes, states):
        route.restore(state)
    return trace


def gpu_trials(routes, cases, starts, parameters, toolkit, dt):
    import torch

    from .lamina_ort_cuda import CudaLaminaOrt
    from .t4_joint_cuda import CudaT4Membrane

    stream = torch.cuda.Stream()
    count = next(iter(cases.values())).shape[1]
    split = round(SPLIT_MS / dt)
    with torch.cuda.stream(stream), ExitStack() as stack:
        owners = []
        for route in routes:
            owner = CudaLaminaOrt(route, stream, toolkit)
            stack.callback(owner.close)
            owners.append(owner)
        joint = CudaT4Membrane(*owners, toolkit, cap_pf=parameters['capacitance_pf'],
                               leak_ns=parameters['leak_ns'], leak_mv=LEAK_MV)
        stack.callback(joint.close)
        voltage = torch.empty(count + 1, dtype=torch.float64, device=stream.device)
        allowed = torch.ones_like(voltage, dtype=torch.uint8)
        baseline = tuple(owner.checkpoint() for owner in owners)
        traces = {}
        for arm, source in cases.items():
            for owner, initial in zip(owners, baseline):
                owner.restore(initial)
            joint.restore_clock(0)
            voltage[-1].fill_(starts[arm])
            drive = torch.as_tensor(source, device=stream.device)
            trace = torch.empty(len(drive), dtype=torch.float64, device=stream.device)
            current = ARMS[arm][2]

            def advance(begin, end):
                for tick in range(begin, end):
                    voltage[:-1].copy_(drive[tick])
                    for owner in owners:
                        owner.emit(tick, voltage)
                    for owner in owners:
                        owner.deliver(tick, voltage, allowed, enabled=False)
                    joint.enqueue(tick, voltage, current)
                    trace[tick].copy_(voltage[-1])

            if arm == 'both':
                try:
                    joint.enqueue(0, voltage, current)
                except ValueError:
                    premature_step_rejected = joint.tick == 0
                else:
                    premature_step_rejected = False
                advance(0, split)
                split_states = tuple(owner.checkpoint() for owner in owners)
                v_split = voltage[-1].clone()
                queued = [np.arange(split - route._delay, split) % len(state.history)
                          for state, route in zip(split_states, routes)]
                pending = [int(np.count_nonzero(state.history[indices] != initial.history[indices]))
                           for state, initial, indices in zip(split_states, baseline, queued)]
                advance(split, len(drive))
                final = tuple(owner.checkpoint() for owner in owners)
                tail = trace[split:].clone()
                for owner, state in zip(owners, split_states):
                    owner.restore(state)
                joint.restore_clock(split)
                voltage[-1].copy_(v_split)
                advance(split, len(drive))
                replayed = tuple(owner.checkpoint() for owner in owners)
                restored = (exact(tail.cpu().numpy(), trace[split:].cpu().numpy())
                            and all(a.tick == b.tick and a.config_sha256 == b.config_sha256
                                    and all(exact(getattr(a, k), getattr(b, k))
                                            for k in ('release', 'history', 'conductance'))
                                    for a, b in zip(final, replayed)))
            else:
                advance(0, len(drive))
            joint.check_failure()
            for owner in owners:
                owner.check_failure()
            traces[arm] = trace.cpu().numpy()
    return traces, {'pending_release_entries': pending, 'restore_bytewise': restored,
                    'premature_step_rejected': premature_step_rejected}


def contrasts(trace, dt):
    voltage = trace['both'] - trace['glu'] - trace['ach'] + trace['base']
    delayed = trace['staggered'] - trace['glu'] - trace['late_ach'] + trace['base']
    rin_gain = (trace['both'] - trace['both_i']) - (trace['ach'] - trace['ach_i'])
    early, late = round(20. / dt), round(70. / dt)
    return rin_gain, {'coincident_interaction_peak_mv': float(voltage[early:late].max()),
                      'staggered_interaction_peak_mv': float(delayed[late:].max()),
                      'staggered_interaction_min_mv': float(delayed[late:].min()),
                      'input_resistance_gain_peak_gohm': float(rin_gain[early:late].max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'receptor-table', 'sources', 'cuda-toolkit-bin', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if not args.preflight and args.output.exists():
        raise FileExistsError(args.output)
    groups, parameters, maximum, source_digests = resolve(args.graph_dir, args.receptor_table, args.sources)
    report = {'schema': 'mukha.t4-joint-membrane-assay.v1', 'graph_sha256': GRAPH_ID,
              'target': TARGET, 'inputs_pre_csr_contacts': groups, 'source_sha256': source_digests,
              'membrane': parameters, 'max_by_receptor_ns': maximum, 'dt_ms': STEPS, 'end_ms': END_MS,
              'split_ms': SPLIT_MS, 'delay_ms': DELAY_MS, 'release_and_receptor': RELEASE,
              'baseline_pre_mv': BASELINE, 'branches': ARMS, 'tolerances': TOLERANCES,
              'scope': 'single pinned T4d with synthetic presynaptic voltages and measured-scale conductances',
              'physiological_acceptance': False}
    saved, gpu_by_dt, rin_by_dt = {}, [], []
    if not args.preflight:
        import torch

        report['gpu'] = torch.cuda.get_device_name()
        if 'RTX 3070' not in report['gpu']:
            raise RuntimeError('expected local RTX 3070')
    for i, dt in enumerate(STEPS):
        routes, bodies = specification(groups, parameters, maximum, dt)
        cases = {arm: stimulus(routes, len(bodies), dt, w, a) for arm, (w, a, _) in ARMS.items()}
        starts = {arm: equilibrium(routes, parameters, current) for arm, (_, _, current) in ARMS.items()}
        cpu = {arm: cpu_trial(routes, source, starts[arm], ARMS[arm][2], parameters, dt)
               for arm, source in cases.items()}
        _, row = contrasts(cpu, dt)
        report[f'dt_{dt}'] = row
        if args.preflight:
            continue
        gpu, checks = gpu_trials(routes, cases, starts, parameters, args.cuda_toolkit_bin, dt)
        rin, gpu_metrics = contrasts(gpu, dt)
        row.update(checks)
        row['gpu'] = gpu_metrics
        row['parity_max_abs_mv'] = max(float(np.max(np.abs(cpu[arm] - gpu[arm]))) for arm in ARMS)
        for device, traces in (('cpu', cpu), ('gpu', gpu)):
            saved.update({f'dt{i}_{device}_{arm}': values for arm, values in traces.items()})
        gpu_by_dt.append(gpu)
        rin_by_dt.append(rin)
    if args.preflight:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    report['halving_max_abs_mv'] = max(float(np.max(np.abs(gpu_by_dt[0][arm] - gpu_by_dt[1][arm][1::2])))
                                       for arm in ARMS)
    report['halving_max_abs_rin_gain_gohm'] = float(np.max(np.abs(rin_by_dt[0] - rin_by_dt[1][1::2])))
    floor = TOLERANCES['effect_floor']
    passed = (report['halving_max_abs_mv'] < TOLERANCES['halving_mv']
              and report['halving_max_abs_rin_gain_gohm'] < TOLERANCES['halving_rin_gohm'])
    for dt in STEPS:
        row = report[f'dt_{dt}']
        gpu = row['gpu']
        passed &= (row['parity_max_abs_mv'] < TOLERANCES['parity_mv'] and row['restore_bytewise']
                   and row['premature_step_rejected']
                   and all(row['pending_release_entries']) and gpu['input_resistance_gain_peak_gohm'] > floor
                   and gpu['coincident_interaction_peak_mv'] > floor + max(0., gpu['staggered_interaction_peak_mv']))
    report['numerical_assay_pass'] = passed
    report['program_sha256'] = {name: digest(Path(__file__).with_name(name)) for name in (
        't4_joint_assay.py', 't4_joint_cuda.py', 't4_joint_cuda.cu', 't4_joint_membrane.py',
        'lamina_ort.py', 'lamina_ort_cuda.py', 'lamina_ort_cuda.cu')}
    args.output.mkdir()
    traces_path = args.output / 'traces.npz'
    np.savez_compressed(traces_path, **saved)
    report['traces_sha256'] = digest(traces_path)
    (args.output / 'result.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps({key: value for key, value in report.items() if key not in ('inputs_pre_csr_contacts',)},
                     indent=2, allow_nan=False))
    if not passed:
        raise RuntimeError('T4 numerical assay failed; see result.json')


if __name__ == '__main__':
    main()
