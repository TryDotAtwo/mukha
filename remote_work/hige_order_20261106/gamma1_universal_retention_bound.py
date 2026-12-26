"""Bound the direct local trace in the pinned artificial MaleCNS profile.

After tick zero, old x, c and drive contribute to induction before the new
spikes are read. At tick zero the integration is skipped. With x=c=m=drive=0
initially and binary spikes, x <= 1/(1-ax) <= 1+tx/h and c, drive <= gain/h.
The exposure is a positive integral of x(s)c(s) with passive m decay.
Its upper bound is x_max*(gain/h)*tm*(1-dm), so the cap on m is invariant
over both induction settings and through any checkpoint reached from zero.

The probe compares keep/erase at identical pre-spike and resource r. The
normalized release difference is at most 1-exp(-m) <= m. This says nothing
about resource or network effects if the two states have different histories.
"""

import ast
import hashlib
import math
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path


PROFILE = 'male_cns_artificial_profile_20261122.py'
OWNER = 'apl_local_plastic_off_owner_20261122.py'
SOURCE_SHA256 = {
    PROFILE: '5ee9c1bc832505e20b737b735940b9b3d30052c71d0b9940866e6b14cba2bc90',
    OWNER: 'ec9e0fb089b24b60180594067af16bd2950bf3cc387538ab5ec13a1830ba6759',
    'apl_local_spike_bridge_20261122.cu':
        '76d271e04c9fa2fe22abd46ed62f442c80714922452d735bfb8b0ba6308ed55e',
    'apl_combined_cpu_reference_20261122.py':
        'a115413e760bb8a1887d937e723873d79b6f0d57caf7c27a584b45c28dee7572',
}
DELAYS_SECONDS = (120, 150)
THRESHOLD = Fraction('1e-12')


def _load_inputs(runtime_dir):
    import numpy as np

    sources = {}
    for name, expected in SOURCE_SHA256.items():
        data = (runtime_dir / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f'Pinned production input differs: {name}')
        sources[name] = data

    # Run only the pinned profile assignment and pure helpers, with no torch or CUDA import.
    profile = ast.parse(sources[PROFILE], filename=PROFILE)
    assignment, = (
        statement for statement in profile.body if isinstance(statement, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == 'GROUPS' for target in statement.targets)
    )
    scope = {'np': np, 'math': math}
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), PROFILE, 'exec'), scope)
    groups = scope['GROUPS']
    if groups.shape != (2, 7) or groups.dtype != np.float64:
        raise ValueError('Unexpected local group layout')

    # Both production profile branches set the point clock in milliseconds.
    steps_ms = {}
    for function_name, key in (('load_boundary', 'dt_ms'), ('create_circuit', 'dt')):
        function, = (node for node in profile.body if isinstance(node, ast.FunctionDef)
                     and node.name == function_name)
        value, = (ast.literal_eval(value) for node in ast.walk(function) if isinstance(node, ast.Dict)
                  for name, value in zip(node.keys, node.values)
                  if isinstance(name, ast.Constant) and name.value == key)
        steps_ms[key] = value
    if steps_ms != {'dt_ms': .1, 'dt': .1}:
        raise ValueError('Unexpected APL on/off time-step contract')

    owner = ast.parse(sources[OWNER], filename=OWNER)
    helpers = [node for node in owner.body if isinstance(node, ast.FunctionDef)
               and node.name in ('_conv', '_coefficients')]
    if len(helpers) != 2:
        raise ValueError('Missing owner coefficient helper')
    exec(compile(ast.Module(body=helpers, type_ignores=[]), OWNER, 'exec'), scope)
    h = steps_ms['dt'] / 1000.
    coefficients = scope['_coefficients'](groups, h)
    if coefficients.shape != (2, 7) or coefficients.dtype != np.float64:
        raise ValueError('Unexpected local coefficient layout')
    return h, groups.tolist(), coefficients.tolist()


def _step(state, tick, pre, teacher, induction, group, coeff, step):
    x, c, m, r, drive = state
    _, _, _, _, u0, eta, gain = group
    ax, bc, dm, rr, one_bc, ca, cab = coeff
    if tick:
        exposure = x * (c * cab + drive * (ca - cab))
        m = m * dm + (eta * exposure if induction else 0.)
        x *= ax
        c = c * bc + drive * one_bc
        r = 1. - (1. - r) * rr
    release = pre * (u0 * math.exp(-m)) * r
    return (x + pre, c, m, r - release, (gain / step) * teacher), release / u0


def _decimal(fraction):
    return Decimal(fraction.numerator) / Decimal(fraction.denominator)


def _decimal_coefficients(step, group):
    tx, tc, tm, tr, *_ = group
    ax, bc, dm, rr = tuple((-step / tau).exp() for tau in (tx, tc, tm, tr))
    decay = 1 / tm

    def convolution(rate):
        delta = rate - decay
        return dm * (1 - (-delta * step).exp()) / delta if delta else dm * step

    return ax, bc, dm, rr, 1 - bc, convolution(1 / tx), convolution(1 / tx + 1 / tc)


def _up(value):
    return math.nextafter(value, math.inf)


def _fp64_caps(coeff, group, step):
    ax, bc, dm, _, one_bc, ca, cab = coeff
    _, _, _, _, _, eta, gain = group
    # Slack covers ordinary FP64 roundoff. Upward evaluation also encloses fused multiply-add.
    x, c, m = 201., 101., 50000.
    drive = _up(gain / step)
    exposure = _up(x * _up(_up(c * cab) + _up(drive * _up(ca - cab))))
    if (_up(_up(x * ax) + 1.) > x
            or _up(_up(c * bc) + _up(drive * one_bc)) > c
            or _up(_up(m * dm) + _up(eta * exposure)) > m):
        raise ValueError('FP64 enclosure is not invariant under the pinned coefficients')
    return x, c, m, drive


def _check_scalar_path(group, coeff, decimal_coeff, step, fp64_caps):
    initial = (0., 0., 0., 1., 0.)
    on, emitted = _step(initial, 0, 1, 1, True, group, coeff, step)
    off, off_emitted = _step(initial, 0, 1, 1, False, group, coeff, step)
    if (on != (1., 0., 0., 1. - group[4], group[6] / step)
            or off != on or emitted != 1. or off_emitted != emitted):
        raise ValueError('First tick must store input spikes without integrating them')

    on, _ = _step(on, 1, 1, 1, True, group, coeff, step)
    off, _ = _step(off, 1, 1, 1, False, group, coeff, step)
    first_m = (Decimal(str(group[5])) * Decimal(str(group[6])) / Decimal(str(step))
               * (decimal_coeff[5] - decimal_coeff[6]))
    if off[2] != 0. or first_m <= 0 or not math.isclose(on[2], float(first_m), rel_tol=1e-12):
        raise ValueError('First induction must use the previous tick traces')

    trained_ticks = 20000
    for tick in range(2, trained_ticks):
        on, _ = _step(on, tick, 1, 1, True, group, coeff, step)
        off, _ = _step(off, tick, 1, 1, False, group, coeff, step)
    x, c, m, drive = fp64_caps
    if not (0. < on[0] <= x and 0. < on[1] <= c and 0. < on[2] <= m
            and 0. <= on[3] <= 1. and 0. < on[4] <= drive and off[2] == 0.):
        raise ValueError('Maximal binary trains violate the scalar induction checks')

    blank = initial
    for tick in range(4):
        blank, emitted = _step(blank, tick, 0, 0, True, group, coeff, step)
        if blank != initial or emitted != 0.:
            raise ValueError('Zero-input zero-state control acquired a trace or emitted')

    after, emitted = _step(on, trained_ticks, 0, 0, False, group, coeff, step)
    expected_recovery = 1. - (1. - on[3]) * coeff[3]
    if (after[2] != on[2] * coeff[2] or after[4] != 0. or emitted != 0.
            or not after[0] < on[0] or after[3] != expected_recovery):
        raise ValueError('Switching induction off must preserve passive evolution')
    return {'maximal_train_ticks': trained_ticks, 'tick_0_m': 0., 'tick_1_m': float(first_m),
            'maximal_train_induction_on_m': on[2], 'maximal_train_induction_off_m': off[2],
            'switched_off_next_m': after[2], 'zero_input_m': blank[2]}


def _retention_rows(group, coeff, step, m_cap, fp64_cap):
    tau_m = Fraction(str(group[2]))
    passive_fp64 = fp64_cap
    fp64_enclosure = fp64_cap
    elapsed_updates = 0
    rows = []
    for seconds in DELAYS_SECONDS:
        updates = Fraction(seconds) / step
        if updates.denominator != 1:
            raise ValueError('Probe falls between profile ticks')
        # From the next tick after an emission: N-1 silent ticks and one probe tick.
        # Immediately before that probe's release, the m decay has been applied N times.
        for _ in range(elapsed_updates, updates.numerator):
            passive_fp64 *= coeff[2]
            fp64_enclosure = _up(fp64_enclosure * coeff[2])
        elapsed_updates = updates.numerator
        powers_of_two = int(Fraction(seconds) / tau_m)
        exact_upper = m_cap / (2 ** powers_of_two)
        if (exact_upper >= THRESHOLD or not math.isfinite(fp64_enclosure)
                or not 0. <= passive_fp64 <= fp64_enclosure < float(THRESHOLD)):
            raise ValueError(f'Retention bound did not clear the threshold at {seconds} s')
        release_keep = (group[4] * math.exp(-passive_fp64)) / group[4]
        rows.append({'seconds': seconds,
                     'ordinarily_decaying_ticks_including_probe': elapsed_updates,
                     'probe_tick_offset_from_checkpoint_next_tick': elapsed_updates - 1,
                     'real_upper_bound_logically_below_threshold': True,
                     'coarse_exact_real_bound_m_divided_by_2_to_the_power': powers_of_two,
                     'coarse_real_bound_decimal': str(_decimal(exact_upper)),
                     'exponential_real_bound_decimal': str(_decimal(m_cap) *
                                                            (-_decimal(Fraction(seconds) / tau_m)).exp()),
                     'scalar_fp64_m_from_enclosure_starting_value': passive_fp64,
                     'fp64_m_rounded_up_enclosure': fp64_enclosure,
                     'scalar_fp64_release_difference_at_r_equal_1': abs(1. - release_keep)})
    return rows


def evaluate(runtime_dir: Path) -> dict:
    """Return JSON-safe evidence using only the pinned sources in ``runtime_dir``."""
    h, groups, coefficients = _load_inputs(Path(runtime_dir))
    step = Fraction(str(h))
    results = []
    with localcontext() as context:
        context.prec = 80
        for index, (group, coeff) in enumerate(zip(groups, coefficients)):
            if not all(math.isfinite(value) and value > 0 for value in group) or not group[4] < 1:
                raise ValueError('Nonpositive, nonfinite or out-of-domain group parameter')
            tx, _, tm, _, _, eta, gain = map(lambda value: Fraction(str(value)), group)
            if (not all(math.isfinite(q) and q > 0 for q in coeff)
                    or not all(0. < q < 1. for q in coeff[:5]) or not coeff[5] >= coeff[6]):
                raise ValueError('Nonpositive, nonfinite or non-monotone owner coefficient')

            # Independent high-precision integration versus the actual owner's FP64 coefficients.
            exact_coeff = _decimal_coefficients(_decimal(step), [Decimal(str(value)) for value in group])
            if not all(math.isclose(actual, float(expected), rel_tol=1e-13)
                       for actual, expected in zip(coeff, exact_coeff)):
                raise ValueError('Owner coefficient disagrees with independent closed form')

            # With a=step/tx, exp(a) >= 1+a gives 1/(1-exp(-a)) <= 1+1/a.
            x_cap, drive_cap = 1 + tx / step, gain / step
            m_cap = eta * x_cap * drive_cap * tm
            fp64_caps = _fp64_caps(coeff, group, h)
            scalar = _check_scalar_path(group, coeff, exact_coeff, h, fp64_caps)
            results.append({'group_index': index, 'parameters': group, 'owner_fp64_coefficients': coeff,
                            'real_invariant_caps': {'x': str(x_cap), 'c': str(drive_cap),
                                                    'drive': str(drive_cap), 'm': str(m_cap)},
                            'fp64_invariant_ceilings': dict(zip(('x', 'c', 'm', 'drive'), fp64_caps)),
                            'scalar_control': scalar,
                            'retention': _retention_rows(group, coeff, step, m_cap, fp64_caps[2])})
    return {'status': 'current_direct_local_retention_rejected',
            'scope': 'All admissible binary presynaptic and teacher schedules from the pinned zero '
                     'local initialization. The probe holds presynaptic event and resource fixed.',
            'initial_local_state_x_c_m_r_drive': [0., 0., 0., 1., 0.],
            'parameter_order': ['tau_x', 'tau_c', 'tau_m', 'tau_r', 'u0', 'eta', 'gain'],
            'step_seconds': h, 'normalized_release_difference_threshold': float(THRESHOLD),
            'new_induction_during_retention': False, 'full_graph_simulated': False,
            'cuda_executed': False, 'biological_acceptance': False,
            'sources_sha256': SOURCE_SHA256.copy(), 'groups': results}
