"""One-CPU APL Hines candidate, compared byte for byte with PassiveForest.

The compiled solver is explicitly fixed to the current-driven case: zero
synaptic conductance, fixed geometry, leak, resting voltage and dt, with
arbitrary finite initial voltage and externally changing injected current.
This benchmark only times the passive solve. It does not execute the graph.
"""
import argparse
import ast
import base64
import ctypes
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import unittest


HERE = Path(__file__).resolve().parent
REFERENCE = 'apl_passive_forest.py'
TEST = 'test_apl_passive_forest.py'
GEOMETRY = 'apl_morphology_cable.py'
PROFILE = 'male_cns_artificial_profile_20261122.py'
NATIVE = 'apl_hines_native_20261130.cpp'
RESULT = 'apl_hines_native_benchmark_20261130.json'
SLUG = 'trydotatwo/mukha-apl-native-hines-cpu-20261130'
INPUT_KERNEL = 'trydotatwo/mukha-apl-full-graph-cutover-20261121'
FLAGS = ('-std=c++17', '-O3', '-fno-fast-math', '-ffp-contract=off', '-fPIC', '-shared')


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class NativePassiveForest:
    """Immutable factorization, one reusable RHS, caller-owned FP64 I/O."""

    def __init__(self, library, forest, capacity_pf, leak_ns, leak_reversal_mv, dt_ms):
        import numpy as np

        self.n = forest.n
        if self.n > np.iinfo(np.int32).max or not math.isfinite(dt_ms) or dt_ms <= 0:
            raise ValueError('Unsupported passive step size or duration')
        order = np.asarray(forest.order, dtype=np.int64)
        parent = forest.parent.copy()
        axial = forest.axial.copy()
        capacity = forest._vector(capacity_pf, 'capacitance')
        leak = forest._vector(leak_ns, 'leak conductance')
        rest = forest._vector(leak_reversal_mv, 'leak reversal')
        if np.any(capacity <= 0) or np.any(leak < 0):
            raise ValueError('Capacitance and leak violate passivity')
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            mass = capacity / dt_ms
            diagonal = mass + leak + 0.0 + axial
            mask = parent >= 0
            np.add.at(diagonal, parent[mask], axial[mask])
            leak_drive = leak * rest

        lib = ctypes.CDLL(str(Path(library).resolve()))
        index = np.ctypeslib.ndpointer(dtype=np.int64, ndim=1, flags=('C_CONTIGUOUS', 'ALIGNED'))
        real = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags=('C_CONTIGUOUS', 'ALIGNED'))
        lib.apl_hines_factor.argtypes = (ctypes.c_int32, index, index, real, real)
        lib.apl_hines_factor.restype = ctypes.c_int32
        bad = lib.apl_hines_factor(self.n, order, parent, axial, diagonal)
        if bad:
            raise ValueError(f'Singular native passive forest at node {bad - 1}')

        lib.apl_hines_step.argtypes = (ctypes.c_int32, index, index, *([real] * 8))
        lib.apl_hines_step.restype = ctypes.c_int32
        self._solve = lib.apl_hines_step
        self._fixed = (order, parent, axial, diagonal, mass, leak_drive)
        for array in self._fixed:
            array.flags.writeable = False
        self._rhs = np.empty(self.n, dtype=np.float64)

    def step(self, voltage, injected_current, out):
        """Overwrite a separate caller-owned output array and return that array."""
        import numpy as np

        for array in (voltage, injected_current, out):
            if (not isinstance(array, np.ndarray) or array.dtype != np.float64
                    or array.shape != (self.n,) or not array.flags.c_contiguous
                    or not array.flags.aligned):
                raise ValueError('Expected contiguous aligned FP64 passive buffers of forest size')
        if (not out.flags.writeable or np.shares_memory(out, voltage)
                or np.shares_memory(out, injected_current)):
            raise ValueError('Passive output must be writable and disjoint from the input buffers')
        bad = self._solve(self.n, *self._fixed, voltage, injected_current, self._rhs, out)
        if bad:
            raise ValueError(f'Nonfinite native passive step at node {bad - 1}')
        return out


def compare(name, forest, capacity, leak, dt, rest, library, steps, repeats):
    import numpy as np

    spec = (forest, capacity, leak, rest, dt)
    start = time.perf_counter_ns()
    native = NativePassiveForest(library, *spec)
    setup_ns = time.perf_counter_ns() - start
    initial = np.linspace(rest - 2.05, rest + 1.45, forest.n, dtype=np.float64)
    zero = np.zeros(forest.n, dtype=np.float64)
    positive, negative = zero.copy(), zero.copy()
    positive[forest.order[-1]] = 73.0
    negative[forest.order[0]] = -31.0
    current = (positive, negative, zero, positive, zero)

    def reference(voltage, drive):
        return forest.step(voltage, capacity, leak, rest, drive, 0.0, 0.0, dt)

    def exact(phase, tick, expected, actual):
        bits_expected, bits_actual = expected.view(np.uint64), actual.view(np.uint64)
        mismatch = np.flatnonzero(bits_expected != bits_actual)
        if mismatch.size:
            node = int(mismatch[0])
            raise ValueError(
                f'{name} {phase} tick {tick} node {node}: Python {expected[node]:.17g} '
                f'({bits_expected[node]:016x}), native {actual[node]:.17g} ({bits_actual[node]:016x})')

    python = initial.copy()
    av, scratch = initial.copy(), np.empty_like(initial)
    active_delta = 0.0
    for tick in range(steps):
        if tick == steps // 2:
            # Restore only the actual state in a new native owner and new buffers.
            av = np.frombuffer(av.tobytes(), dtype=np.float64).copy()
            scratch = np.empty_like(av)
            native = NativePassiveForest(library, *spec)
        drive = current[tick % len(current)]
        python = reference(python, drive)
        native.step(av, drive, scratch)
        exact('continuation' if tick >= steps // 2 else 'initial', tick, python, scratch)
        if tick == 0:
            active_delta = float(np.max(np.abs(scratch - reference(initial, zero))))
        av, scratch = scratch, av
    if active_delta <= 0.0:
        raise ValueError('Injection was numerically inactive')
    terminal = sha(av.tobytes())

    python_ns, native_ns = [], []
    for repeat in range(repeats):
        def measure(use_native):
            voltage, temp = initial.copy(), np.empty_like(initial)
            begin = time.perf_counter_ns()
            for tick in range(steps):
                drive = current[tick % len(current)]
                if use_native:
                    native.step(voltage, drive, temp)
                    voltage, temp = temp, voltage
                else:
                    voltage = reference(voltage, drive)
            elapsed = time.perf_counter_ns() - begin
            if sha(voltage.tobytes()) != terminal:
                exact('timing replay', steps - 1, av, voltage)
                raise ValueError('Unexpected terminal digest')
            return elapsed / steps

        if repeat % 2:
            native_ns.append(measure(True))
            python_ns.append(measure(False))
        else:
            python_ns.append(measure(False))
            native_ns.append(measure(True))
    return {'nodes': forest.n, 'steps': steps, 'continuation_start_tick': steps // 2,
            'repeats': repeats, 'terminal_voltage_sha256': terminal,
            'tick_0_active_vs_zero_drive_linf_mv': active_delta, 'bitwise': True,
            'native_factor_setup_ms': setup_ns / 1e6,
            'python_ms_per_tick': [sample / 1e6 for sample in python_ns],
            'native_ms_per_tick': [sample / 1e6 for sample in native_ns],
            'python_median_ms_per_tick': statistics.median(python_ns) / 1e6,
            'native_median_ms_per_tick': statistics.median(native_ns) / 1e6,
            'speedup': statistics.median(python_ns) / statistics.median(native_ns)}


def real_forest(body, folder):
    import numpy as np
    from apl_morphology_cable import geometry
    from apl_passive_forest import PassiveForest
    from male_cns_artificial_profile_20261122 import SWC

    expected_nodes, expected_hash = SWC[body]
    name = f'apl_{body}.swc'
    paths = [folder / name] if folder else sorted(Path('/kaggle/input').rglob(name))
    matches = []
    for path in paths:
        if folder or INPUT_KERNEL.rsplit('/', 1)[-1] in str(path):
            data = path.read_bytes()
            if sha(data) == expected_hash:
                matches.append(data)
    if len(matches) != 1:
        raise ValueError(f'Expected one source-pinned SWC for {body}, found {len(matches)}')
    rows = np.loadtxt(io.BytesIO(matches[0]), ndmin=2)
    if rows.shape != (expected_nodes, 7) or not np.isfinite(rows).all():
        raise ValueError(f'Invalid SWC shape or data for {body}')
    lookup = {int(value): i for i, value in enumerate(rows[:, 0])}
    if len(lookup) != expected_nodes:
        raise ValueError(f'Duplicate SWC node for {body}')
    parent = np.array([-1 if p == -1 else lookup[int(p)] for p in rows[:, 6]], dtype=np.int64)
    # Same profile geometry as load_boundary; the benchmark needs no graph or mapping.
    cable = geometry(parent, rows[:, 2:5], rows[:, 5], 8e-9, .3, .025 * .3, .01)
    return (PassiveForest(parent, cable['axial_ns']), cable['cap_pf'], cable['leak_ns'],
            expected_hash)


def package(folder):
    bundle = HERE / 'male_cns_candidate_bundle_20261122'
    probe = HERE / 'hf_space_neuron_probe'
    pinned = json.loads((bundle / 'bundle.json').read_bytes())['source_sha256']
    files = {}
    for source in (HERE / NATIVE, Path(__file__), bundle / REFERENCE, bundle / GEOMETRY,
                   bundle / PROFILE, probe / TEST):
        raw = source.read_bytes()
        if source.suffix == '.py':
            ast.parse(raw)
        if source.parent == bundle and sha(raw) != pinned[source.name]:
            raise ValueError(f'Pinned source changed: {source.name}')
        files[source.name] = [sha(raw), base64.b64encode(raw).decode('ascii')]
    payload = base64.b64encode(gzip.compress(json.dumps(files).encode('ascii'), mtime=0)).decode('ascii')
    bootstrap = f"""import base64, gzip, hashlib, json, os, pathlib, subprocess, sys, tempfile
files = json.loads(gzip.decompress(base64.b64decode({payload!r}, validate=True)))
with tempfile.TemporaryDirectory(prefix='mukha-hines-') as root:
    for name, (digest, value) in files.items():
        data = base64.b64decode(value, validate=True)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError('Packed source differs: ' + name)
        (pathlib.Path(root) / name).write_bytes(data)
    entry = pathlib.Path(root) / {Path(__file__).name!r}
    output = pathlib.Path('/kaggle/working') / {RESULT!r}
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    subprocess.run([sys.executable, '-B', str(entry), '--output', str(output)],
                   cwd=root, env=env, timeout=120, check=True)
"""
    ast.parse(bootstrap)
    meta = {'id': SLUG, 'title': 'Mukha APL Native Hines CPU 20261130', 'code_file': 'main.py',
            'language': 'python', 'kernel_type': 'script', 'is_private': True,
            'enable_gpu': False, 'enable_tpu': False, 'enable_internet': False,
            'kernel_sources': [INPUT_KERNEL], 'dataset_sources': [], 'competition_sources': [],
            'model_sources': []}
    folder.mkdir()
    (folder / 'main.py').write_text(bootstrap, encoding='utf-8')
    (folder / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')


def run(args, result):
    if hasattr(os, 'sched_getaffinity'):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        result['cpu_affinity'] = sorted(os.sched_getaffinity(0))
    # Local source checkout and packed worker expose the same reference module.
    if not (HERE / REFERENCE).is_file():
        sys.path[:0] = [str(HERE / 'male_cns_candidate_bundle_20261122'),
                        str(HERE / 'hf_space_neuron_probe')]
    import numpy as np
    from apl_passive_forest import PassiveForest
    from test_apl_passive_forest import PassiveForestTest

    result['phase'] = 'python_fixture'
    suite = unittest.TestLoader().loadTestsFromTestCase(PassiveForestTest)
    checked = unittest.TextTestRunner(verbosity=2).run(suite)
    if not checked.wasSuccessful():
        raise ValueError('Pinned Python forest fixture failed')
    result['python_fixture_tests'] = checked.testsRun
    result.update(python=platform.python_version(), numpy=np.__version__,
                  cpu_architecture=platform.machine(),
                  source_sha256={name: sha((HERE / name).read_bytes()) for name in
                      (NATIVE, Path(__file__).name, REFERENCE, GEOMETRY, PROFILE, TEST)
                      if (HERE / name).is_file()})
    with tempfile.TemporaryDirectory(prefix='mukha-hines-build-') as scratch:
        result['phase'] = 'compile'
        library = Path(scratch) / 'libapl_hines_native.so'
        subprocess.run([args.cxx, *FLAGS, str(HERE / NATIVE), '-o', str(library)],
                       check=True, timeout=45)
        compiler = subprocess.run([args.cxx, '--version'], capture_output=True, text=True, check=True)
        result.update(compiler=compiler.stdout.splitlines()[0], flags=list(FLAGS),
                      binary_sha256=sha(library.read_bytes()))
        result['phase'] = 'native_fixture'
        forest = PassiveForest([-1, 0, 0, 1, -1, 4, 3], [0., 2., 3., 1.5, 0., .8, 2.5])
        result['small'] = compare('small', forest, np.arange(1., 8.), .8, .1, -55.,
                                  library, args.steps, args.repeats)
        if not args.fixture_only:
            result['forests'] = {}
            for body in (10540, 10977):
                result['phase'] = f'forest_{body}'
                forest, capacity, leak, digest = real_forest(body, args.boundary_dir)
                report = compare(str(body), forest, capacity, leak, .1, -55., library,
                                 args.steps, args.repeats)
                result['forests'][str(body)] = dict(report, swc_sha256=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, help='Create the private CPU Kaggle launcher')
    parser.add_argument('--fixture-only', action='store_true')
    parser.add_argument('--boundary-dir', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--cxx', default='g++')
    parser.add_argument('--steps', type=int, default=24)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.package is not None:
        package(args.package)
        return 0
    if args.output is None or args.steps < 10 or args.repeats < 1:
        parser.error('--output is required and the benchmark needs at least 10 steps and one repeat')
    result = {'passed': False, 'phase': 'startup', 'scope': 'cpu_fixed_current_passive_hines',
              'fixture_only': args.fixture_only}
    try:
        run(args, result)
        result.update(passed=True, phase='complete')
    except Exception as error:
        result['failure'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        raw = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + '\n'
        args.output.write_text(raw, encoding='utf-8')
        print(raw, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
