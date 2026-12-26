"""Compare two recorded T5 trajectories in the existing three-pair VS model."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np

from .t5_vs_opponency import DT_MS, GRAPH_ID, LPI_TO_VS, T5C_TO_LPI, T5D_TO_VS, T5VsOpponency, engineering_check


def measure(values, absolute_start):
    indices = np.flatnonzero(np.abs(values) > 1e-8)
    return {'min_mv': float(values.min()), 'max_mv': float(values.max()), 'mean_mv': float(values.mean()),
            'first_physical_tick': int(absolute_start + indices[0]) if indices.size else None}


def run(directory, output):
    result = json.loads((directory / 'result.json').read_bytes())
    if (result['schema'] != 'mukha.binocular-native-replay.v1' or result['graph_sha256'] != GRAPH_ID
            or result['tick_ms'] != DT_MS or result['induction'] is not False
            or result['checkpoint_replay_bitwise'] is not True):
        raise ValueError('incompatible full-graph replay result')
    columns = [result['observed_body_order'].index(pair[0]) for pair in (T5C_TO_LPI, T5D_TO_VS)]
    with (directory / 'traces.npz').open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != result['traces_sha256']:
            raise ValueError('the full-graph trace digest differs')
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            prefix = archive['common_point_voltage'][:, columns]
            tails = {name: archive[f'{name}_point_voltage'][:, columns] for name in ('motion', 'fixed_craft')}
    if len(prefix) != result['first_changed_exposure'] * result['hold_ticks']:
        raise ValueError('the common trace ends on the wrong exposure')
    start = result['first_changed_physical_tick']
    models = {}
    engineering_check()
    for gate in (True, False):
        for name, tail in tails.items():
            model = T5VsOpponency()
            for c, d in prefix:
                model.advance(c, d, lpi_to_vs=gate)
            models[gate, name] = np.array([model.advance(c, d, lpi_to_vs=gate) for c, d in tail])
    intact = models[True, 'motion'] - models[True, 'fixed_craft']
    held = models[False, 'motion'] - models[False, 'fixed_craft']
    if not np.array_equal(intact[:, 0], held[:, 0]):
        raise RuntimeError('holding LPi output changed its upstream contrast')

    scope = {'schema': 'mukha.binocular-isolated-vs-readout.v1', 'scope': 'isolated candidate, no full graph rerun',
             'source_trace_sha256': result['traces_sha256'], 'graph_sha256': GRAPH_ID,
             'pairs': (T5D_TO_VS, T5C_TO_LPI, LPI_TO_VS), 'first_tail_physical_tick': start,
             'lpi_motion_minus_fixed': measure(intact[:, 0], start),
             'vs_intact_motion_minus_fixed': measure(intact[:, 1], start),
             'vs_held_motion_minus_fixed': measure(held[:, 1], start),
             'vs_intact_minus_held_contrast': measure(intact[:, 1] - held[:, 1], start)}
    output.write_text(json.dumps(scope, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps(scope, allow_nan=False), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    run(args.source, args.output)
