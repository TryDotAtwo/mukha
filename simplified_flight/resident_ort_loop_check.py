"""Exercise the regular embodied pilot with cortical state and the Ort gate bound to it."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .cockpit import Cockpit
from .embodied import EmbodiedFlight
from .flight_vision import FlightVision
from .pitch_bench import PitchBench
from .resident_ort_pilot import AdaptedFlightVision, ResidentOrtCircuit
from .resident_pitch_check import LAMINA_RECEPTORS, LAMINA_TARGETS
from .resident_pilot import MOTOR_BODIES


def run(args):
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    def cockpit():
        return Cockpit(args.body, asset_manifest=args.asset_manifest, right_knee_actuation=True)

    def plant(angle):
        return PitchBench(math.radians(angle))

    target = (5., 3.)
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / 'body_ids.npy')
    background = EmbodiedFlight(plant(-12), cockpit(), None, target).eyes
    adapted = AdaptedFlightVision(vision, background, baseline_scope='frozen -12 degree cockpit exposure')
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    circuit = ResidentOrtCircuit(ctx, args.boundary_dir, l1_edges=args.l1_edges,
                                 l2_edges=args.l2_edges, projector=adapted)
    del ctx
    monitors = LAMINA_RECEPTORS + LAMINA_TARGETS
    flight = EmbodiedFlight(plant(12), cockpit(), circuit.make_pilot(monitor_bodies=monitors), target)
    start = flight.checkpoint()

    values, commands = {}, {}
    for label, enabled in (('ort', True), ('cut', False)):
        flight.restore(start)
        circuit.set_ort_enabled(enabled)
        before = flight.cockpit.observe().controls.pitch
        craft, body = flight.advance(induction=False)
        if craft.applied[1] != before or circuit.tick != body.tick or body.tick != flight.neural_ticks:
            raise RuntimeError('Physical actuator source or clock differs')
        values[label] = flight.pilot.last_trace
        commands[label] = {'applied_pitch': craft.applied[1], 'next_pitch': body.controls.pitch}

    voltages = [values[key]['point_voltage'] for key in ('ort', 'cut')]
    delta = voltages[0][:, -2:] - voltages[1][:, -2:]
    hits = [np.flatnonzero(np.abs(column) > 1e-10).tolist() for column in delta.T]
    first = [ticks[0] if ticks else None for ticks in hits]
    motors = {key: int(trace['spikes'][:, :len(MOTOR_BODIES)].sum()) for key, trace in values.items()}
    passed = first == [circuit.reference.delay] * len(LAMINA_TARGETS) and bool(np.all(delta[-1] < 0))
    path = args.output / 'pitch_traces.npz'
    np.savez_compressed(path, **{f'{label}_{name}': data for label, trace in values.items() for name, data in trace.items()})
    result = {'scope': 'resident_ort_embodied_pitch_acute', 'graph_sha256': GRAPH_ID,
              'projector': adapted.metadata(), 'ort_config_sha256': circuit.ort.config_sha256,
              'monitor_body_ids_in_order': [*MOTOR_BODIES, *monitors], 'ticks_per_arm': circuit.tick,
              'anatomy': circuit.anatomy, 'first_lamina_voltage_contrast_tick': first,
              'final_lamina_voltage_contrast_mv': delta[-1].tolist(), 'motor_spikes': motors,
              'physical_pitch': commands, 'engineering_pass': passed, 'induction': False,
              'learning_tested': False, 'trace_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    (args.output / 'pitch_result.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('graph-dir', 'pairs', 'library-dir', 'boundary-dir', 'body', 'asset-manifest',
                 'receptor-table', 'l1-edges', 'l2-edges', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = run(args)
    print(json.dumps(result, allow_nan=False), flush=True)
    return 0 if result['engineering_pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
