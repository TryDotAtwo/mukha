"""Test the early L2-to-Tm2 contrast on the pinned graph with a uniform optical flash."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .embodied import EyeFrame
from .flight_vision import FlightVision
from .resident_medulla_tm2 import (ResidentMedullaTm2Circuit, TM2_CONTACTS, TM2_EDGE_IDS,
                                  TM2_MONITOR_BODIES, verify_relay_phase)
from .resident_ort_pilot import AdaptedFlightVision
from .resident_pilot import MOTOR_BODIES


TICKS = 100


def run(args):
    from male_cns_artificial_profile_20261122 import GRAPH_ID

    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / 'body_ids.npy')
    phase_fixture = verify_relay_phase()

    def flash(level):
        frame = np.full(vision.image_shape, level, dtype=np.float32)
        frame.flags.writeable = False
        return EyeFrame(0, frame, frame)

    projector = AdaptedFlightVision(vision, flash(.5), baseline_scope='uniform gray calibration screen')
    circuit = ResidentMedullaTm2Circuit(args.graph_dir, args.pairs, args.library_dir, args.boundary_dir,
                                       l1_edges=args.l1_edges, l2_edges=args.l2_edges, projector=projector)
    pilot = circuit.make_pilot(monitor_bodies=TM2_MONITOR_BODIES)
    parent = pilot.checkpoint()
    traces = {}
    for label, intensity, enabled in (('light', .75, True), ('dark', .25, True), ('light_cut', .75, False)):
        pilot.restore(parent)
        circuit.set_tm2_enabled(enabled)
        pilot.advance_held(0, flash(intensity), 25., TICKS, induction=False)
        if circuit.tick != TICKS:
            raise RuntimeError('Medulla trial used the wrong clock')
        traces[label] = pilot.last_trace

    light, dark, cut = (traces[label]['point_voltage'][:, -len(TM2_MONITOR_BODIES):]
                        for label in ('light', 'dark', 'light_cut'))
    rest, travel = circuit.reference.rest, 2 * circuit.reference.delay
    tm2_delta = light[:, -1] - cut[:, -1]
    same_l2 = light[:, :-1].tobytes() == cut[:, :-1].tobytes()
    first_visible = np.flatnonzero(np.abs(tm2_delta) >= 1e-10)
    first = int(first_visible[0]) if len(first_visible) else None
    passed = (same_l2 and bool(np.all(np.abs(tm2_delta[:travel]) < 1e-12)) and
              first is not None and travel <= first <= travel + 10 and
              bool(np.all(light[-1] < rest - 1e-6) and np.all(dark[-1] > rest + 1e-6)) and
              bool(np.all(np.abs(cut[:, -1] - rest) < 1e-12)))

    artifact = args.output / 'pitch_traces.npz'
    np.savez_compressed(artifact, **{f'{label}_{name}': data for label, trace in traces.items()
                                    for name, data in trace.items()})
    result = {'scope': 'acute_l2_tm2_two_graded_hops_on_full_malecns', 'graph_sha256': GRAPH_ID,
              'projector': projector.metadata(), 'tick_ms': circuit.reference.dt, 'ticks_per_arm': TICKS,
              'edge_ids': TM2_EDGE_IDS, 'contacts': TM2_CONTACTS, 'tm2_config_sha256': circuit.tm2.config_sha256,
              'lamina_config_sha256': circuit.ort.config_sha256, 'small_fixture': phase_fixture,
              'stimulus_gray_light_dark_linear_rgb': [.5, .75, .25], 'expected_latency_ticks': travel,
              'monitor_body_ids_in_order': [*MOTOR_BODIES, *TM2_MONITOR_BODIES],
              'tm2_first_light_cut_contrast_above_1e_10_mv_tick': first, 'l2_light_cut_bitwise': same_l2,
              'last_light_dark_cut_mv': [trace[-1].tolist() for trace in (light, dark, cut)],
              'motor_spikes': {key: int(trace['spikes'][:, :len(MOTOR_BODIES)].sum()) for key, trace in traces.items()},
              'engineering_pass': passed, 'physiological_acceptance': False, 'induction': False,
              'learning_tested': False, 'trace_sha256': hashlib.sha256(artifact.read_bytes()).hexdigest()}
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
