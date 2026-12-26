"""Compare acute heat and a matched SNpp51 probe from one full MaleCNS state."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from .cockpit import Cockpit
from .embodied import EmbodiedFlight
from .flight_reinforcement import AristaTonicProbe, VP2
from .flight_vision import FlightVision
from .pitch_bench import PitchBench
from .resident_pilot import MOTOR_BODIES, ResidentPilot, compact_indices
from .resident_pitch_check import CpuCircuit
from .resident_thermal_probe_check import BASELINE_C, HeldView, _acquire, _first
from .thermal_escape_replay import LEFT_EDGES, read_saved


SNP, DNG, IN21, DNP = 913052, 10274, 800549, 10228
PATH_EDGES = (*LEFT_EDGES, (DNP, DNG, 102, 380002),
              (DNG, IN21, 35, 22464286), (SNP, IN21, 7, 22464672))
VP2_IDS = tuple(body for _, body, _ in VP2)
MONITORS = (*VP2_IDS, 10736, 13936, 47019, 555383, DNP, DNG, IN21, SNP, 11900, 11327)
READOUTS = MOTOR_BODIES + MONITORS
BASELINE_STEPS, HEAT_STEPS, CONTROL_STEPS = 14, 4, 3
PROBE_OFFSET = 128
TEST_KICK_MV = 8.
TRACE_TOL = 1e-10


class MatchedTibiaProbe:
    """Keep the peripheral heat bridge and add one scheduled diagnostic afferent pulse."""

    def __init__(self, ids):
        self.heat = AristaTonicProbe(ids, allocation='per_arista')
        ordered = np.asarray(compact_indices(ids, (*VP2_IDS, SNP, DNG)), dtype=np.intp)
        self._order = np.argsort(ordered)
        self.indices = ordered[self._order]
        self.pulse_tick = None
        self.control = False

    def project(self, tick, temperature_c, ticks):
        _, kicks = self.heat.project(tick, temperature_c, ticks)
        drive = np.zeros((ticks, len(self.indices)))
        drive[:, :len(kicks)] = kicks
        if self.pulse_tick is not None and tick <= self.pulse_tick < tick + ticks:
            row = self.pulse_tick - tick
            drive[row, -2] = TEST_KICK_MV
            if self.control:
                drive[row, -1] = TEST_KICK_MV
        return self.indices, drive[:, self._order]

    def checkpoint(self):
        return self.heat.checkpoint(), self.pulse_tick, self.control

    def restore(self, state):
        heat, pulse, control = state
        if (pulse is not None and (type(pulse) is not int or pulse < 0)) or type(control) is not bool:
            raise ValueError('invalid matched thermal probe state')
        self.heat.restore(heat)
        self.pulse_tick, self.control = pulse, control


def create_signed_circuit(ctx, boundary_dir):
    weights = ctx['weight']
    edges = np.asarray([edge for _, _, _, edge in PATH_EDGES], dtype=np.intp)
    if np.isin(edges, ctx['pairs']['edge_ids']).any():
        raise ValueError('the heat-tibia circuit intersects the plasticity mask')
    for pre, post, contacts, edge in PATH_EDGES:
        target = np.searchsorted(ctx['row'][1:], edge, side='right')
        if (ctx['ids'][ctx['col'][edge]] != pre or ctx['ids'][target] != post or
                ctx['counts'][edge] != contacts or weights[edge] != .02 * contacts):
            raise ValueError(f'unexpected ordinary edge {edge}')
    _, _, contacts, edge = PATH_EDGES[-2]
    native = weights[edge]
    weights[edge] = -native
    try:
        owner = CpuCircuit(ctx, boundary_dir)
    finally:
        weights[edge] = native
    if owner.reference.cutover.matrix.data[edge] != -.02 * contacts:
        raise RuntimeError('the candidate signed contact does not belong to the point runtime')
    return owner


def readout_differences(reference, trace, start):
    out = {}
    for i, body in enumerate(READOUTS):
        mask = trace['spikes'][:, i] != reference['spikes'][:, i]
        volts = trace['point_voltage'][:, i] - reference['point_voltage'][:, i]
        syn = trace['point_synapse'][:, i] - reference['point_synapse'][:, i]
        out[str(body)] = dict(first_spike_difference_tick=_first(mask, start),
                              first_voltage_difference_tick=_first(np.abs(volts) > TRACE_TOL, start),
                              first_trace_difference_tick=_first(np.abs(syn) > TRACE_TOL, start),
                              spike_count=int(trace['spikes'][:, i].sum()),
                              voltage_difference_mv=[float(volts.min()), float(volts.max())])
    return out


def run(args):
    from male_cns_artificial_profile_20261122 import GRAPH_ID, load_graph

    started = time.monotonic()
    old_receipt, old_result, old_spikes = read_saved(args.thermal_parent)
    ctx = load_graph(args.graph_dir, args.pairs, args.library_dir, True)
    ids = ctx['ids']
    circuit = create_signed_circuit(ctx, args.boundary_dir)
    del ctx
    vision = FlightVision.from_files(args.receptor_table, args.graph_dir / 'body_ids.npy')
    probe = MatchedTibiaProbe(ids)
    body = Cockpit(args.body, asset_manifest=args.asset_manifest, right_knee_actuation=True)
    pilot = ResidentPilot(circuit, ids, vision, thermal=probe, monitor_bodies=MONITORS)
    flight = EmbodiedFlight(PitchBench(0.), body, pilot, (5., 3.))
    pilot.projector = HeldView(vision, flight.eyes)
    print('Acquiring the common 25 C parent', flush=True)
    common = _acquire(flight, BASELINE_C, BASELINE_STEPS, readouts=READOUTS)
    parent = flight.checkpoint()
    start = parent.pilot.tick
    selected = [READOUTS.index(number) for number in (339719, 555319, 360278126, 558712154)]
    if start != old_result['probe_start_tick'] or not np.array_equal(common['spikes'][:, selected], old_spikes['common_25c']):
        raise AssertionError('common left VP2 event history differs from its frozen parent')
    if len(old_spikes['sham']) < PROBE_OFFSET:
        raise AssertionError('the parent lacks the entire pre-probe window')

    traces = {'common_25c': common}
    for name, temp, steps, positive in (('sham', 25., HEAT_STEPS, False), ('warm', 30., HEAT_STEPS, False),
                                         ('dng_control', 25., CONTROL_STEPS, True)):
        print(f'Acquiring {name}', flush=True)
        flight.restore(parent)
        probe.pulse_tick, probe.control = start + PROBE_OFFSET, positive
        traces[name] = _acquire(flight, temp, steps, readouts=READOUTS)

    args.output.mkdir(parents=True, exist_ok=True)
    trace_path = args.output / 'thermal_tibia_traces.npz'
    np.savez_compressed(trace_path, **{f'{case}_{field}': values for case, trace in traces.items()
                                       for field, values in trace.items()})
    for case in ('sham', 'warm'):
        if not np.array_equal(traces[case]['spikes'][:PROBE_OFFSET, selected], old_spikes[case][:PROBE_OFFSET]):
            raise AssertionError(f'{case} departed from the frozen left VP2 response before the probe')
    sham, warm, control = (traces[key] for key in ('sham', 'warm', 'dng_control'))
    pre_end = PROBE_OFFSET
    if any(sham[key][:pre_end].tobytes() != control[key][:pre_end].tobytes()
           for key in ('spikes', 'point_synapse', 'point_voltage')):
        raise AssertionError('the positive control did not begin from the same neural state')
    snpp, dng, relay = (READOUTS.index(body) for body in (SNP, DNG, IN21))
    emit = PROBE_OFFSET + 1
    if (not np.array_equal(sham['spikes'][:, snpp], warm['spikes'][:, snpp]) or
            int(sham['spikes'][:, snpp].sum()) != 1 or not sham['spikes'][emit, snpp] or
            not control['spikes'][emit, snpp] or not control['spikes'][emit, dng] or sham['spikes'][emit, dng]):
        raise AssertionError('the matched probe or added control spike was not isolated')
    arrival = emit + circuit.reference.delay
    size = len(control['spikes'])
    delta_trace = control['point_synapse'][:, relay] - sham['point_synapse'][:size, relay]
    delta_voltage = control['point_voltage'][:, relay] - sham['point_voltage'][:size, relay]
    predicted = -.02 * 35
    if (arrival + 1 >= size or _first(np.abs(delta_trace) > TRACE_TOL, 0) != arrival or
            _first(np.abs(delta_voltage) > TRACE_TOL, 0) != arrival + 1 or
            not np.isclose(delta_trace[arrival], predicted, atol=TRACE_TOL, rtol=0.) or
            not np.isclose(delta_voltage[arrival + 1], circuit.reference.c * predicted, atol=TRACE_TOL, rtol=0.)):
        raise AssertionError('added DNg108 spike did not produce the predicted first signed contribution')

    effects = readout_differences(sham, warm, start)
    result = dict(scope='acute matched thermal and afferent probe on full artificial MaleCNS CPU',
                  graph_sha256=GRAPH_ID, apl=True, induction=False, graph_nodes=len(ids),
                  graph_pairs=25_587_572, changed_point_edge=(DNG, IN21, 35, 22464286),
                  discussed_point_path=PATH_EDGES, signed_weight=predicted, readouts=READOUTS,
                  thermal_parent_result_sha256=old_receipt['result_sha256'],
                  pinned_vp2_prefix_matches=True, start_tick=start, probe_kick_tick=start + PROBE_OFFSET,
                  probe_emit_tick=start + emit, probe_kick_mv=TEST_KICK_MV,
                  warm_temperature_c=30., sham_temperature_c=25.,
                  probe_duration_s=len(sham['spikes']) * .0001,
                  control=dict(emit_tick=start + emit, arrival_tick=start + arrival,
                               voltage_tick=start + arrival + 1, trace_delta=float(delta_trace[arrival]),
                               voltage_delta_mv=float(delta_voltage[arrival + 1])),
                  warm_vs_sham=effects, physical_peak_abs_pitch={name: float(abs(t['physical'][:, 2]).max())
                                                               for name, t in traces.items()},
                  learning_tested=False, trace_sha256=sha256(trace_path.read_bytes()).hexdigest(),
                  wall_s=time.monotonic() - started)
    (args.output / 'thermal_tibia_result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n',
                                                          encoding='utf-8')
    print(json.dumps({key: result[key] for key in ('control', 'physical_peak_abs_pitch', 'wall_s')},
                     allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('graph-dir', 'pairs', 'boundary-dir', 'library-dir', 'body', 'asset-manifest',
                   'receptor-table', 'thermal-parent', 'output'):
        parser.add_argument(f'--{option}', required=True, type=Path)
    run(parser.parse_args())
