"""Recover the first loaded extensor spike from matched acute archives."""

import argparse
from hashlib import sha256
import json
from math import exp
from pathlib import Path

import numpy as np


def replay(cpg, motor_margin):
    baseline = json.loads((cpg / 'cpg_context_result.json').read_bytes())
    experiment = json.loads((motor_margin / 'right_motor_margin_result.json').read_bytes())
    assert baseline['readouts'] == experiment['readouts'] and baseline['posed_deg'] == experiment['initial_pitch_deg']
    assert baseline['graph_sha256'] == experiment['graph_sha256']
    assert baseline['candidate_sha256'] == experiment['parent_cpg_sha256']
    assert baseline['visual_parent_sha256'] == experiment['visual_parent_sha256']
    motor_index = baseline['readouts'].index(815678)
    parents = [cpg / 'cpg_context_traces.npz', motor_margin / 'right_motor_margin_traces.npz']
    hashes = [sha256(x.read_bytes()).hexdigest() for x in parents]
    assert hashes == [baseline['traces_sha256'], experiment['trace_sha256']]
    leak = exp(-.005)
    shift = 4. * (1. - np.power(leak, np.arange(1, 1001)))
    before_prepare = np.r_[0., leak * shift[:-1]]
    with np.load(parents[0], allow_pickle=False) as ref, np.load(parents[1], allow_pickle=False) as actual:
        assert not ref['moving_spikes'][:, :6].any() and not ref['vision_cut_spikes'][:, :6].any()
        moving = ref['moving_point_voltage'][:, motor_index]
        cut = ref['vision_cut_point_voltage'][:, motor_index]
        common = actual['combined_point_voltage'][:, motor_index]
        spike, = np.flatnonzero(actual['combined_spikes'][:, motor_index])
        assert spike == 747
        assert np.array_equal(moving, cut)
        err = float(np.abs(moving[:spike] + shift[:spike] - common[:spike]).max())
        assert err < 1e-11
        event_ticks = [int(np.flatnonzero(v + before_prepare > -45.)[0]) for v in (moving, cut)]
        assert event_ticks == [spike, spike]
        crossing_v = float(moving[spike] + before_prepare[spike])
        last = float(np.max(moving[:spike] + before_prepare[:spike]))
    return {'scope': 'First possible extensor spike before any activity changes caused by the motor. '
                       'Use the same constant diagnostic motor-only drive, intact vs cut VS, fixed flow from each full-graph acute trace.',
              'trace_sha256': hashes, 'motor_body': 815678, 'motor_bias_equilibrium_mv': 4.,
              'unbiased_vs_on_off_voltage_exactly_equal': True,
              'predicted_first_spike_ticks_active_cut': event_ticks,
              'actual_drive_first_spike_tick': int(spike),
              'max_pre_spike_finished_voltage_error_mv': err,
              'predicted_prepared_peak_before_crossing_mv': last,
              'predicted_threshold_crossing_mv': crossing_v}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpg", type=Path, required=True)
    parser.add_argument("--motor-margin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = replay(args.cpg, args.motor_margin)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
