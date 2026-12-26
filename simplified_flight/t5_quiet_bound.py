"""Bound voltage in the all-optical, zero-history T5 relay profile."""

import argparse
from collections import Counter
import csv
import hashlib
from io import StringIO
import json
import math
from pathlib import Path

from .flight_vision import DEFAULT_DV_MV
from .resident_lamina_ort_check import CONTRAST_GAIN, EDGE_SHA, PARAMETERS
from .resident_t5_relay import T5_RELAY_PARAMETERS
from .t5_path_anatomy import GRAPH_ID, L2_TO_TM, PILOT_TM_TO_T5


DT_MS = .1
MEMBRANE_MS = 20.
REST_MV = -52.
THRESHOLD_MV = -45.


def lamina_counts(path, cell):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != EDGE_SHA[cell]:
        raise ValueError(f'expected the same {cell} anatomical table as the Ort owner')
    counts = Counter()
    for row in csv.DictReader(StringIO(raw.decode('utf-8'))):
        counts[int(row[f'{cell}_body_id'])] += int(row['synapse_contacts'])
    return counts


def relay_counts(edges):
    counts = Counter()
    for edge in edges:
        counts[edge.post] += edge.contacts
    return counts


def bound_counts(counts, reversal_mv, rate_per_contact, release_fraction):
    # At a proposed upper endpoint above E_Cl, larger g only lowers voltage.
    # For E_exc above the endpoint, larger g raises it. Compare the endpoint
    # with the next tick at the relevant extreme g and use monotonicity in V.
    a = math.exp(-DT_MS / MEMBRANE_MS)
    bounds = {}
    for body, n in counts.items():
        g_full = rate_per_contact * n
        s0 = math.exp(-DT_MS * .5 * g_full)
        s = math.exp(-DT_MS * release_fraction * g_full)
        bound = REST_MV + (reversal_mv - REST_MV) * (s0 - s) / (1. - a * s)
        if (reversal_mv < REST_MV and bound <= reversal_mv or
                reversal_mv > REST_MV and bound >= reversal_mv or bound < REST_MV):
            raise ArithmeticError('voltage endpoint is outside the monotone branch')
        prepared = REST_MV + a * (bound - REST_MV)
        updated = prepared + (reversal_mv-prepared) * (1.-s) - (reversal_mv-REST_MV) * (1.-s0)
        if abs(updated - bound) > 1e-12:
            raise ArithmeticError('voltage bound is not a fixed endpoint')
        bounds[body] = bound
    return bounds


def run(l1, l2):
    a_loss = -math.expm1(-DT_MS / MEMBRANE_MS)
    # Fixed gray adaptation. Any pixel in [0, 1] maps to a drive in this range.
    drive_magnitude = .5 * DEFAULT_DV_MV * CONTRAST_GAIN
    retinal_upper = REST_MV + drive_magnitude/a_loss
    retinal_lower = 2*REST_MV - retinal_upper
    min_release = 1. / (1. + math.exp((REST_MV-retinal_lower)/PARAMETERS['rise_mv']))
    lamina = {cell: bound_counts(lamina_counts(path, cell), PARAMETERS['chloride_mv'],
                                 PARAMETERS['max_rate_per_contact_ms'], min_release)
              for cell, path in (('l1', l1), ('l2', l2))}
    excitatory = {name: bound_counts(relay_counts(edges), T5_RELAY_PARAMETERS['chloride_mv'],
                                     T5_RELAY_PARAMETERS['max_rate_per_contact_ms'], 1.)
                  for name, edges in (('tm', L2_TO_TM), ('t5', PILOT_TM_TO_T5))}
    populations = {**lamina, **excitatory}
    peaks = {name: max(values.values()) for name, values in populations.items()}
    peaks['r16'] = retinal_upper
    return {'scope': 'all_optical_history_from_uniform_gray_rest_on_fixed_t5_relay_profile',
            'graph_sha256': GRAPH_ID, 'threshold_mv': THRESHOLD_MV, 'retinal_lower_mv': retinal_lower,
            'maximum_mv': peaks, 't5_upper_mv_by_body': excitatory['t5'],
            'tm_upper_mv_by_body': excitatory['tm'], 'no_first_spike_bound': max(peaks.values()) < THRESHOLD_MV,
            'minimum_threshold_gap_mv': THRESHOLD_MV - max(peaks.values()),
            'assumes_no_other_inputs': True, 'learning_tested': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('l1', type=Path)
    parser.add_argument('l2', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = json.dumps(run(args.l1, args.l2), indent=2, sort_keys=True, allow_nan=False) + '\n'
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(data)
    print(data, end='')
