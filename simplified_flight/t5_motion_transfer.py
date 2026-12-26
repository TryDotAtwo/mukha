"""Fit the locked T5 stationary stimuli and then score independent motion conditions."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from .t5_conductance import StimulusDesign, calibrate
from .t5_source import (freeze_predictions, inspect_mat, isolated_flash_sums, load_calibration,
                        load_heldout, score_heldout)


COMMIT = 'fe52053dda84d49a124e6c1f141dd461eba9630c'
BASE_URL = f'https://raw.githubusercontent.com/reiserlab/T5ConductanceModel/{COMMIT}'
SOURCE_SHA = {
    1: ('103b57bbc5723417bbb78bb9ab615e466861a575ad0cccfdad953095dc109fb6',
        '0ff3d06d7c4186db0a053b294d5652b973f615368f1eeccb8b8ad9aa4cb387fb'),
    2: ('cae3e7ab06a46e2f70e2c17f4ffd4ce2c3f157c9383e1ea538bbec2722f512ae',
        'f9bbf7ca292d970d0d4b854832750855820093c68d5d5694fbcfa4a6aaa47767'),
    3: ('759f05a2884daaada8ed0c36441deaf2f0f624ad878ac9969b6b52cf5ac4aa07',
        '7cc7caece72ca9de8ba534fc81e2bf2545b3bfc751a355baee552c993f4f2a47'),
    4: ('4f609462f21c6ca41daf94e48eaba0ca9f7d564941249334bb35950642dcdf02',
        '10e372b2371d96d29243380e98256ce6a9d34b39d68e2aa1465a902843f86095'),
}
RULE = {'strong_observed_contrast_mv': .5, 'minimum_sign_concordance': .75,
        'minimum_cells_better_than_excite_only': 3, 'minimum_median_contrast_mae_reduction': .10}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write_json(path, payload):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    return digest(path.read_bytes())


def fetch_sources(folder):
    folder.mkdir(parents=True, exist_ok=True)
    inputs = [(cell, split, expected) for cell, hashes in SOURCE_SHA.items()
              for split, expected in zip(('spfr', 'all'), hashes)]

    def fetch(item):
        cell, split, expected = item
        name = f'data_cell_{cell}_{split}.mat'
        path = folder / name
        if not path.exists():
            with urlopen(f'{BASE_URL}/{name}', timeout=30) as response:
                raw = response.read(2_000_000)
            if digest(raw) != expected:
                raise ValueError(f'author bytes differ for {name}')
            path.write_bytes(raw)
        if digest(path.read_bytes()) != expected:
            raise ValueError(f'cached author bytes differ for {name}')
        return (cell, split), path

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(fetch, inputs))


def check_filter():
    """Compare exact pulse prediction with an independently integrated cascade."""
    from scipy.integrate import solve_ivp
    from .t5_conductance import step_response

    t = np.array([0., .1, 1., 10., 30., 200.])
    cases = ((12., 40.), (40., 12.), (20., 20.), (1., 400.))
    peak_error = 0.
    for rise, decay in cases:
        def rhs(_, x):
            h, g = x
            return [(1 - h) / rise, (h - g) / decay]

        reference = solve_ivp(rhs, (0, t[-1]), [0., 0.], t_eval=t, atol=1e-12, rtol=1e-12).y[1]
        error = float(np.max(np.abs(step_response(t, rise, decay) - reference)))
        peak_error = max(peak_error, error)
    if peak_error > 1e-10:
        raise RuntimeError(f'T5 source filter comparison failed: {peak_error}')
    return peak_error


def run(sources, out):
    error = check_filter()
    out.mkdir(parents=True, exist_ok=True)
    plan_sha = write_json(out / 't5_plan.json', {'scope': 'effective_author_T5_heldout_motion', 'author_commit': COMMIT,
                         'cells': list(SOURCE_SHA), 'sources': SOURCE_SHA, 'train': 'spfr width=2 single bars',
                         'holdout': 'all moving bars and minimal motion', 'rule': RULE,
                         'minimal_reference': 'matched stationary traces, shifted and summed',
                         'filter_oracle_error': error})
    sealed, fits, predictions, linear = {}, {}, {}, {}
    for cell, hashes in SOURCE_SHA.items():
        calibration = load_calibration(sources[cell, 'spfr'], cell_id=cell)
        protocol = inspect_mat(sources[cell, 'all'], cell_id=cell, split='heldout')
        onsets = calibration.conditions
        observed = [calibration.responses[item.condition_id] for item in onsets]
        design = StimulusDesign(protocol.conditions)
        linear[cell] = isolated_flash_sums(calibration, protocol)
        predictions.update({f'cell{cell}_linear_{k}': v for k, v in linear[cell].items()})
        fits[cell], sealed[cell] = {}, {}
        for name, inhibition in (('excite_inhibit', True), ('excite_only', False)):
            model, fit = calibrate(onsets, observed, inhibition=inhibition)
            identity = {'params': asdict(model), 'calibration_sha256': hashes[0], 'plan_sha256': plan_sha}
            model_sha = digest(json.dumps(identity, sort_keys=True, allow_nan=False).encode())
            values = dict(zip((item.condition_id for item in protocol.conditions), design.traces(model)))
            sealed[cell][name] = freeze_predictions(protocol, values, model_sha256=model_sha)
            predictions.update({f'cell{cell}_{name}_{k}': v for k, v in values.items()})
            fits[cell][name] = {**identity, 'fit': fit, 'prediction': sealed[cell][name].receipt()}
            print(f'cell={cell} candidate={name} calibration_rmse={fit["rmse_mv"]:.3f} mV', flush=True)

    values_path = out / 't5_predictions.npz'
    with values_path.open('xb') as stream:
        np.savez_compressed(stream, **predictions)
    predictions_sha = digest(values_path.read_bytes())
    seal_sha = write_json(out / 't5_prediction_seal.json', {'plan_sha256': plan_sha,
                          'fit_by_cell': fits, 'predictions_sha256': predictions_sha})
    print(f'all predictions sealed: {seal_sha}', flush=True)

    results = {}
    for cell, contracts in sealed.items():
        protocol = inspect_mat(sources[cell, 'all'], cell_id=cell, split='heldout')
        held_out = load_heldout(sources[cell, 'all'], protocol=protocol,
                                prediction_contract=contracts['excite_inhibit'])
        results[cell] = {name: score_heldout(held_out, contract, linear_reference_mv=linear[cell])
                         for name, contract in contracts.items()}

    verdict = aggregate(results)
    return write_json(out / 't5_motion_transfer_result.json', {'prediction_seal_sha256': seal_sha,
                      'plan_sha256': plan_sha, 'results': results, 'decision': verdict,
                      'full_graph_tested': False, 'motor_control_tested': False})


def aggregate(results):
    signed = strong = 0
    gains = []
    improved = 0
    for cell in results.values():
        both, excite = cell['excite_inhibit'], cell['excite_only']
        signed += both['moving_strong_sign_correct']
        strong += both['moving_strong_pairs']
        ei_mae, e_mae = both['moving_pair_mae_mv'], excite['moving_pair_mae_mv']
        if ei_mae is not None and e_mae is not None and e_mae > 0:
            improved += ei_mae < e_mae
            gains.append(1. - ei_mae/e_mae)
    fraction = signed / strong if strong else None
    reduction = float(np.median(gains)) if gains else None
    passed = (fraction is not None and fraction >= RULE['minimum_sign_concordance'] and
              improved >= RULE['minimum_cells_better_than_excite_only'] and
              reduction is not None and reduction >= RULE['minimum_median_contrast_mae_reduction'])
    return {'passes_predeclared_rule': bool(passed), 'strong_pairs': strong, 'strong_sign_correct': signed,
            'strong_sign_fraction': fraction, 'cells_with_lower_paired_error': int(improved),
            'median_relative_paired_error_reduction': reduction, 'rule': RULE}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    opts = parser.parse_args()
    result_sha = run(fetch_sources(opts.data), opts.out)
    print(f't5 result {result_sha}', flush=True)


if __name__ == '__main__':
    main()
