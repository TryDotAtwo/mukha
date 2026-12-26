"""Extract the spatial polarity and width targets from the authors' CT1 Figure 5."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import xlrd


ARTICLE = 'https://doi.org/10.1038/s41467-021-24986-w'
WORKBOOK = 'https://pmc-oa-opendata.s3.amazonaws.com/PMC8371135.1/41467_2021_24986_MOESM4_ESM.xls'
EXPECTED_SHA256 = 'a7fa28438b16ba9a3316e25fde9d173f39d24469b0d6e58f9333cfdc583a0bb8'
AXES = ('horizontal', 'vertical')
POSITIONS, ROIS = 25, 162
ROI_NAMES = [f'ROI{n}' for n in range(1, ROIS + 1)]
RESPONSE_ROWS = {'OFF': (0, 27), 'ON': (54, 81)}
WIDTH_ROWS = {'OFF': (108, 109), 'ON': (110, 111)}


def response(sheet, label, header):
    if sheet.row_values(header) != [label, *ROI_NAMES]:
        raise ValueError(f'unexpected response header at row {header + 1}')
    values = np.array([sheet.row_values(row) for row in range(header + 1, header + 1 + POSITIONS)],
                      dtype=float)
    deg, signals = values[:, 0], values[:, 1:]
    if not np.isfinite(values).all() or not np.allclose(np.diff(deg), 2., rtol=0., atol=1e-12):
        raise ValueError(f'invalid response measurements or position axis at row {header + 1}')
    return deg, signals


def width(sheet, label, row, expected):
    title, *values = sheet.row_values(row)
    if title != label:
        raise ValueError(f'unexpected width header at row {row + 1}')
    numeric = np.asarray([value for value in values if value != ''], dtype=float)
    eligible = numeric[np.isfinite(numeric) & (numeric > 0.)]
    if eligible.size != expected:
        raise ValueError(f'unexpected number of author-fitted widths at row {row + 1}')
    q25, median, q75 = np.quantile(eligible, [.25, .5, .75]) if len(eligible) else (None,) * 3
    return {'source_row_1_based': row + 1, 'included': len(eligible), 'blank': ROIS - len(numeric),
            'invalid': len(numeric) - len(eligible), 'median_deg': median, 'iqr_deg': [q25, q75]}


def paired_polarity(deg, off, on):
    maxima = off.max(axis=0)
    ties = (off == maxima).sum(axis=0) != 1
    peak_rows = np.argmax(off, axis=0)
    on_at_peak = on[peak_rows, np.arange(ROIS)]
    keep = ~ties
    opposite = (maxima > 0.) & (on_at_peak < 0.)
    pairs = [{'roi': ROI_NAMES[index], 'position_deg': float(deg[peak_rows[index]]),
              'OFF_delta_f_over_f': float(maxima[index]), 'ON_delta_f_over_f': float(on_at_peak[index])}
             for index in np.flatnonzero(keep)]
    return {'included': int(keep.sum()), 'omitted_tied_off_maxima': int(ties.sum()),
            'positive_off': int((keep & (maxima > 0.)).sum()),
            'negative_on': int((keep & (on_at_peak < 0.)).sum()),
            'positive_off_and_negative_on': int((keep & opposite).sum()),
            'paired_measurements': pairs}


def read_workbook(path):
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != EXPECTED_SHA256:
        raise ValueError(f'CT1 source workbook differs: {sha}')
    with xlrd.open_workbook(file_contents=raw, on_demand=True) as book:
        sheet = book.sheet_by_name('Fig5b-d')
        if (sheet.nrows, sheet.ncols) != (112, ROIS + 1):
            raise ValueError('unexpected Fig5b-d sheet shape')
        evidence = {}
        for index, axis in enumerate(AXES):
            positions, datasets, widths = {}, {}, {}
            for polarity in ('OFF', 'ON'):
                positions[polarity], datasets[polarity] = response(
                    sheet, f'CT1_{polarity}_{axis}_position_deg', RESPONSE_ROWS[polarity][index])
                widths[polarity] = width(sheet, f'CT1_FWHM_{polarity}_bars_{axis}_deg',
                                          WIDTH_ROWS[polarity][index], 58 if polarity == 'OFF' else 0)
            if not np.array_equal(positions['OFF'], positions['ON']):
                raise ValueError(f'ON and OFF positions differ for {axis} bars')
            deg = positions['OFF']
            evidence[axis] = {'reported_positions_deg': deg.tolist(), 'fwhm': widths,
                              'polarity_at_off_maximum': paired_polarity(deg, datasets['OFF'], datasets['ON'])}

    return {'schema': 'mukha.ct1-terminal-receptive-fields.ramos-figure5.v1', 'article': ARTICLE,
            'workbook': {'url': WORKBOOK, 'sha256': sha, 'sheet': 'Fig5b-d'},
            'method': {'signal': 'signed, normalized GCaMP6f fluorescence at CT1 Lo1 terminals',
                       'number_of_roi_columns': ROIS, 'flies_in_caption': 15, 'roi_to_fly_present': False,
                       'fwhm_to_roi_present': False, 'off_fwhm_caption_filters': 'QI > 0.5 and R^2 > 0.2',
                       'stimulus': {'bar_width_deg': 5, 'step_deg': 2, 'bar_s': 1, 'background_s': 1,
                                    'michelson_contrast': 1., 'trials_per_polarity_and_orientation': [4, 5]},
                       'background': 'OFF dark bars on light background, ON bright bars on dark background',
                       'normalization': 'author per-recording Delta F relative to its own background F0, with '
                                        'mean fluorescence added to denominator when needed',
                       'scope': 'descriptive paired polarity on equal coordinates and marginal positive widths; '
                                'ON/OFF absolute scale and common baseline are unavailable'},
            'bar_orientation': evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workbook', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = read_workbook(args.workbook)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
