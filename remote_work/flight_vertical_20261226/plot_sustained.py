"""Compare the measured pitch path with the same-pose motor-off record."""
from hashlib import sha256
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile
import json
import sys

import matplotlib.pyplot as plt
import numpy as np


def compare(z):
    meta = json.loads(z.read('sustained_manifest.json'))
    url, digest = meta['pulse_and_motor_off']
    data = urlopen(url).read()
    if sha256(data).hexdigest() != digest:
        raise ValueError('motor-off source changed')
    with ZipFile(BytesIO(data)) as base:
        control = base.read('ambient-response/ambient.npz')
    with np.load(BytesIO(control), allow_pickle=False) as old:
        for arm in ('minus', 'plus'):
            d = 'ambient-live-' + arm + '/'
            info = json.loads(z.read(d + 'live.json'))
            with np.load(BytesIO(z.read(d + 'live.npz')), allow_pickle=False) as run:
                vehicle = run['vehicle']
                body = run['posture']
                t_end = info['end_tick'] * info['dt_ms']
                spike_ms = np.flatnonzero(np.any(run['motor'], axis=1)) * info['dt_ms']
            off = old[arm + '_motor_off_craft']
            if not np.array_equal(vehicle[:, 0], off[:, 0]):
                raise ValueError('vehicle clocks differ')
            yield (info['angle_deg'], spike_ms, t_end * body[:, 0] / body[-1, 0],
                   body[:, 1], t_end * vehicle[:, 0] / vehicle[-1, 0], vehicle[:, 1] - off[:, 1],
                   np.degrees(abs(vehicle[:, 2]) - abs(off[:, 2])) * 1000)


ink, gray = '#162d41', '#536a7a'
plt.rcParams.update({'font.size': 10, 'text.color': ink, 'axes.labelcolor': gray,
                     'xtick.color': gray, 'ytick.color': gray, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.spines.left': False,
                     'axes.spines.bottom': False, 'axes.axisbelow': True})
fig, grid = plt.subplots(3, 2, figsize=(11.4, 7.8), sharex=True, sharey='row')
fig.subplots_adjust(left=.125, right=.955, top=.78, bottom=.17, wspace=.13, hspace=.3)
fig.text(.045, .93, 'One extensor fires three times at each initial tilt', weight='bold', fontsize=19)
fig.text(.045, .877, 'Continuous vision  /  25 °C ambient drive  /  learning disabled', fontsize=12, color=gray)
with ZipFile(sys.argv[1]) as package:
    for j, (angle, spikes, tb, activation, tv, applied, delta) in enumerate(compare(package)):
        color = ['#ae4935', '#006f76'][j]
        grid[0, j].set_title(f'Initial pitch   {angle:+g}°', loc='left', weight='bold', color=color)
        for a in grid[:, j]:
            a.set_xlim(0, tv[-1])
            a.axhline(0, color=gray, lw=.7)
            a.grid(axis='y', color='#e2e8ed', lw=.75)
            a.tick_params(length=0, pad=5)
        grid[0, j].plot(tb, activation, color=color, lw=1.9)
        grid[0, j].plot(spikes, [.92] * len(spikes), '|', color=ink, markersize=12,
                        markeredgewidth=2, transform=grid[0, j].get_xaxis_transform())
        grid[0, j].margins(y=.28)
        grid[1, j].step(tv, applied, where='pre', color=color, lw=1.9)
        grid[2, j].plot(tv, delta, color=color, lw=2)
        grid[2, j].text(.02, .78, f'End   {delta[-1]:+.4f} mdeg', transform=grid[2, j].transAxes,
                        color=color, weight='bold')
        grid[2, j].set_xlabel('Time (ms)')
for a, label in zip(grid[:, 0], ['Extensor\nactivation', 'Applied pitch\ncommand Δ', 'Absolute error\nΔ (millidegrees)']):
    a.set_ylabel(label, labelpad=12)
fig.text(.045, .054, 'Ticks above activation mark measured spikes. Both differences use motor-off at the same tilt.', color=gray)
fig.text(.045, .022, 'Positive error change means worse alignment. These two runs do not test acquisition or retention.', color=gray)
fig.savefig('visual.png', dpi=170)
