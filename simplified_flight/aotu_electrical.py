"""Paired command and sham contrasts for the Collie et al. acute recordings."""
from collections import defaultdict
from hashlib import md5
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import json
import math
import re
import sys

import h5py
import numpy as np

from .aotu_rate import ACQUISITION_HZ,STRIDE,recover,spacing_check
from .thermal_escape_replay import TAU_M_MS,DT_MS,REFRACTORY

SOURCE = 'https://zenodo.org/records/15474938'
AUTHOR = 'https://github.com/wilson-lab/CollieWilson/tree/65d72773121ffe148b56b8ba4f594a7a51c51789'
# Official object checksums. Only derived measurements leave the data host.
ARCHIVES = {'AOTU019':'79c2bf2cdd0b2585eaebccee9762ac95',
            'AOTU025':'bbffb9f7df2ad832160defee6f437444'}

DT = STRIDE/ACQUISITION_HZ
_period = (REFRACTORY+1)*Fraction(str(DT_MS))*ACQUISITION_HZ/1000
if _period.denominator!=1:
    raise ValueError("grid spacing is not integral in recording samples")
PERIOD = int(_period)
# Columns in MATLAB are reversed in HDF5. The authors' sham is
# displaced by 3 s, the pre-command baseline covers the preceding 0.5 s.
SHIFT = round(3/DT)
PRE = math.floor(.5/DT)
EARLY = math.floor(TAU_M_MS/1000/DT)


def animals(folder,kind):
    archive = folder/(kind+'_iinj.zip')
    with archive.open('rb') as stream:
        if md5_bytes(stream)!=ARCHIVES[kind]:
            raise ValueError('source archive identity')
    seen = set()
    with ZipFile(archive) as z:
        for path in sorted(z.namelist()):
            filename = Path(path).name
            if not filename.endswith('.mat') or filename.startswith('._') or filename=='trackLR.mat':
                continue
            match = re.fullmatch(r'(\d{4}_\d\d_\d\d_fly\d+)_int.mat',filename)
            if not match or match[1] in seen:
                raise ValueError(('animal identity',path))
            seen.add(match[1])
            with h5py.File(BytesIO(z.read(path)),'r') as f:
                data = {k:f['int_'+k][:] for k in ('time','iinject','spikert','voltage','forward')}
            yield match[1],data
    if not seen:
        raise ValueError('no dated files')


def md5_bytes(stream):
    h = md5()
    while buf:=stream.read(2**20):
        h.update(buf)
    return h.hexdigest()


def columns(data):
    t = data['time'].ravel()
    if not np.isfinite(t).all() or not np.array_equal(np.rint((t-t[0])*ACQUISITION_HZ),
                                                     np.arange(len(t))*STRIDE):
        raise ValueError(('cadence',t[:4]))
    signals = {k:y.reshape((-1,len(t))) if y.ndim==1 else y
               for k,y in data.items() if k!='time'}
    command = signals['iinject']
    if command.ndim not in (2,3) or command.shape[-1]!=len(t):
        raise ValueError('unexpected MATLAB orientation')
    if any(x.shape!=command.shape for x in signals.values()):
        raise ValueError(('shape mismatch',[(k,x.shape) for k,x in signals.items()]))
    n = 1 if command.ndim==2 else command.shape[0]
    conditions = {1:('on',),2:('off','on')}[n]
    for i,key in enumerate(conditions):
        for j in range(command.shape[-2]):
            idx = (i,j) if command.ndim==3 else (j,)
            yield key,j,{k:y[idx] for k,y in signals.items()}


def windows(cmd):
    # The protocol always starts at the holding current. Some files
    # include a constant command offset. Subtract it before dosing.
    on = cmd!=cmd[0]
    transitions = np.diff(np.r_[0,on,0].astype(int))
    return zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1),strict=True)


def phase(x,l,r):
    return float(x[l:r].mean())


def pairs(x,s,e):
    def read(j,k):
        return phase(x,j,k)-phase(x,j-PRE,j)
    return read(s,e),read(s+SHIFT,e+SHIFT)


def displacement(x,s,e):
    u,v = pairs(x,s,e)
    return u-v


def event_window(counts,s,e):
    # The decimated command reveals onset within the bin ending at s,
    # offset in the bin ending at e. Exclude these for a lower bound.
    return int(counts[s+1:e].sum()),int(counts[s:e+1].sum())


def evaluate(columns):
    results = []
    omitted = defaultdict(int)
    observed = []
    for condition,trial,row in columns:
        cmd = row['iinject']
        if not np.isfinite(cmd).all():
            raise ValueError('nonfinite current')
        if np.all(cmd==cmd[0]):
            omitted['constant_command_columns']+=1
            continue
        if not all(np.isfinite(row[k]).all() for k in ('voltage','spikert')):
            omitted['nonfinite_ephys_columns']+=1
            continue
        counts,info = recover(row['spikert'])
        if counts is not None:
            info['point_spacing'] = spacing_check(counts,PERIOD)
        observed.append(dict(condition=condition,trial=trial,**info))
        for s,e in windows(cmd):
            s,e = int(s),int(e)
            if (s<PRE or e+SHIFT>=len(cmd) or
                not np.all(cmd[s:e]==cmd[s]) or not np.all(cmd[s-PRE:s]==cmd[0]) or
                not np.all(cmd[s+SHIFT-PRE:e+SHIFT]==cmd[0])):
                omitted['incomplete_or_overlapping_commands']+=1
                continue
            # For a 1 s command there can be either floor or ceil(1/DT)
            # stored high samples. Require the observed interval to support it.
            if not math.floor(1/DT)<=e-s<=math.ceil(1/DT):
                omitted['not_one_second']+=1
                continue
            amp = float(cmd[s]-cmd[0])
            v = row['voltage']
            b = phase(v,s-PRE,s)
            bc = phase(v,s+SHIFT-PRE,s+SHIFT)
            diff = (v[s:e]-b)-(v[s+SHIFT:e+SHIFT]-bc)
            spike,control = pairs(row['spikert'],s,e)
            fwd = row['forward']
            rec = dict(condition=condition,trial=trial,start=s,end=e,holding_pa=float(cmd[0]),
                    dose_pa=amp,baseline_mv=b,control_baseline_mv=bc,early_mv=float(diff[EARLY]),
                    late_mv=float(diff[math.ceil((e-s)/2):].mean()),
                    mean_mv=float(diff.mean()),baseline_rate=phase(row['spikert'],s-PRE,s),
                    pulse_hz=spike,sham_hz=control,difference_hz=spike-control,
                    delta_forward=displacement(fwd,s,e) if np.isfinite(fwd[s-PRE:e+SHIFT]).all() else None)
            if counts is not None:
                rec['pulse_events'] = event_window(counts,s,e)
                rec['control_events'] = event_window(counts,s+SHIFT,e+SHIFT)
            results.append(rec)
    return dict(steps=results,detector=observed,omitted=dict(omitted))


def animal_stats(data):
    grouped = defaultdict(list)
    for r in data['steps']:
        grouped[(r['condition'],r['dose_pa'])].append(r)
    summaries = []
    for (condition,amp),rows in sorted(grouped.items()):
        def avg(k):
            values = [r[k] for r in rows if r[k] is not None]
            return sum(values)/len(values) if values else None
        cell = {k:avg(k) for k in ('baseline_mv','control_baseline_mv','early_mv','late_mv',
                        'mean_mv','baseline_rate','pulse_hz','sham_hz','difference_hz','delta_forward')}
        cell.update(condition=condition,dose_pa=amp,n=len(rows))
        if all('pulse_events' in r for r in rows):
            cell.update(pulse_event_sum=[sum(r['pulse_events'][i] for r in rows) for i in range(2)],
                control_event_sum=[sum(r['control_events'][i] for r in rows) for i in range(2)],
                silent_steps=sum(r['pulse_events'][1]==0 for r in rows))
        if amp<0:
            k = cell['late_mv']
            # Current was on no later than the first stored high sample
            # and later than the last low sample. The late segment starts
            # after at least floor(0.5/DT) sample intervals.
            fractions = [-math.expm1(-DT*1000*i/TAU_M_MS) for i in (EARLY,EARLY+1)]
            scale = -math.expm1(-math.floor(.5/DT)*DT*1000/TAU_M_MS)
            expected = sorted([k*fractions[0],k*fractions[1]/scale])
            cell['resistance_effective_mohm'] = 1000*k/amp
            cell['early_prediction_mv'] = expected
            cell['residual_mv'] = [cell['early_mv']-q for q in reversed(expected)]
        summaries.append(cell)
    return summaries


def run(root,dest,kind):
    animals_out = {}
    for key,data in animals(root,kind):
        report = evaluate(columns(data))
        report['responses'] = animal_stats(report)
        print(kind,key,len(report['steps']),report['omitted'],
              sum(not r['compatible'] for r in report['detector']),len(report['detector']),flush=True)
        animals_out[key] = report
    result = dict(source=SOURCE,author_code=AUTHOR,md5=ARCHIVES[kind],type=kind,
                  timebase_hz=ACQUISITION_HZ,stride=STRIDE,early_index=EARLY,
                  period_raw=PERIOD,voltage_mv='sham and baseline subtracted',
                  rate_hz='stored convolved signal, sham and baseline subtracted',
                  animals=animals_out)
    (dest/(kind+'_electrical.json')).write_text(json.dumps(result,allow_nan=False)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
