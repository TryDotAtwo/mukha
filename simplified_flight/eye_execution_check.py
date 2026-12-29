"""Use the already archived nonempty exposure to check executor substitution."""
from pathlib import Path
import json
import numpy as np
import platform
import subprocess
import sys
from time import perf_counter_ns

from .pitch_snapshot import compare
from .vertical_archives import read_archive


SOURCE=('https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/resolve/8b99173dfd7a5ae6eb0efc24a6c00242ef1958d5/flight/molecular-pitch-20261229/molecular-pitch.zip',
        'f9770732a0eec9fda4685e3009a87db7f8c596e3442e25a900f4c045428520a9')


def archival(actual,expected):
    """Preserve the strict verdict across hosts, independently for each array."""
    differences=[]
    with np.load(actual,allow_pickle=False) as got,np.load(expected,allow_pickle=False) as old:
        if set(got.files)!=set(old.files):
            raise ValueError('different saved fields')
        for k in old.files:
            x,y=old[k],got[k]
            if x.shape!=y.shape or x.dtype!=y.dtype:
                raise ValueError(('type or shape',k))
            xs=x.ravel().view('u1').reshape(x.size,x.itemsize)
            ys=y.ravel().view('u1').reshape(y.size,y.itemsize)
            bad=np.flatnonzero(np.any(xs!=ys,axis=1))
            if len(bad):
                first=tuple(map(int,np.unravel_index(int(bad[0]),x.shape)))
                entry=dict(field=k,first=first,count=len(bad),old=str(x[first]),new=str(y[first]))
                if x.dtype.kind=='f':
                    entry.update(max_abs=float(np.max(np.abs(x-y))))
                if k=='body':
                    entry['columns']=np.unique(bad%x.shape[1]).tolist()
                differences.append(entry)
    return dict(fields=len(got.files),exact=not differences,differences=differences)


def replay():
    root=Path('archive')
    root.mkdir()
    with read_archive(SOURCE) as z:
        for p in z.namelist():
            if '/continuous/' in p and p.endswith(('.json','.npz')):
                (root/Path(p).name).write_bytes(z.read(p))
    parent=json.loads((root/'session.json').read_text())
    cut=parent['segments'][0]['end']
    ctx=parent['context']
    if ctx['induction'] or not cut<ctx['eye_ticks']<parent['end']:
        raise ValueError('not the intended held exposure')
    args=[sys.executable,'-u','-m','simplified_flight.pitch_session',
          '--inputs','resources','--tilt',str(ctx['tilt_deg']),'--condition',ctx['condition'],
          '--end',str(parent['end']),'--motor-transfer','lower','--vision','molecular',
          '--receptor-trace','--restore',str(root/'checkpoint.npz')]
    result=dict(source=SOURCE,start=cut,end=parent['end'],graph=ctx['graph'],runs={})
    for mode in ('batch','reference'):
        dest=Path(mode)
        call=args+['--retinal-execution',mode,'--output',mode]
        if result['runs']:
            call.append('--reuse')
        t=perf_counter_ns()
        subprocess.run(call,check=True)
        elapsed=perf_counter_ns()-t
        x=json.loads((dest/'session.json').read_text())
        if (x['start']!=cut or x['context']!=ctx or x['end']!=parent['end'] or
                x['eye_execution']['execution']!=mode or not x['photons'] or not x['dark_proposals']):
            raise ValueError('wrong profile, inactive stream or executor')
        compared=[]
        for row in x['segments']:
            original=next(a for a in parent['segments'] if a['start']==row['start'])
            if not all(row[k]==original[k] for k in ('end','photons','dark_proposals','spikes','classes')):
                raise ValueError(('different event count',row,original))
            compared.append(archival(dest/row['path'],root/row['path']))
        if len(compared)!=len(parent['segments'])-1:
            raise ValueError('missing exposure')
        fields=archival(dest/'end.npz',root/'end.npz')
        result['runs'][mode]=dict(wall_ns=elapsed,execution=x['eye_execution'],arrays=fields,traces=compared,
             rss_kib=x['peak_rss_kib'],setup_ns=x['setup_ns'],save_ns=x['trace_and_save_ns'],
             step_ns=x['step_ns'],segments=x['segments'])
        print('ARCHIVE_EXECUTOR',mode,fields,compared,flush=True)
    result['archived_exact']=all(z['exact'] for run in result['runs'].values()
                                 for z in (run['arrays'],*run['traces']))
    result['cpu']=platform.machine()
    result['host_terminal']=compare(Path('batch/end.npz'),Path('reference/end.npz'))
    result['host_traces']=[compare(Path('batch')/row['path'],Path('reference')/row['path'])
                           for row in result['runs']['reference']['segments']]
    if not result['archived_exact']:
        print('Historical comparison failed. Same-worker parity recorded separately.',flush=True)
    print('PAIRED_EYE',json.dumps(result,allow_nan=False))
    Path('paired-eye.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    replay()
