"""Apply two distinct interventions using the archived fixed-LIC paths."""
import json
from pathlib import Path
import numpy as np

from reference.wt_transfer import HZ,N
from .thermal_escape_replay import GRAPH as GRAPH_ID


def compare(on,off,width):
    before=on[-width:]
    after=off[-width:]
    mean=float((after-before).mean())
    sd1=float(before.std())
    sd0=float(after.std())
    gain=100*(sd1/sd0-1)
    return dict(start_ms=(N-width)*1000/HZ,duration_ms=width*1000/HZ,
                loss_minus_intact_mv=mean,sd_intact_mv=sd1,sd_removed_mv=sd0,
                boost_percent=gain,negative_shift=mean<0,positive_gain=gain>0)


def run():
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    src=Path('local')
    info=json.loads((src/'lic_loop.json').read_text())
    if info['graph']!=GRAPH_ID or HZ!=1000:raise ValueError('unexpected graph or rate')
    cases={}
    with np.load('parent/dark-constraint/prediction.npz',allow_pickle=False) as ref,\
         np.load(src/'lic_loop.npz',allow_pickle=False) as x:
        if not (np.array_equal(x['tonic'],ref['tonic']) and
                np.array_equal(x['time_ms'],ref['time_ms']) and len(x['tonic'])==N):
            raise ValueError('unmatched intervention histories')
        for name,r in info['interventions'].items():
            i=r['driven'].index(info['aperture'])
            on=x[name+'_receptors_mV'][:,i]
            cases[name]={}
            for condition,key in (('remove','isolated'),('hold','tonic')):
                off=ref[key]
                full=compare(on,off,N)
                tail=compare(on,off,800*HZ//1000)
                cases[name][condition]=dict(full=full,tail=tail,both_directions=
                    full['negative_shift'] and tail['positive_gain'])
                print('LOSS',name,condition,full['loss_minus_intact_mv'],tail['boost_percent'],
                      full['boost_percent'],tail['sd_intact_mv'],tail['sd_removed_mv'],flush=True)
    record=dict(graph=GRAPH_ID,body=info['aperture'],published='10.1371/journal.pone.0004306',
                measured_lic=False,temperature_matched=False,matched_input=False,
                repeated_stimulus=False,cases=cases,biological_acceptance=False)
    (out/'block.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
