"""Bounds on all upstream drives to the current Tm population.

The paired perturbation tests published L2 feedback kinetics under the
same anatomical Ort drive. It makes no claim about feedback neuron IDs.
"""
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .retinal_vertical import (DT_MS, REST_MV, GRAPH_ID, DECAY, PARAMETERS, TOLERANCE,
                                compact_path, path_trace, published)
from .tm_sign import END, DURATIONS, TIME, TYPES, frame, metrics
from .resident_ort_pilot import AdaptedFlightVision


def saturation_ceiling(contacts):
    """All-tick, end-voltage bound even with release saturated at every synapse."""
    total=contacts*PARAMETERS['max_rate_per_contact_ms']*DT_MS
    maximum=-np.expm1(-total)
    tonic=-np.expm1(-.5*total)
    return (-REST_MV)*(maximum-tonic)/(1.-DECAY*(1.-maximum))


def capacities(anat,paths,targets,labels,source):
    direct=Counter()
    for x,y,c in paths['lamina_to_tm']:
        direct[y]+=c
    contacts=np.array([direct[b] for b in targets],dtype=np.int64)
    upper=saturation_ceiling(contacts)
    if not np.isfinite(upper).all() or np.any((upper<0.)|(upper>=-REST_MV)):
        raise ValueError('invalid release range')
    out={}
    for k in TYPES:
        m=labels==k
        c=contacts[m]
        u=upper[m]
        obs={str(t):source['measurements'][str(t)][k]['somatic']['peak_mv'] for t in DURATIONS}
        d=np.array([sum(n for a,e,n in anat.inputs(b)) for b in np.array(targets)[m]])
        if np.any(d<c):
            raise ValueError('inconsistent total contacts')
        row=dict(cells=len(c),contacts=int(c.sum()),input_share=float(c.sum()/d.sum()),
                 per_cell_min_med_max=[int(c.min()),float(np.median(c)),int(c.max())],
                 saturated_population_upper_mv=float(u.mean()),max_single_cell_mv=float(u.max()),
                 observed_peak_mv=obs,exceeds_population_upper={t:p>u.mean()+TOLERANCE for t,p in obs.items()},
                 exceeds_every_cell={t:p>u.max()+TOLERANCE for t,p in obs.items()})
        # bool conversion for comparisons to NumPy scalars.
        for field in ('exceeds_population_upper','exceeds_every_cell'):
            row[field]={t:bool(x) for t,x in row[field].items()}
        out[k]=row
        print('SATURATION',k,json.dumps(row),flush=True)
    return out,contacts,upper


# Pang et al. Curr Biol (2025), Eq. 1, Eq. 2B, L2 parameter values for
# Fig. 3B. y uses voltage units relative to the adapted equilibrium.
class RecurrentL2:
    tau_v=13.1
    tau_y=561.
    gain=12.7
    g=.169
    def __init__(self,indices,feedback):
        self.indices=indices
        self.adapt=np.zeros(len(indices))
        self.weight=self.gain if feedback else 0.
        self.a=-np.expm1(-DT_MS/self.tau_v)
        self.b=-np.expm1(-DT_MS/self.tau_y)

    def prepare(self,v,h):
        # The two right-hand sides sample the old state, then the regular
        # delayed retinal conductance acts on this prepared voltage.
        x=v[self.indices]-REST_MV
        h[self.indices]=REST_MV+x-self.a*(x+self.weight*self.adapt)
        self.adapt+=self.b*(np.where(x>0.,1.-self.g,self.g)*x-self.adapt)


def paired(anat,paths,vision,cells,labels,source,saved,arrays):
    light=frame(0,.5)
    eye=AdaptedFlightVision(vision,light,baseline_scope='uniform 0.5 linear-RGB screen before flash')
    neutral=eye.project(light)[1]
    black=eye.project(frame(0,0.))[1]
    if np.any(neutral) or np.any(black>=0.):
        raise ValueError('illumination')
    l2=sorted({y for _,y,_ in paths['l2']})
    if any(anat.kind[b]!='L2' for b in l2):
        raise ValueError('only L2 may change')
    step=min(DURATIONS)
    per=round(step/DT_MS)
    exposure=np.arange(0,END,step)
    if not np.array_equal(TIME,saved['time_ms']):
        raise ValueError('time axis differs')
    out={}
    for duration in DURATIONS:
        drive=np.where(exposure[:,None]<duration,black,neutral)
        out[duration]={}
        for mode in ('leak','feedback'):
            def init(index):
                return RecurrentL2(np.array([index[b] for b in l2]),mode=='feedback')
            v=path_trace(drive,per,vision.body_ids,compact_path(paths)[:2],cells,lamina_feedback=init)
            data=np.vstack((np.zeros_like(v[0]),v[1:-1:2]-REST_MV))
            results={}
            for kind in TYPES:
                group=data[:,labels==kind].T
                row=metrics(group)
                obs=source['measurements'][str(duration)][kind]['somatic']
                row['same_late_sign']=bool(row['late_mv']*obs['late_mv']>0)
                row['peak_error_mv']=row['peak_mv']-obs['peak_mv']
                tag=kind+'_'+str(duration)
                avg=group.mean(0)
                if kind=='Tm9':
                    err=float(np.max(abs(avg-saved[tag])))
                    if err>TOLERANCE:
                        raise ValueError(('sibling pathway changed',err))
                    row['unchanged_max_error_mv']=err
                arrays[mode+'_'+tag]=avg
                results[kind]=row
            out[duration][mode]=results
            print('L2_RESPONSE',duration,mode,json.dumps(results),flush=True)
    return out


def run(root,inputs,output):
    source=json.loads((inputs/'tm_sign.json').read_text())
    if source['graph']!=GRAPH_ID or set(source['sha256'])!=set(TYPES):
        raise ValueError('source graph or records')
    anat,vision,paths,_=published(root)
    cells=sorted({x for x,_,_ in paths['tm_to_t5']})
    labels=np.array([anat.kind[b] for b in cells])
    bound,contacts,upper=capacities(anat,paths,cells,labels,source)
    arrays=dict(targets=cells,types=labels,contacts=contacts,ceiling_mv=upper,time_ms=TIME)
    with np.load(inputs/'tm_native.npz',allow_pickle=False) as saved:
        r=paired(anat,paths,vision,cells,labels,source,saved,arrays)
    failure=[[duration,k] for duration in DURATIONS for k in TYPES
             if not r[duration]['feedback'][k]['same_late_sign']]
    print('FEEDBACK_MISSES',json.dumps(failure),flush=True)
    output.mkdir(exist_ok=True)
    result=dict(graph=GRAPH_ID,rate_per_contact_ms=PARAMETERS['max_rate_per_contact_ms'],dt_ms=DT_MS,
                saturation=bound,l2=r,sign_failures=failure,feedback_shape_only=True,induction=False)
    (output/'tm_ceiling.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(output/'tm_ceiling.npz',**arrays)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('recorded'),Path('vertical'))
