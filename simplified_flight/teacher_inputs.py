"""Replay only two PPL101 target rows, with bounded spatial APL contributions.

No neuron generates input on behalf of a missing observation. The releases of
all other point neurons are frozen to the original two recorded histories.
"""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np
from pyarrow.feather import read_table

from .thermal_escape_replay import A,B,C,DELAY,DT_MS,GRAPH,GRAPH_MANIFEST,REFRACTORY,RESET,REST,TAU_S_MS,THRESHOLD
from .teacher_baseline import compare


def read_intervals(archive,folder,first,stop):
    rows=[]
    tick=first
    for name in archive.namelist():
        p=Path(name)
        if str(p.parent)!=folder:
            continue
        m=re.fullmatch(r'ticks-(\d+)-(\d+)\.npz',p.name)
        if m and first<=int(m[1])<stop:
            rows.append((int(m[1]),int(m[2]),name))
    pieces=[]
    for lo,hi,key in sorted(rows):
        if lo!=tick or hi>stop:
            raise ValueError(('gap or overlap',folder,lo,tick))
        with np.load(BytesIO(archive.read(key)),allow_pickle=False) as f:
            volts,events=f['volts'],f['events']
            if len(volts)!=hi-lo or (len(events) and not
                    (np.min(events[:,0])>=lo and np.max(events[:,0])<hi)):
                raise ValueError('misaligned trace')
            pieces.append((volts,events))
        tick=hi
    if tick!=stop:
        raise ValueError('incomplete record')
    return pieces


def history(prefix,suffix,split,end,metadata,spatial):
    h=metadata['context']
    if (h['graph']!=GRAPH or h['condition']!='sham-no_current'
            or h['dt_s']!=DT_MS/1000. or h['spatial_apl']!=spatial
            or metadata['induction'] or (split,end)!=(metadata['start'],metadata['end'])):
        raise ValueError('incompatible exposure')
    v,e=map(np.concatenate,zip(*(prefix+suffix)))
    if len(v)!=end or len(v[0])!=len(metadata['monitor_ids']):
        raise ValueError('incomplete monitor')
    return dict(volts=v,events=e,monitor=metadata['monitor_ids'],context=h,cut=split)


def records(root,manifest):
    paths={}
    for name,_,size,sha in manifest:
        if name.endswith('.zip'):
            p=root/name
            with p.open('rb') as stream:
                from hashlib import file_digest
                if p.stat().st_size!=size or file_digest(stream,'sha256').hexdigest()!=sha:
                    raise ValueError('wrong archive '+name)
            paths[p.stem]=p
    with ZipFile(paths['local-session']) as point:
        plus='gamma1-session/induce'
        express='gamma1-session/express'
        m=json.loads(point.read(plus+'/session.json'))
        p=json.loads(point.read(express+'/session.json'))
        if (not m['induction'] or m['context']!=p['context'] or
                m['monitor_ids']!=p['monitor_ids'] or m['start']!=0):
            raise ValueError('not a passive continuation')
        cut,end=p['start'],p['end']
        point_record=history(read_intervals(point,plus,0,cut),
                read_intervals(point,express,cut,end),cut,end,p,False)
    with ZipFile(paths['joint-prefix']) as old, ZipFile(paths['retinal-slope']) as new:
        q=json.loads(old.read('combined-abort/failure.json'))
        folder='retinal-slope/projected'
        s=json.loads(new.read(folder+'/session.json'))
        # Monitor in both runs is the sorted union in molecular_session.setup.
        if q['checkpoint']!=cut or p['monitor_ids']!=s['monitor_ids']:
            raise ValueError('different observation')
        for k in ('graph','condition','local','vision','retina','dt_s','heat','muscle','tilt_deg'):
            if not q['context'][k]==s['context'][k]==p['context'][k]:
                raise ValueError('different input '+k)
        spatial=history(read_intervals(old,'combined-abort/prefix/combined',0,cut),
                read_intervals(new,folder,cut,end),cut,end,s,True)
    return {'point':point_record,'spatial':spatial}


def layout(zip_path,*,with_classes=False):
    params=json.loads(Path('reports/malecns_sign_diagnostic.json').read_text())['spec']
    with ZipFile(zip_path) as z:
        def raw(name):
            return z.read('data/derived/malecns_v1_candidates/'+name)
        manifest=raw('manifest.json')
        if not sha256(manifest).hexdigest()==GRAPH_MANIFEST==params['graph_manifest_sha256']:
            raise ValueError('wrong graph')
        entries=json.loads(manifest)['files']
        def read(name):
            b=raw(name)
            if sha256(b).hexdigest()!=entries[name]['sha256']:
                raise ValueError('changed '+name)
            return BytesIO(b)
        ids,ptr,src,w=[np.load(read(n+'.npy'),allow_pickle=False) for n in
                       ('body_ids','indptr','indices','synapse_counts')]
        nodes=read_table(read('nodes.feather'),columns=['bodyId','type']+(['class'] if with_classes else []))
        tx=read_table(read('neurotransmitters.feather'),columns=['body','consensus_nt'])
    if not np.array_equal(nodes['bodyId'].to_numpy(),ids):
        raise ValueError('unordered source labels')
    nt=dict(zip(tx['body'].to_pylist(),tx['consensus_nt'].to_pylist(),strict=True))
    signed=dict(params['shared_assumptions'],unclear=0)
    kinds=nodes['type'].to_pylist()
    units=np.array([params['weight_mv_per_contact']*signed[nt.get(int(a)) or 'missing_annotation']
                    for a in ids],dtype=np.float64)
    if with_classes:
        return ids,ptr,src,w,kinds,units,nodes['class'].to_pylist()
    return ids,ptr,src,w,kinds,units


def anatomy(zip_path, teachers):
    ids,ptr,src,w,kinds,units=layout(zip_path)
    if {int(b) for b,k in zip(ids,kinds) if k=='PPL101'}!=set(teachers):
        raise ValueError('incorrect teacher selection')
    for b in teachers:
        j,=np.flatnonzero(ids==b)
        edges={}
        for i in range(ptr[j],ptr[j+1]):
            a=int(ids[src[i]])
            unit=units[src[i]]
            name=kinds[src[i]] or 'untyped'
            edges[a]=(int(w[i]),float(unit),name)
        yield b,edges

def paths(events,n,edges,spatial):
    slots=[[] for _ in range(n)]
    for tick,src in events:
        a=int(src)
        arrival=int(tick)+DELAY
        if a in edges and arrival<n:
            w,u,kind=edges[a]
            if spatial and kind=='APL':
                raise ValueError('APL cannot also emit point events')
            if u:
                slots[arrival].append((kind,w*u))
    release=-math.expm1(-DT_MS/TAU_S_MS)
    lower=0.
    if spatial:
        for w,u,k in edges.values():
            if k=='APL':
                if u>=0:
                    raise ValueError('wrong polarity')
                for _ in range(w):
                    lower+=u*release
    return slots,lower


def family(name):
    for prefix in ('KCab',"KCa'b'",'KCg'):
        if name.startswith(prefix):
            return prefix
    return name if name in ('KC','APL') else 'other'


def sum_inputs(slots,bottom,mask):
    lows=[]
    highs=[]
    for t,contributions in enumerate(slots):
        # Spatial inbox is written before point arrivals by LivePoint.
        lo=bottom if t>=DELAY else 0.
        hi=0.
        for name,w in contributions:
            if not mask(name,w):
                lo+=w
                hi+=w
        lows.append(lo)
        highs.append(hi)
    return lows,highs


def recorded(inputs,observed,spikes):
    # Validate the archived reset sequence. For the spatial case an
    # interval encloses the unobserved, delayed graded secretion.
    ready=0
    g0=g1=0.
    v=REST
    exact=0
    for t,((lo,hi),meas) in enumerate(zip(zip(*inputs),observed,strict=True)):
        spike=t in spikes
        if t<ready:
            if spike or meas!=RESET:
                raise ValueError(('refractory',t))
            exact+=1
            continue
        a=REST+A*(v-REST)+C*g0
        b=REST+A*(v-REST)+C*g1
        if spike:
            if b<=THRESHOLD or meas!=RESET:
                raise ValueError(('threshold or reset',t,b,meas))
            g0=g1=0.
            ready=t+REFRACTORY
        else:
            if not a<=meas<=min(THRESHOLD,b):
                raise ValueError(('voltage',t,a,meas,b))
            g0=B*g0+lo
            g1=B*g1+hi
        exact+=a==b
        v=float(meas)
    return exact


def count_bounds(inputs):
    """Outer count range over all bounded APL histories by last-reset time.

    A possible spike at t creates a new start at t+REFRACTORY, with
    v=RESET, g=0. Non-firing histories proceed with the high voltage
    clipped at threshold. Discarding correlations can only widen.
    """
    lo,hi=inputs
    if not 0<A<1 or not 0<B<1 or C<=0 or REFRACTORY<=0 or RESET!=REST:
        raise ValueError('unsupported scalar dynamics')
    n=len(lo)
    reach={0:(0,0)}
    terminal=[]
    for start in range(n):
        if start not in reach:
            continue
        least,most=reach[start]
        x=y=REST
        u=w=0.
        for t in range(start,n):
            x=REST+A*(x-REST)+C*u
            y=REST+A*(y-REST)+C*w
            if y>THRESHOLD:
                nxt=t+REFRACTORY
                if nxt>=n:
                    terminal.append((least+1,most+1))
                else:
                    z=reach.get(nxt,(least+1,most+1))
                    reach[nxt]=(min(least+1,z[0]),max(most+1,z[1]))
                if x>THRESHOLD:
                    break
                y=THRESHOLD
            u=B*u+lo[t]
            w=B*w+hi[t]
        else:
            terminal.append((least,most))
    return [min(k for k,_ in terminal),max(k for _,k in terminal)]


MASKS={
    'unaltered':lambda name,w:False,
    'remove_ab':lambda name,w:name.startswith('KCab'),
    'remove_gamma':lambda name,w:name.startswith('KCg'),
    'remove_KC':lambda name,w:name.startswith('KC'),
    'only_positive_KC_and_APL':lambda name,w:name!='APL' and not (name.startswith('KC') and w>0),
}


def audit(row,teacher,edges):
    voltage=row['volts'][:,row['monitor'].index(teacher)]
    e=row['events']
    spikes=set(map(int,e[e[:,1]==teacher,0]))
    spatial=row['context']['spatial_apl']
    slots,bottom=paths(e,len(voltage),edges,spatial)
    contacts=Counter()
    positive=Counter()
    negative=Counter()
    for w,_,k in edges.values():
        contacts[family(k)]+=w
    for inputs in slots:
        for k,w in inputs:
            (positive if w>0 else negative)[family(k)]+=w
    counts={}
    for name,mask in MASKS.items():
        y=sum_inputs(slots,bottom,mask)
        if name=='unaltered':
            exact=recorded(y,voltage,spikes)
        bounds=count_bounds(y)
        counts[name]=bounds
    a,b=counts['unaltered']
    if not a<=len(spikes)<=b or (not spatial and (a!=b or exact!=len(voltage))):
        raise ArithmeticError('original output not recovered')
    return dict(full_contacts_by_family=dict(contacts),
        point_signed_jump_sums_before_refractory_mV=dict(positive=positive,negative=negative),
        APL_spatial_signed_jump_minimum_per_tick_mV=bottom,
        exact_or_refractory_checks=exact,voltage_ticks_enclosed=len(voltage),
        observed_count=len(spikes),first_spike=min(spikes,default=None),
        count_outer_bounds=counts)


def run(archive,graph,baseline):
    manifest=json.loads(Path('tools/publish/local_session_20261229.json').read_text())
    rows=records(Path(archive),manifest)
    spec=rows['point']['context']['local']
    reference=json.loads(Path(baseline).read_text())['reference']
    data={}
    for name,s in rows.items():
        events=s['events']
        cells={b:compare(int(np.sum(events[:,1]==b)),reference[role])
               for group,role in (('targets','MBON11'),('teachers','PPL101')) for b in spec[group]}
        data[name]=dict(ticks=len(s['volts']),switch=s['cut'],counts=cells,inputs={})
    for teacher,edges in anatomy(graph,spec['teachers']):
        for name,row in rows.items():
            data[name]['inputs'][teacher]=audit(row,teacher,edges)
    return dict(graph=GRAPH,dt_ms=DT_MS,heat=False,
        intervention='frozen point afferents, spatial APL in clip range',
        results=data, closed_loop_intervention=False, biological_validation=False)


if __name__=='__main__':
    print(json.dumps(run(*sys.argv[1:]),indent=2,allow_nan=False))
