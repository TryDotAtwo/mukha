"""Small pulse diagnostics on a full *point* CSR. No policy or learning.

A delay slot owns one sorted spike frontier. A source is visited once in
that slot and can fire again. Count signed, weighted coincident arrivals
separately. Spikes that arrive during refractoriness are discarded.
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from pyarrow.feather import read_table
from scipy.sparse import csr_matrix

from .thermal_escape_replay import REST, RESET, THRESHOLD, A, B, C, DELAY, REFRACTORY
from .threshold_graph import free_bytes


def chemistry(a,root):
    audit=json.loads(Path('reports/malecns_neurochemistry_audit.json').read_text())
    spec=json.loads(Path('reports/malecns_sign_diagnostic.json').read_text())['spec']
    if spec['graph_manifest_sha256']!=audit['graph_manifest_sha256']:
        raise ValueError('chemistry graph')
    with ZipFile(root/'graph.zip') as z:
        paths=[p for p in z.namelist() if p.endswith('malecns_v1_candidates/neurotransmitters.feather')]
        manifest=(paths[0].rsplit('/',1)[0]+'/manifest.json') if len(paths)==1 else None
        if manifest in z.namelist():
            blob=z.read(paths[0])
            meta=z.read(manifest)
            if sha256(meta).hexdigest()!=spec['graph_manifest_sha256']:
                raise ValueError('different CSR manifest')
            sha=json.loads(meta)['files']['neurotransmitters.feather']['sha256']
            location=paths[0]
        else:
            auth=json.loads(Path('reports/malecns_source_lock.json').read_text())
            src,=[r for r in auth['files'] if r['name'].startswith('body-neurotransmitters-')]
            sha=src['sha256']
            location=src['pinned_url']
            with urlopen(location,timeout=90) as f:
                blob=f.read()
    if sha256(blob).hexdigest()!=sha:
        raise ValueError('chemistry identity')
    tab=read_table(BytesIO(blob),columns=['body','consensus_nt'])
    labels=dict(zip(tab['body'].to_pylist(),tab['consensus_nt'].to_pylist(),strict=True))
    if len(labels)!=len(tab):
        raise ValueError('duplicate chemistry ids')
    label=[labels.get(int(b)) or 'missing_annotation' for b in a.ids]
    return spec,label,dict(sha256=sha,source=location)


class Routes:
    """Own the anatomical layout once across current-sign hypotheses."""

    def __init__(self,a,*,defer=False):
        n=len(a.ids)
        self.n=n
        self.csr=csr_matrix((a.weights,a.src,a.ptr),shape=(n,n),copy=False)
        if not self.csr.has_canonical_format:
            raise ValueError('expected canonical published input')
        self.columns=None
        if not defer:
            from .delivery_choice import fits
            if fits(self.csr,free_bytes(),0):
                self.materialize()

    @property
    def layout(self):
        return 'outgoing' if self.columns is not None else 'incoming'

    def materialize(self):
        if self.columns is None:
            try:
                self.columns=self.csr.tocsc()
            except MemoryError:
                # The original canonical CSR remains live.
                pass

    def deliver(self,frontier,gain,arrival):
        frontier = frontier[gain[frontier]!=0]
        if not len(frontier):
            return np.empty(0,np.intp)
        if self.columns is None:
            rows=self.csr[:,frontier].tocoo()
            weights=rows.data*gain[frontier[rows.col]]
            np.add.at(arrival,rows.row,weights)
            return np.unique(rows.row)
        destinations=[]
        p=self.columns.indptr
        for pre in frontier:
            if gain[pre]==0:
                continue
            first,last=p[pre:pre+2]
            ids=self.columns.indices[first:last]
            weights=self.columns.data[first:last]*gain[pre]
            # Canonical matrix => distinct targets inside this column.
            # Different columns update the same destination in CSR order.
            arrival[ids]+=weights
            destinations.append(ids)
        if not destinations:
            return np.empty(0,np.intp)
        return np.unique(np.concatenate(destinations))


class Pulse:
    """Tick semantics of the isolated point path with no local contacts."""

    def __init__(self,graph,gain,exceptions=()):
        self.graph=graph
        self.gain=np.array(gain,dtype=float,copy=True)
        if self.gain.shape!=(graph.n,) or not np.isfinite(self.gain).all():
            raise ValueError('one finite signed unit per source')
        self.gain.flags.writeable=False
        self.refractory=np.full(graph.n,REFRACTORY,np.int64)
        self.refractory[list(exceptions)]=0
        self.tick=0
        self.v=np.full(graph.n,REST,dtype=np.float64)
        self.g=np.zeros(graph.n,np.float64)
        self.ready=np.zeros(graph.n,np.int64)
        self.arrival=np.zeros(graph.n,np.float64)
        self.pending=[np.empty(0,np.intp) for _ in range(DELAY)]
        self.active=np.empty(0,np.intp)

    def fork(self):
        import copy
        other=copy.copy(self)
        for name in ('v','g','ready','arrival'):
            setattr(other,name,getattr(self,name).copy())
        # Slots and active indices are immutable and replaced on update.
        other.pending=list(self.pending)
        return other

    def window(self,start,indices,drive,monitor):
        if (start!=self.tick or drive.ndim!=2 or drive.shape[1]!=len(indices) or
                not np.isfinite(drive).all() or len(np.unique(indices))!=len(indices) or
                np.any(indices<0) or np.any(indices>=self.graph.n)):
            raise ValueError('bad window clock, channels or input')
        self.active=np.union1d(self.active,indices)
        volts=np.empty((len(drive),len(monitor)),float)
        currents=np.empty_like(volts)
        events=[]
        for k,row in enumerate(drive):
            tick=self.tick
            slot=tick%DELAY
            # Fetch queued rows now. Their current is added only in finish.
            touched=self.graph.deliver(self.pending[slot],self.gain,self.arrival)
            if len(touched):
                self.active=np.union1d(self.active,touched)
            ready=self.active[self.ready[self.active]<=tick]
            self.v[ready]=REST+A*(self.v[ready]-REST)+C*self.g[ready]
            fired=ready[self.v[ready]>THRESHOLD]
            self.g[ready]*=B
            self.g[ready]+=self.arrival[ready]
            self.arrival[touched]=0.
            enabled=self.ready[indices]<=tick
            self.v[indices[enabled]]+=row[enabled]
            self.v[fired]=RESET
            self.g[fired]=0.
            self.ready[fired]=tick+self.refractory[fired]
            self.pending[slot]=fired
            if fired.size:
                events.extend((tick,int(j)) for j in fired)
            volts[k]=self.v[monitor]
            currents[k]=self.g[monitor]
            self.tick+=1
        if not np.isfinite(self.v).all() or not np.isfinite(self.g).all():
            raise ArithmeticError('invalid point state')
        return np.asarray(events,np.int64).reshape(-1,2),volts,currents
