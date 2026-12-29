"""Causal choice of incoming scan or outgoing scatter on the live CPU."""
from dataclasses import dataclass
from fractions import Fraction
import os
import json
from hashlib import sha256
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import scipy
import numba

from .decisions import Decisions
from .threshold_graph import free_bytes


def machine():
    """Only compare timing records from the same worker and thread allocation."""
    cores = tuple(sorted(os.sched_getaffinity(0))) if hasattr(os,'sched_getaffinity') else os.cpu_count()
    return (platform.node(),platform.machine(),platform.processor(),cores,
            np.__version__,scipy.__version__,numba.__version__)


def csc_sizes(csr):
    # scipy csr.tocsc allocates output data, indices, indptr and casts
    # the CSR indices and pointers. No second copy of the values.
    i = max(csr.indptr.itemsize,csr.indices.itemsize,
            np.dtype(np.int64 if max(*csr.shape,csr.nnz)>np.iinfo(np.int32).max else np.int32).itemsize)
    permanent = csr.data.nbytes+i*(csr.nnz+csr.shape[1]+1)
    temporary = i*(csr.nnz+csr.shape[0]+1)
    return permanent,temporary


def fits(csr, available, reserve):
    if not isinstance(reserve,int) or reserve<0:
        raise ValueError('invalid remaining memory commitment')
    if available is None:
        return False
    permanent,temporary = csc_sizes(csr)
    return available>=permanent+max(reserve,temporary)


@dataclass(frozen=True)
class PairedTiming:
    """One independent exposure on this machine, never one row per tick.

    prep includes the extra orientation and any incremental compilation.
    Full paid kernel observations include timing, activation and cleanup.
    The first scan is useful work if used as the diagnostic.
    """
    source: str
    context: str
    prep: int
    pull: int
    push: int
    first_scan: int
    active: int
    duration: int
    instrument: int

    def __post_init__(self):
        if (not self.source or any(type(x) is not int or x<0 for x in
                (self.prep,self.pull,self.push,self.first_scan,self.active,self.duration,self.instrument))
                or not 0<self.active<=self.duration or not min(self.pull,self.push,self.first_scan)):
            raise ValueError('invalid paired timing or exposure')


def decide(records, known, unknown, *, already_built=False, scan_result=None):
    """Expected remaining nanoseconds, conditional on the pending queue.

    Estimate future duty from each matched exposure. The current slot is
    known active. A scan reveals whether the first cost is above the
    pre-observation break-even cost against immediate conversion. No tick
    is repeated. Count the observation and remove the consumed slot.
    """
    if type(known) is not int or known<1 or type(unknown) is not int or unknown<0:
        raise ValueError('decision requires a real nonempty slot')
    if not records:
        return Decisions(()).choose(),None
    cases=[]
    amounts = [known+Fraction(unknown*r.active,r.duration) for r in records]
    cutoff = sum((0 if already_built else r.prep)+h*r.push
                 for r,h in zip(records,amounts))/sum(amounts)
    for r,h in zip(records,amounts):
        build = 0 if already_built else r.prep
        costs={'incoming':r.first_scan+(h-1)*r.pull,'outgoing':build+h*r.push}
        then={'incoming':(h-1)*r.pull,'outgoing':build+(h-1)*r.push if h>1 else 0}
        trial=(r.first_scan>cutoff,r.first_scan+r.instrument,then)
        cases.append((r.source,costs,{'time_first_required_scan':trial}))
    state=Decisions(cases)
    if scan_result is not None:
        state=state.condition('time_first_required_scan',scan_result>cutoff)
    return state.choose(preferred='incoming'),cutoff


class Delivery:
    """One owner per circuit, reusing the topology's orientation where possible."""
    def __init__(self,graph,context):
        self.graph=graph
        self.context=sha256(repr((machine(),context)).encode()).hexdigest()
        self.records=()
        self.end=None
        self.reserve=0
        self.choices=[]
        self.chosen=None
        self.observation=None
        self.total_decision_ns=0
        self.total_build_ns=0

    def profiles(self, folder):
        """Read a prior only from this worker's explicit resource directory."""
        src=Path(folder)/'point-delivery.json'
        if not src.is_file():
            return
        rows=json.loads(src.read_text())
        active=[PairedTiming(**row) for row in rows if row.get('context')==self.context]
        if len({r.source for r in active})!=len(active):
            raise ValueError('repeated timing exposure')
        self.records=tuple(active)

    def report(self):
        return dict(context=self.context,choices=self.choices,build_ns=self.total_build_ns,
                    selection_including_build_ns=self.total_decision_ns)

    def plan(self,tick,end,*,reserve=0,measurements=None):
        if type(end) is not int or end<=tick or type(reserve) is not int or reserve<0:
            raise ValueError('expected a future end and nonnegative live array commitment')
        if measurements is not None:
            self.records=tuple(r for r in measurements if r.context==self.context)
        self.end=end
        self.reserve=reserve
        self.chosen=None
        self.observation=None

    def select(self,t,counts):
        """Called only at a nonempty slot before any irreversible delivery."""
        start=perf_counter_ns()
        g=self.graph
        left=None if self.end is None else self.end-t
        if left is not None and left<=0:
            raise ValueError('delivery outside the declared window')
        allocated=g.columns is not None
        memory=free_bytes() if not allocated else None
        allowed=allocated or fits(g.csr,memory,self.reserve)
        choice=None
        observe=False
        if not allowed:
            action,reason='incoming','unavailable transpose workspace'
        elif not self.records or left is None:
            # The pre-existing outgoing path is the numerical reference when
            # it fits. No speculative benchmark or fabricated cost on cold start.
            action,reason='outgoing','reference without compatible paired observations'
        else:
            n=len(counts)
            known=sum(int(counts[(t+i)%n]>0) for i in range(min(n,left)))
            unknown=max(0,left-n)
            choice,limit=decide(self.records,known,unknown,already_built=allocated)
            action,reason=choice.action,choice.reason
            if choice.next_observation:
                observe=True
                action='incoming'
                self.observation=(known,unknown,allocated)
        if action=='outgoing' and not allocated:
            before=perf_counter_ns()
            g.materialize()
            self.total_build_ns+=perf_counter_ns()-before
            if g.columns is None:
                action,reason='incoming','allocation failed safely'
        self.chosen=action
        self.choices.append(dict(tick=t,action=action,reason=reason,measure=observe,
              observations=len(self.records),free_bytes=memory,planned_end=self.end,
              no_test_ns=float(choice.risk) if choice else None,
              with_test_ns=float(choice.risk_after) if choice else None))
        self.total_decision_ns+=perf_counter_ns()-start
        return observe

    def update(self,t,elapsed):
        # The first required scan has already delivered its weighted arrivals.
        # Use only that elapsed time and plans fixed before the scan.
        start=perf_counter_ns()
        known,unknown,allocated=self.observation
        self.observation=None
        choice,_=decide(self.records,known,unknown,already_built=allocated,scan_result=elapsed)
        action=choice.action or 'incoming'
        if self.end<=t+1:
            action='incoming'
        if action=='outgoing' and self.graph.columns is None:
            if fits(self.graph.csr,free_bytes(),self.reserve):
                before=perf_counter_ns()
                self.graph.materialize()
                self.total_build_ns+=perf_counter_ns()-before
            if self.graph.columns is None:
                action='incoming'
        self.chosen=action
        self.choices.append(dict(tick=t+1,observed_ns=elapsed,action=action,
                                 observations=choice.support,reason=choice.reason))
        self.total_decision_ns+=perf_counter_ns()-start
