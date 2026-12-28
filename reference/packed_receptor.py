"""Ordered population SSA on packed, per-receptor histograms.

The stochastic state remains serializable as the scalar reference format.
No molecular population is shared across different receptors. The scratch
space grows only when the current number of distinct occupied states grows.
"""
from collections import Counter
import math
import numpy as np
from numba import njit

from .absorbed_photons import Receptor,membrane,tick_input,G_TRP_PS
from .grouped_vistrans import BASAL,DT,EPS,LA,_SELECTION_ORDER
from .labelled_vistrans import _terms,_event


@njit
def _rates(x,v,ns):
    compact,branches=_terms(x,v,ns,0.)
    if not math.isfinite(compact) or compact<0:raise ArithmeticError('invalid total hazard')
    for q in branches:
        if not math.isfinite(q) or q<0:raise ArithmeticError('invalid hazard')
    return compact,branches


@njit
def _move(state,n,p,q,j,code,v,ns,sites):
    # Insertion order is visible to the photon rank and to the next
    # uniform in the reaction stream. Never exchange with the last row.
    dest=state[j,:7].copy()
    _event(dest,code)
    state[j,7]-=1
    if state[j,7]==0:
        for k in range(j,n-1):
            for r in range(8):state[k,r]=state[k+1,r]
            p[k]=p[k+1]
            q[k]=q[k+1]
        n-=1
    else:q[j]=state[j,7]*p[j]
    found=n
    for k in range(n):
        same=True
        for r in range(7):
            if state[k,r]!=dest[r]:
                same=False
                break
        if same:
            found=k
            break
    if found==n:
        if n==len(state):
            if n>=sites:raise ArithmeticError('population conservation')
            # Geometric growth amortizes allocation. Only the population
            # size itself limits the number of retained chemical classes.
            cap=min(sites,2*n)
            larger=np.empty((cap,8),np.int64)
            prop=np.empty(cap)
            weight=np.empty(cap)
            larger[:n]=state
            prop[:n]=p
            weight[:n]=q
            state,p,q=larger,prop,weight
        for r in range(7):state[n,r]=dest[r]
        state[n,7]=0
        p[n]=LA+_rates(dest,v,ns)[0]
        n+=1
    state[found,7]+=1
    q[found]=state[found,7]*p[found]
    return state,n,p,q


@njit
def _advance(state,n,p,q,v,ns,chem,arrivals,accepted,sites):
    total=0.
    for i in range(n):
        p[i]=LA+_rates(state[i,:7],v,ns)[0]
        q[i]=state[i,7]*p[i]
        total+=q[i]
    start=0.
    for i in range(len(arrivals)+1):
        end=DT if i==len(arrivals) else arrivals[i,0]
        if not start<=end<=DT:raise ValueError('timing')
        if end>start:
            elapsed=-math.log(1.-chem.random())/total
            while elapsed<=end-start:
                target=chem.random()*total
                c=0.
                take=n
                for j in range(n):
                    c+=q[j]
                    if target<c:
                        take=j
                        break
                if take==n:raise ArithmeticError('invalid hazard partition')
                compact,branches=_rates(state[take,:7],v,ns)
                residue=(1.-chem.random())*compact
                code=0
                if residue>EPS:
                    for a in range(len(branches)):
                        residue-=branches[a]
                        if residue<=EPS:
                            code=_SELECTION_ORDER[a]
                            break
                if code:
                    state,n,p,q=_move(state,n,p,q,take,code,v,ns,sites)
                    total=0.
                    for j in range(n):total+=q[j]
                elapsed+=-math.log(1.-chem.random())/total
        if i==len(arrivals):break
        rank=int(arrivals[i,1])
        slot=int(arrivals[i,2])
        if not 0<=rank<sites or not -1<=slot<BASAL[1]:raise ValueError('invalid rank or slot')
        hit=n
        for j in range(n):
            if rank<state[j,7]:
                hit=j
                break
            rank-=state[j,7]
        if hit==n:raise ArithmeticError('unrepresented site')
        accepted[i]=slot<0 or slot<state[hit,1]
        if accepted[i]:
            state,n,p,q=_move(state,n,p,q,hit,13 if slot<0 else 2,v,ns,sites)
            total=0.
            for j in range(n):total+=q[j]
        start=end
    opened=0
    size=0
    for i in range(n):
        opened+=state[i,6]*state[i,7]
        size+=state[i,7]
    if size!=sites:raise ArithmeticError('lost sites')
    return state,n,p,q,opened


class PackedReceptor:
    """Take ownership of a reference cell. The original must not be stepped."""
    membrane_step=staticmethod(membrane)

    def __init__(self,cell):
        if not cell.valid:raise ValueError('incomplete molecular step')
        self.origin=cell
        self.state=cell.state
        self.tick=cell.tick
        self.sites=cell.sites
        self.spontaneous_rate_per_g=cell.spontaneous_rate_per_g
        self.buffer=np.asarray([(*x,c) for x,c in cell.population.items()],np.int64)
        self.n=len(self.buffer)
        self.p=np.empty(self.n)
        self.q=np.empty(self.n)
        self.empty=np.empty((0,3))
        self.flags=np.empty(0,bool)
        # Both scalar engines use the 53-bit MT draw. Transfer the entire
        # state, including the position at the next twist.
        ver,keys,self.gauss=cell.chemistry.getstate()
        if ver!=3 or len(keys)!=625:raise ValueError('unsupported MT checkpoint')
        mt=np.random.MT19937(0)
        mt.state={'bit_generator':'MT19937','state':{
            'key':np.array(keys[:-1],np.uint32),'pos':keys[-1]}}
        self.rng=np.random.Generator(mt)
        self.last_dark=()

    def advance(self,tick,rate_per_s,*,feedback=0.,tonic=None,observed=None):
        cell=self.origin
        if not cell.valid or tick!=self.tick or not math.isfinite(feedback):
            raise ValueError('invalid receptor or clock')
        if observed is None:
            events=tick_input(cell.light,rate_per_s,self.sites) if rate_per_s else ()
        else:
            if rate_per_s is not None:
                raise ValueError('choose an optical stream or an absorption rate')
            previous=0.
            for offset,rank in observed:
                if not (previous<=offset<DT and type(rank) is int and 0<=rank<self.sites):
                    raise ValueError('invalid ordered photon marks')
                previous=offset
            events=observed
        cell.valid=False
        start=tick*DT
        end=(tick+1)*DT
        attempts=()
        if cell.source is not None and cell.source.next<end:
            attempts=tuple((min(math.nextafter(DT,0.),t-start),rank,slot)
                           for t,rank,slot in cell.source.before(end))
        if events or attempts:
            items=sorted([*( (t,j,-1) for t,j in events),*attempts],key=lambda x:x[0])
            arrivals=np.asarray(items,np.float64)
            flags=np.empty(len(items),bool)
        else:arrivals,flags=self.empty,self.flags
        self.buffer,self.n,self.p,self.q,opened=_advance(
            self.buffer,self.n,self.p,self.q,self.state[0],self.state[-1],self.rng,
            arrivals,flags,self.sites)
        self.last_dark=tuple((*x,bool(y)) for x,y in zip(items,flags) if x[-1]>=0) if attempts else ()
        current=G_TRP_PS*.001*max(-self.state[0],0.)*opened
        self.state=self.membrane_step(self.state,opened,feedback,tonic=tonic)
        self.tick+=1
        cell.valid=True
        return events,opened,current

    def checkpoint(self):
        cell=self.origin
        if not cell.valid:raise ValueError('incomplete molecular step')
        cell.tick=self.tick
        cell.state=self.state
        cell.population=Counter({tuple(map(int,x[:7])):int(x[7]) for x in self.buffer[:self.n]})
        mt=self.rng.bit_generator.state['state']
        cell.chemistry.setstate((3,(*map(int,mt['key']),int(mt['pos'])),self.gauss))
        return cell.checkpoint()
