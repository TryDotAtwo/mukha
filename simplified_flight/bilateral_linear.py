"""Small-signal vertical feedback on the actual, tonically loaded projection."""
from pathlib import Path
import json
import numpy as np
from scipy.sparse import csr_matrix,eye
from scipy.sparse.linalg import spsolve
from .bilateral_vertical import POLARITY,AXON,RECIPROCAL
from .retinal_vertical import GRAPH_ID,published
from .live_signed_point import Topology,LivePoint
from .point_frontier import chemistry
from .pitch_response import assign
from .relay_operating import traces
from .thermal_escape_replay import A,REST,DT_MS


def linearize(circuit,kinds):
    top=circuit.topology
    rows=np.flatnonzero(np.isin(kinds,tuple(POLARITY)))
    # The resting shunt includes every assigned graded projection into this group.
    j=circuit.joint
    g=np.zeros(len(kinds))
    i=np.zeros_like(g)
    g[j.targets]=j.g
    i[j.targets]=j.current
    idx=np.full(len(kinds),-1,np.intp)
    idx[rows]=np.arange(len(rows))
    gains={}
    info={}
    for role,(src,dst,n,config) in zip(top.roles,top.operators,strict=True):
        selected=(idx[dst]>=0)&(idx[src]>=0)
        if not selected.any():continue
        if 'source_offsets_mv' in config:raise ValueError('nonlocal offset derivative')
        x,y=src[selected],dst[selected]
        G=g[y]
        if (G<=0).any():raise ArithmeticError('missing graded baseline')
        scale=-np.expm1(-DT_MS*G)/G
        attenuation=np.exp(-DT_MS*G)
        deriv=(DT_MS*attenuation-scale)/G
        h=scale*(config['chloride_mv']-REST)+deriv*i[y]
        num=A*h*n[selected]*config['max_rate_per_contact_ms']/(4*config['rise_mv'])
        gains[role]=csr_matrix((num/(1-A*attenuation),(idx[y],idx[x])),shape=(len(rows),len(rows)))
        info[role]=dict(pairs=len(x),contacts=int(n[selected].sum()))
    return rows,gains,info


def analyze(kinds,mat):
    # Only LPi cells lie on a cycle after elimination of the T cells.
    t=np.flatnonzero(np.isin(kinds,('T4c','T5c','T4d','T5d')))
    l=np.flatnonzero(np.isin(kinds,('LPi34','LPi43')))
    v=np.flatnonzero(kinds=='VS')
    if mat[t][:,t].nnz or mat[:,v].nnz:raise ValueError('unexpected feedback')
    sign=np.array([POLARITY[k] for k in kinds])
    cc=mat.tocoo()
    if np.any(sign[cc.row]*cc.data*sign[cc.col]<0):
        raise ValueError('unsigned return cannot be inferred')
    # For a nonnegative return the stability boundary is unit DC gain,
    # since delay and the two first-order filters have unit DC gain.
    q=(mat[l][:,l]+mat[l][:,t]@mat[t][:,l]).toarray()
    q=sign[l,None]*q*sign[None,l]
    rho=float(np.max(np.abs(np.linalg.eigvals(q))))
    result=dict(return_radius=rho,cells={str(k):int((kinds==k).sum()) for k in POLARITY},
                linear_stability=bool(rho<1),directions={})
    if rho>=1:return result,{}
    # A finite positive vector h with Q h < h independently bounds this return.
    h=np.linalg.solve(np.eye(len(l))-q,np.ones(len(l)))
    bound=float(np.max((q@h)/h))
    if np.min(h)<=0 or bound>=1:raise ArithmeticError('uncertified return')
    result['weighted_max']=bound
    basis=['T4c','T5c','T4d','T5d']
    feed=np.column_stack([kinds==k for k in basis]).astype(float)
    # Unit displacement is added at the output of the passive voltage step.
    # This differentiates a continuous family at zero, without selecting an amplitude.
    right=mat@feed/A
    z=spsolve(eye(len(kinds),format='csr')-mat,right)
    result['solve_abs_residual']=float(np.max(abs(z-mat@z-right)))
    output={}
    for n,x in list(zip(basis,z.T))+[('c',z[:,0]+z[:,1]),('d',z[:,2]+z[:,3])]:
        output[n]=x
        row=result['directions'][n]={}
        for target in ('VS','LPi34','LPi43'):
            y=x[kinds==target]
            row[target]=dict(mean=float(y.mean()),negative=int((y<0).sum()),positive=int((y>0).sum()),
                             zero=int((y==0).sum()))
    return result,output


def run():
    root,out=Path('resources'),Path('vertical')
    root.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    key,_,tr=next(traces())
    if key!='on':raise ValueError('reference')
    offset={f:x[0]-REST for f,x in tr.items()}
    a,vision,paths,_=published(root)
    spec,labels,lock=chemistry(a,root)
    units,_=assign(a,root,spec,labels,lock,'no_current')
    top=Topology(a,paths,vision,labels,on_path='relay',relay_offsets_mv=offset,vertical='bilateral')
    circuit=LivePoint(top,units,[])
    kind=np.array([a.kind[int(i)] or '' for i in a.ids])
    rows,gains,info=linearize(circuit,kind)
    arrays=dict(body_ids=a.ids[rows],types=kind[rows])
    result=dict(graph=GRAPH_ID,topology=circuit.identity,chemistry=lock,nodes=len(a.ids),
                pairs=len(a.weights),graded_pairs=top.owned,channels=info,
                variants={},scope='vertical conditional derivative only',biological_acceptance=False)
    # Hold only the selected phasic currents at tonic, preserving every resting shunt.
    for tag,drop in [('joint',()),('no_axon',AXON),('no_cross',RECIPROCAL),
                     ('forward_only',AXON+RECIPROCAL)]:
        m=sum(v for k,v in gains.items() if k not in drop)
        row,signals=analyze(kind[rows],m)
        result['variants'][tag]=row
        print('VERTICAL',tag,row['return_radius'],row.get('weighted_max'),row.get('solve_abs_residual'))
        for k,x in signals.items():
            arrays[tag+'_'+k]=x
            if k in ('c','d'):
                print('RESPONSE',tag,k,row['directions'][k],flush=True)
    np.savez_compressed(out/'vertical.npz',**arrays)
    (out/'vertical.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
