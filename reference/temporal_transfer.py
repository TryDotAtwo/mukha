"""Transfer test of the published 5-column model. No fitting of electrical data."""
from hashlib import sha1
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError

import numpy as np


REV='2e277fef43139230fafc598c93301bf7b27645dd'
BLOBS={
    "Circuits/ctype.npy": "b1eb38daf643635be6bad24d784429e25a935911",
    "Circuits/multi_colM.npy": "0c54710dd4b12bca94fa8f59e1983801f64791c7",
    "FiveCol_Parameter/no_Ih/best_parameter_no_Ih.npy": "98579c9f2a3d667cb37d475c4ac04541e50e2317",
    "FiveCol_Parameter/with_Ih/best_parameter.npy": "802ff9361e47c93b152ad96ccda197f27d60063a",
    "Models/best_model_Ih_turned_off.npy": "078c9734c1b3666d1097d9e0541654609ac5e733",
    "Models/best_model_no_Ih.npy": "1231f2fca61aef94288fd4698da7732c00b6b23b",
    "Models/best_model_with_Ih.npy": "1ef254089576d4660f64026a4e7541c70d983efb"
}
TYPES=['L1','L2','L3','L4','L5','Mi1','Tm3','Mi4','Mi9','Tm1','Tm2','Tm4','Tm9']
TARGETS=['Mi1','Tm3']
DT=10.
STEPS=200
START,END=50,150
I=np.arange(-5.,0.)
NX=65
CENTER=2
CELLS=5*NX


def array(path):
    url=f'https://raw.githubusercontent.com/axelborst/temporal_filtering/{REV}/SimulationCode/{path}'
    try:
        with urlopen(url) as f:s=f.read()
    except HTTPError as e:
        if e.code<500:raise
        endpoint=f'https://api.github.com/repos/axelborst/temporal_filtering/git/blobs/{BLOBS[path]}'
        with urlopen(Request(endpoint,headers={'Accept':'application/vnd.github.raw+json'})) as f:s=f.read()
    if sha1(b'blob '+str(len(s)).encode()+b'\0'+s).hexdigest()!=BLOBS[path]:
        raise ValueError(path)
    return np.load(BytesIO(s),allow_pickle=False)


def response(matrix,kind,z,block):
    # The author's five-column discretization, driven in parallel for the
    # synthetic display, the zero-current control and one target at a time.
    if z.shape!=(138,) or matrix.shape!=(CELLS,CELLS):raise ValueError('source shape')
    left=np.tile(z[:NX],5)
    right=np.tile(z[NX:2*NX],5)
    ih=np.zeros(NX)
    if not block:ih[8:13]=z[130:135]
    gmax=np.tile(ih,5)
    mid,slope,tm=z[135:]
    exc=.001*np.maximum(matrix,0.)
    inh=.001*np.maximum(-matrix,0.)
    e0=np.full((5,NX),-50.)
    e0[:,8:11]=-20.
    e0=e0.ravel()
    v=np.broadcast_to(e0,(2+len(I)*len(TARGETS),CELLS)).copy()
    u=np.zeros_like(v)
    drive=np.zeros_like(v)
    drive[0,CENTER*NX:CENTER*NX+8]=40.
    indices=[int(np.flatnonzero(kind==label).item()) for label in TYPES]
    ids=np.array(indices)
    patches=[int(np.flatnonzero(kind==label).item())+CENTER*NX for label in TARGETS]
    for j,cell in enumerate(patches):drive[2+j*len(I):2+(j+1)*len(I),cell]=I
    rec=np.empty((len(v),len(patches),STEPS))
    obs=np.empty((len(TYPES),5,STEPS))
    for i in range(STEPS):
        rec[:,:,i]=v[:,patches]
        obs[:,:,i]=v[0].reshape((5,NX))[:,ids].T
        if i==STEPS-1:break
        ss=1/(1+np.exp((mid-v)*slope))
        tau=100.+750./np.cosh(.1*(v-tm))
        u+=DT/tau*(ss-u)
        gh=u*gmax
        release=np.maximum(v+50.,0.)*right
        ge=(release@exc.T)*left
        gi=(release@inh.T)*left
        rhs=ge*10.-gi*70.+e0+gh*50.+(40./DT)*v
        if i>=START:
            rhs[0]+=drive[0]
            if i<END:rhs[2:]+=drive[2:]
        v=rhs/(ge+gi+gh+1.+40./DT)
        if not np.isfinite(v).all():raise ArithmeticError('invalid state')
    obs-=obs[:,:,START-1,None].copy()
    obs[:,:,:START]=0.
    return obs,rec


def check_visual(x,archive,h):
    if archive.shape!=(len(TYPES),9,STEPS):raise ValueError('saved shape')
    # Undo the explicit one-sample left shift. Do not count its terminal copy twice.
    if archive[:,:,:START-1].any() or not np.array_equal(archive[:,:,-1],archive[:,:,-2]):
        raise ValueError('different observation support')
    n=STEPS-START
    xs=x[:,:,START:].reshape(-1,n)
    ys=archive[:,2:7,START-1:-1].reshape(-1,n)
    info={}
    if h is None:
        # Identify the shared observation transform on artificial outputs
        # of the with-Ih model only. No patch or animal observation here.
        padded=np.pad(xs,((0,0),(n-1,0)))
        operator=np.lib.stride_tricks.sliding_window_view(padded,n,axis=1)[:,:,::-1].reshape(-1,n)
        h,_,rank,sv=np.linalg.lstsq(operator,ys.ravel(),rcond=None)
        if rank!=n:raise ArithmeticError(('ambiguous causal kernel',rank,n))
        print('OBSERVER_TAPS',h[:8].tolist(),h[-2:].tolist(),float(h.sum()),flush=True)
        info.update(estimated_from='with_Ih artificial display',rank=int(rank),
                    condition=float(sv.max()/sv.min()))
    def distance(k):
        estimate=np.array([np.convolve(row,k)[:n] for row in xs])
        return float(abs(estimate-ys).max())
    # A causal one-pole filter can use the current or previous sample.
    # Both conventions use the published 10 ms update and 50 ms decay.
    left=np.r_[0.,DT/50.*(1.-DT/50.)**np.arange(n-1)]
    right=DT/50.*(1.-DT/50.)**np.arange(n)
    info.update(common_response_max_mv=distance(h),lagged_euler_max_mv=distance(left),
                current_euler_max_mv=distance(right))
    return info,h


def summarize(rec,j,r):
    ix=slice(2+j*len(I),2+(j+1)*len(I))
    dv=rec[ix,j,START+1:END+1]-rec[1,j,START+1:END+1]
    iv=np.r_[I,0.]
    dy=np.vstack((dv,np.zeros(END-START)))
    secants=np.diff(dy,axis=0)/np.diff(iv)[:,None]
    maximum=float(secants.max())
    slope=float(np.polyfit(I,dv[:,-1],1)[0])
    step=[]
    for x in dv:
        reached=np.flatnonzero(x<=(1-np.exp(-1))*x[-1])
        step.append(float(DT*(reached[0]+1)) if x[-1]<0 and len(reached) else None)
    return dict(baseline_mV=float(rec[1,j,START]),baseline_end_mV=float(rec[1,j,END]),
                slope_GOhm=slope,upper_GOhm=maximum,endpoint_mV=dv[:,-1].tolist(),first_63_ms=step,
                mean_reading_envelope_GOhm=r,
                upper_below_observed_mean_envelope=bool(maximum<r[0]))


def run():
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    kind=array('Circuits/ctype.npy').astype(str)
    matrix=array('Circuits/multi_colM.npy').copy()
    print('BORST_LABELS',kind[8:13],kind.shape,matrix.shape,flush=True)
    row=CENTER*NX+11
    outside=np.arange(CELLS)//NX!=CENTER
    changed=int(np.count_nonzero(matrix[row,outside]))
    matrix[row,outside]=0
    params=array('FiveCol_Parameter/with_Ih/best_parameter.npy')
    fitted_off=array('FiveCol_Parameter/no_Ih/best_parameter_no_Ih.npy')
    curves={}
    visual={}
    h=None
    for name,z,block in [('with_Ih',params,False),('Ih_turned_off',params,True),('no_Ih',fitted_off,True)]:
        a,curves[name]=response(matrix,kind,z,block)
        visual[name],h=check_visual(a,array('Models/best_model_'+name+'.npy'),h)
        print('BORST_CHECK',name,visual[name],flush=True)
    np.savez_compressed(out/'electrical.npz',time_ms=np.arange(STEPS)*DT,negative_pa=I,
                        observer=h,**{k:v[1:] for k,v in curves.items()})
    observed=json.loads(Path('parent/patch-readout/patch.json').read_text())['series']['GOhm']['groups']
    scores={}
    for name,rec in curves.items():
        bytype=scores[name]={}
        for j,kind in enumerate(TARGETS):
            row=bytype[kind]=summarize(rec,j,observed[kind]['reading_envelope'])
            print('BORST_PATCH',name,kind,row,flush=True)
    result=dict(pin=REV,source_blobs=BLOBS,central_L4_intercolumn_inputs_removed=changed,
                visual_control=visual,patch_scores=scores,
                layout='condition, measured cell (Mi1 Tm3), time. Zero then Mi1 then Tm3 negative steps.',
                donor_graph_only=True,malecns=False,biological_acceptance=False)
    (out/'donor.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
