"""Localize the difference from the author's saved 13 by 9 visual outputs."""
from io import BytesIO
from hashlib import sha1
import json
from pathlib import Path
from urllib.request import urlopen
from xml.etree.ElementTree import fromstring
from zipfile import ZipFile
import numpy as np

from .temporal_transfer import (REV,BLOBS,CENTER,NX,TYPES,TARGETS,DT,STEPS,START,END,I,array,response)


def scalar(matrix,kind,z,block,patch=None,amplitude=0.):
    # A single trajectory, vector-vector update and matrix-vector product
    # following the order in SimulationCode/FiveCol_MedSim_Python.py.
    ids=np.array([np.flatnonzero(kind==k).item() for k in TYPES])
    leak=np.full(325,-50.)
    entries=[k*NX+i for k in range(5) for i in range(8,11)]
    leak[entries]=-20.
    a=.001*matrix*(matrix>0)
    b=.001*matrix*(matrix<0)*(-1)
    ins=np.tile(z[:65],5)
    outs=np.tile(z[65:130],5)
    h=np.zeros(65)
    h[8:13]=z[130:135]
    hm=np.tile(h,5)
    table=np.empty((325,STEPS))
    table[:,0]=leak
    u=np.zeros(325)
    drive=np.zeros((325,STEPS))
    if patch is None:drive[130:138,START:]=40.
    else:drive[130+ids[TYPES.index(patch)],START:END]=amplitude
    for t in range(1,STEPS):
        old=table[:,t-1]
        ss=1./(1.+np.exp((z[135]-old)*z[136]))
        distance=.1*(old-z[137])
        tau=1.5/(np.exp(-distance)+np.exp(distance))*1000.+100.
        u=DT/tau*(ss-u)+u
        ih=u*hm*float(not block)
        released=(old+50.)*((old+50.)>0)*outs
        ge=np.dot(a,released)*ins
        gi=np.dot(b,released)*ins
        num=ge*10.+gi*(-70.)+leak+50.*ih+4.*old+drive[:,t-1]
        table[:,t]=num/(ge+gi+ih+1.+4.)
    target=table[130+ids[[TYPES.index(k) for k in TARGETS]]]
    out=table[ids[:,None]+NX*np.arange(5)]
    out=out-out[:,:,START-1,None]
    out[:,:,:START]=0
    return out,target


def observer(x,y):
    # The author's final shift gives y[t-1] for the filtered x[t].
    # Ignore the copied final sample only.
    xs=x[:,:,START:].reshape(-1,STEPS-START)
    ys=y[:,2:7,START-1:-1].reshape(xs.shape)
    if np.any(y[:,:,:START-1]):raise ValueError('unexplained early response in released model')
    pivot=int(abs(xs).max(axis=1).argmax())
    p,q=xs[pivot],ys[pivot]
    lower=0.
    address=None
    for j,(a,b) in enumerate(zip(xs,ys,strict=True)):
        d=np.convolve(p,b)[:len(a)]-np.convolve(q,a)[:len(a)]
        s=np.cumsum(abs(p)+abs(a))
        e=np.divide(abs(d),s,where=s>0,out=np.zeros_like(s))
        if e.max()>lower:
            lower=float(e.max())
            address=[pivot,j,int(e.argmax())]
    raw=np.zeros(xs.shape[0])
    model=[]
    for sample in xs.T:
        raw=raw+DT/50.*(sample-raw)
        model.append(raw)
    errors=np.array(model).T-ys
    return dict(common_filter_error_lower_mv=lower,witness=address,
                first_innovation_max_mv=float(abs(errors[:,0]).max()),
                first_post_max_mv=float(abs(errors[:,1]).max()),
                euler_trace_max_mv=float(abs(errors).max()),
                euler_argmax=list(map(int,np.unravel_index(abs(errors).argmax(),errors.shape))))


def run():
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    uri=f'https://raw.githubusercontent.com/axelborst/temporal_filtering/{REV}/README.docx'
    with urlopen(uri) as f:payload=f.read()
    if sha1(b'blob '+str(len(payload)).encode()+b'\0'+payload).hexdigest()!='d9e54d93def1bfb2dcfdc54f06c0ad4f8f55dfc6':
        raise ValueError('readme bytes')
    text=fromstring(ZipFile(BytesIO(payload)).read('word/document.xml'))
    for p in text.findall('.//{*}p'):
        line=''.join(x.text or '' for x in p.findall('.//{*}t'))
        if any(k in line.lower() for k in ('best_', 'blindschleiche','parameter file','numpy')):
            print('SOURCE_NOTE',line[:350],flush=True)
    BLOBS['Circuits/mc_cell_index.npy']='aeb2a38dde1e5c5059ca9fa785affdae65ba7dc5'
    idx=array('Circuits/mc_cell_index.npy')
    kind=array('Circuits/ctype.npy').astype(str)
    matrix=array('Circuits/multi_colM.npy').copy()
    ids=np.array([np.flatnonzero(kind==k).item() for k in TYPES])
    index_same=np.array_equal(idx.ravel(),(ids[None,:]+NX*np.arange(5)[:,None]).ravel())
    print('INDEX_SAME',index_same,ids,idx.shape,flush=True)
    matrix[141,:130]=0
    matrix[141,195:]=0
    with_h=array('FiveCol_Parameter/with_Ih/best_parameter.npy')
    no_h=array('FiveCol_Parameter/no_Ih/best_parameter_no_Ih.npy')
    details={}
    for name,z,block in [('with_Ih',with_h,False),('Ih_turned_off',with_h,True),('no_Ih',no_h,False)]:
        visual,rec=response(matrix,kind,z,block)
        x,_=scalar(matrix,kind,z,block)
        saved=array('Models/best_model_'+name+'.npy')
        row=observer(x,saved)
        row['delta_batch_mv']=float(abs(visual-x).max())
        row['max_h_parameter']=float(abs(z[130:135]).max())
        mismatch=0.
        for j,k in enumerate(TARGETS):
            for i,amp in enumerate(I):
                _,v=scalar(matrix,kind,z,block,k,amp)
                mismatch=max(mismatch,float(abs(v-rec[2+j*len(I)+i]).max()))
        row['delta_current_order_mv']=mismatch
        details[name]=row
        print('FILTER',name,row,flush=True)
    (out/'filter.json').write_text(json.dumps(dict(rev=REV,indices_equal=index_same,cases=details),
                                      indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
