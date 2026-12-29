"""Typed, non-executable session snapshots for the physical pitch bench."""
from dataclasses import fields
import json
from .continuous_photons import Packet,PhotonTick
from pathlib import Path
import numpy as np

from .foreleg_readout import ForelegCheckpoint
from .cockpit import CockpitSnapshot
from .bilateral_tibia import BilateralState
from .embodied import EyeFrame, FlightSnapshot
from .lamina_ort import OrtCheckpoint
from .live_signed_point import PointState,SpatialPointState,RetinalPointState,LocalRetinalPointState,SpatialRetinalPointState
from .resident_pilot import PilotSnapshot, RightKneeInput


TYPES={t.__name__:t for t in (FlightSnapshot,EyeFrame,CockpitSnapshot,BilateralState,PilotSnapshot,ForelegCheckpoint,
                                PointState,SpatialPointState,RetinalPointState,LocalRetinalPointState,SpatialRetinalPointState,Packet,PhotonTick,OrtCheckpoint,RightKneeInput)}
FORMAT='pitch-loop-v1'


def payload(context,state):
    """Store only live state. Exclude past reports and unused queue capacity."""
    arrays={}
    def encode(x):
        if type(x) in TYPES.values():
            return [type(x).__name__,{f.name:encode(getattr(x,f.name)) for f in fields(x)}]
        if isinstance(x,dict): return ['object',{k:encode(v) for k,v in x.items()}]
        if isinstance(x,list): return ['list',[encode(y) for y in x]]
        if (isinstance(x,tuple) and x and isinstance(x[0],dict) and
                x[0].get('version')=='absorbed-photons-gq-v1' and 'reactions_rng' in x[0]):
            # All MT words and positions go into a single numeric array.
            # Preserve insertion order of the molecular histogram. Random
            # ranks in the next event depend on this order.
            mt=[]; records=[]; rows=[]; offsets=[0]
            for cell in x:
                version,words,gauss=cell['reactions_rng']
                if version!=3 or cell['version']!=x[0]['version']:
                    raise ValueError('different molecular state encoding')
                mt.append(words)
                rows.extend((*state,count) for state,count in cell['population'])
                offsets.append(len(rows))
                records.append([{k:v for k,v in cell.items() if k not in ('reactions_rng','population')},gauss])
            return ['molecules',encode((records,np.asarray(mt,np.uint32),
                    np.asarray(offsets,np.int64),np.asarray(rows,np.int64)))]
        if isinstance(x,tuple): return ['tuple',[encode(y) for y in x]]
        if isinstance(x,(np.ndarray,bytes)):
            name='v'+str(len(arrays))
            arrays[name]=x if isinstance(x,np.ndarray) else np.frombuffer(x,np.uint8)
            if arrays[name].dtype.hasobject: raise TypeError('non-numeric snapshot')
            return ['bytes' if isinstance(x,bytes) else 'ndarray',name]
        if isinstance(x,np.generic): x=x.item()
        if x is None or type(x) in (str,int,float,bool): return x
        raise TypeError(type(x).__name__)
    header=json.dumps([FORMAT,context,encode(state)],sort_keys=True,allow_nan=False)
    arrays['metadata']=np.frombuffer(header.encode('utf8'),np.uint8)
    return arrays


def save(path,context,state,*,mapper=None):
    path=Path(path)
    part=path.with_suffix(path.suffix+'.part')
    with part.open('wb') as dest:
        data=payload(context,state)
        if mapper is not None:
            if mapper.identity!=context['vision']: raise ValueError('different visual state at save')
            data['adaptation']=mapper.reference()
        np.savez_compressed(dest,**data)
    part.replace(path)


def read(path,context,*,mapper=None,state_type=FlightSnapshot):
    if state_type not in (FlightSnapshot,PointState) or (mapper is not None and state_type is not FlightSnapshot):
        raise ValueError('unexpected session type')
    def invalid(word): raise ValueError('nonfinite number '+word)
    with np.load(path,allow_pickle=False) as z:
        if len(set(z.files))!=len(z.files): raise ValueError('duplicate snapshot field')
        data=z['metadata']
        if data.ndim!=1 or data.dtype!=np.uint8: raise ValueError('snapshot header')
        version,saved,encoded=json.loads(data.tobytes(),parse_constant=invalid)
        left=set(z.files)-{'metadata'}
        restore_exposure='adaptation' in left and mapper is not None
        expected=context
        if restore_exposure:
            if context['vision']!=mapper.identity: raise ValueError('disconnected vision context')
            expected=dict(context,vision=saved['vision'])
            left.remove('adaptation')
        if version!=FORMAT or saved!=expected: raise ValueError('different pitch session configuration')
        def decode(x):
            if x is None or type(x) in (str,bool,int): return x
            if type(x) is float and np.isfinite(x): return x
            if not isinstance(x,list) or len(x)!=2: raise ValueError('unknown session field')
            kind,value=x
            if kind in ('bytes','ndarray'):
                if value not in left: raise ValueError('duplicate or absent array')
                left.remove(value)
                a=z[value]
                if a.dtype.kind not in 'iufb' or not np.isfinite(a).all():
                    raise ValueError('invalid session data')
                if kind=='bytes':
                    if a.ndim!=1 or a.dtype!=np.uint8: raise ValueError('invalid byte array')
                    return a.tobytes()
                return a
            if kind=='molecules':
                records,mt,offsets,rows=decode(value)
                if (mt.dtype!=np.uint32 or mt.ndim!=2 or len(mt)!=len(records)
                      or rows.dtype!=np.int64 or rows.ndim!=2 or offsets.dtype!=np.int64
                      or offsets.shape!=(len(records)+1,) or offsets[0]!=0
                      or offsets[-1]!=len(rows) or np.any(offsets[1:]<=offsets[:-1])):
                    raise ValueError('invalid molecular array boundaries')
                cells=[]
                for i,(cell,gauss) in enumerate(records):
                    cell['reactions_rng']=(3,tuple(mt[i].tolist()),gauss)
                    cell['population']=[(tuple(row[:-1]),row[-1])
                                 for row in rows[offsets[i]:offsets[i+1]].tolist()]
                    cells.append(cell)
                return tuple(cells)
            if kind=='list': return list(map(decode,value))
            if kind=='tuple': return tuple(map(decode,value))
            if kind=='object': return {k:decode(v) for k,v in value.items()}
            if kind not in TYPES or set(value)!={f.name for f in fields(TYPES[kind])}:
                raise ValueError('unknown or incomplete record')
            return TYPES[kind](**{k:decode(v) for k,v in value.items()})
        state=decode(encoded)
        if left or not isinstance(state,state_type): raise ValueError('unattached state')
        if restore_exposure:
            mapper.restore_reference(z["adaptation"],saved["vision"])
            context["vision"]=mapper.identity
        return state


def compare(left,right):
    """Check the actual arrays, including the unconsumed event frontiers."""
    with np.load(left,allow_pickle=False) as x,np.load(right,allow_pickle=False) as y:
        if set(x.files)!=set(y.files): raise ValueError('different fields')
        for k in x.files:
            u,v=x[k],y[k]
            if u.dtype!=v.dtype or u.shape!=v.shape or u.tobytes()!=v.tobytes():
                loc=(np.flatnonzero(u.ravel().view('u1')!=v.ravel().view('u1'))[:1].tolist()
                     if u.nbytes==v.nbytes else [])
                raise ArithmeticError((k,u.dtype,v.dtype,u.shape,v.shape,'byte',loc))
        return len(x.files)
