"""Small scalar CPU oracle; not an implementation of the GPU kernels."""
import math

SENTINEL=(1 << 64)-1


def encode(tick,field,index):
    if (any(type(x) is not int for x in (tick,field,index)) or
            not 0<=tick<1 << 23 or not 0<=field<256 or not 0<=index<1 << 32):
        raise ValueError('Invalid mismatch coordinate')
    return (tick << 40) | (field << 32) | index


def decode(value):
    if type(value) is not int or not 0<=value<1 << 63:
        raise ValueError('Invalid mismatch key')
    return (value >> 40,(value >> 32) & 255,value & ((1 << 32)-1))


def first(records):
    answer=SENTINEL
    for tick,field,kind,actual,reference in records:
        if kind not in ('f64','u8','i64') or len(actual)!=len(reference):
            raise ValueError('Invalid comparison schema')
        encode(tick,field,0)
        for i,(a,b) in enumerate(zip(actual,reference)):
            if kind=='f64':
                try:a,b=float(a),float(b)
                except (TypeError,ValueError,OverflowError) as exc:raise ValueError('Invalid float') from exc
                bad=not math.isfinite(a) or not math.isfinite(b) or abs(a-b)>1e-8+1e-10*abs(b)
            else:
                low,high=(0,255) if kind=='u8' else (-(1 << 63),(1 << 63)-1)
                if any(type(x) is not int or not low<=x<=high for x in (a,b)):
                    raise ValueError('Invalid exact element')
                bad=a!=b
            if bad:answer=min(answer,encode(tick,field,i))
    return None if answer==SENTINEL else decode(answer)
