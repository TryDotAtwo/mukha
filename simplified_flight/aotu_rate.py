"""Count bounds for a decimated finite causal exponential observation.

Source conventions: CollieWilson 65d72773121ffe148b56b8ba4f594a7a51c51789,
convolveSpikeRate_input.m ('causal') and preprocess_iinj_acute.m.
This recovers detections under the stated kernel, not ground-truth spikes.
"""
import math
import numpy as np

ACQUISITION_HZ = 20000
STRIDE = 30
TAU = 2500
SUPPORT = 10*TAU
FALL = math.exp(-STRIDE/TAU)
# The author's trapezoidal normalizer includes leading zeros. The
# last kernel sample gets half weight, the age-zero sample full weight.
SHAPE = np.exp(-np.arange(SUPPORT+1,dtype=float)/TAU)
HEIGHT = ACQUISITION_HZ / (SHAPE.sum()-.5*SHAPE[-1])
TAIL = STRIDE*math.exp(-(SUPPORT+1)/TAU)
MIN_NEW = SHAPE[STRIDE-1]


def gamma(n):
    # Standard relative bound for n floating point operations.
    u = np.finfo(float).eps/2
    if not n*u<1:
        raise ValueError('insufficient precision')
    return n*u/(1-n*u)


def recover(rate):
    y = np.asarray(rate)
    if y.ndim!=1 or not len(y) or y.dtype.kind!='f' or not np.isfinite(y).all():
        raise ValueError('one finite stored rate column required')
    precision = np.finfo(y.dtype).eps
    raw = y.astype(float,copy=False)
    # Worst-case absolute allowance, in units of HEIGHT. Both factors
    # bound a naive sum over the entire normalized filter (including
    # leading zeros), the input raster is binary and bounded by one.
    # This is a numerical compatibility check under double arithmetic,
    # not a license to accept a different smoothing kernel.
    size = 2*SUPPORT+1
    sum_error = gamma(2*size)
    scale = (1+sum_error)/(1-sum_error)-1
    rate_error = SHAPE.sum()*(scale+precision+gamma(2*size))
    err = (1+FALL)*rate_error+gamma(4)*SHAPE.sum()
    d = (raw-np.r_[0.,raw[:-1]]*FALL)/HEIGHT
    # m*MIN_NEW - TAIL <= d <= m, 0 <= m <= STRIDE.
    # Do not assign an integer when no such observation is possible.
    low = np.maximum(0,np.ceil(d-err))
    high = np.minimum(STRIDE,np.floor((d+err+TAIL)/MIN_NEW))
    high[0] = min(high[0],1)
    bad = np.flatnonzero(low!=high)
    if bad.size:
        i = int(bad[0])
        return None,dict(compatible=False,unresolved=len(bad),first=i,
                         value=float(d[i]),allowance=float(err))
    counts = low.astype(np.int64)
    if abs(d[0]-counts[0])>err:
        return None,dict(compatible=False,unresolved=1,first=0,
                         value=float(d[0]),allowance=float(err))
    # An expired block can overlap only neighboring coarse bins.
    # Keep the broad allowance for decoding, then verify the departures
    # against the actual number of candidate old detections.
    cumulative = np.r_[0,counts.cumsum()]
    end = np.arange(len(counts))*STRIDE
    first_old = np.maximum(0,(end-SUPPORT-STRIDE+STRIDE-1)//STRIDE)
    past_old = np.maximum(0,(end-SUPPORT-1+STRIDE-1)//STRIDE+1)
    past_old[end<=SUPPORT] = 0
    expired = cumulative[past_old]-cumulative[first_old]
    tighter = counts*MIN_NEW-expired*math.exp(-(SUPPORT+1)/TAU)
    bad = np.flatnonzero(d<tighter-err)
    if len(bad):
        i = int(bad[0])
        return None,dict(compatible=False,unresolved=len(bad),first=i,
                         value=float(d[i]),allowance=float(err))
    return counts,dict(compatible=True,bins=len(counts),detections=int(counts.sum()),
                       max_count=int(counts.max()),allowance=float(err),
                       low_excess=max(0.,float((tighter-d).max())),
                       high_excess=max(0.,float((d-counts).max())))


def spacing_check(counts,period):
    """Earliest admissible assignment per bin, in raw acquisition samples."""
    if period<1 or period!=int(period):
        raise ValueError('integral raw-sample spacing required')
    previous = -int(period)
    for j in np.flatnonzero(counts):
        start = max(0,(int(j)-1)*STRIDE+1)
        end = int(j)*STRIDE
        first = max(start,previous+int(period))
        previous = first+(int(counts[j])-1)*int(period)
        if previous>end:
            return dict(feasible=False,first_bin=int(j),earliest=previous,last=end)
    return dict(feasible=True)
