"""Light-offset challenge once the point network becomes active.

This checks the same hypotheses at the established flash boundary. It
does not extend the silent-regime proof across a point event.
"""
from collections import Counter
import numpy as np
from .thermal_escape_replay import DELAY,DT_MS
from .pitch_snapshot import read,save,payload
from .live_signed_point import LivePoint,PointState


def at_offset(point,folder,context,ids):
    """Compare actual transmission with the grouped sum of delayed release."""
    state=point.checkpoint()
    route=point.owners[-1][0]
    src,dst,nc,cfg=point.topology.operators[-1]
    before=state.graded[-1]
    delayed=before.history[(state.tick-DELAY)%len(before.history)]
    src_lookup=np.searchsorted(route.source_indices,src)
    # Reduce in a distinct order and apply the common rate last.
    total=np.bincount(dst[::-1],(nc*delayed[src_lookup])[::-1],minlength=len(ids))
    rate=cfg['max_rate_per_contact_ms']
    gain=-np.expm1(-DT_MS/cfg['receptor_tau_ms'])
    ref=before.conductance+gain*(rate*total[route.target_indices]-before.conductance)
    background=route.baseline_conductance_rate_per_ms
    magnitude=float(abs(ref-background).max())
    if np.allclose(ref,background,rtol=1e-10,atol=1e-8):
        raise ArithmeticError('alternative of no graded output is not distinguished')
    path=folder/'offset.npz'
    save(path,context,state)
    replacement=LivePoint(point.topology,point.units,point.monitor)
    replacement.restore(read(path,context,state_type=PointState))
    check=dict(peak_change_per_ms=magnitude,pending=sum(map(len,state.pending)),
               changed_release_buffer=int((before.history!=.5).sum()))
    if not check['changed_release_buffer']:raise ArithmeticError('idle relay at cut')
    return replacement,ref,check


def first_after(point,replacement,reference,info,stim):
    destination=point.owners[-1][0]
    actual=destination.conductance_rate_per_ms
    np.testing.assert_allclose(actual,reference,rtol=1e-10,atol=1e-8)
    info.update(max_error_per_ms=float(abs(actual-reference).max()))
    replacement.advance(replacement.tick,stim,induction=0,observe_nodes=np.empty(0,np.intp))
    x,y=(payload({},z.checkpoint()) for z in (point,replacement))
    if set(x)!=set(y):raise ValueError('incompatible states')
    for k,v in x.items():
        if v.dtype!=y[k].dtype or v.shape!=y[k].shape or v.tobytes()!=y[k].tobytes():
            raise ArithmeticError(('split mismatch',point.tick,k))
    info.update(equal_state_fields=len(x))
    print('OFFSET_TRANSFER',info,flush=True)


def document(a,sub,events,flash,v,lookup,summary,arrays):
    half=events[:,0]>=flash
    firing=Counter(a.kind[int(b)] or '?' for b in events[:,1])
    d=dict(light=int((~half).sum()),dark=int(half.sum()),by_type=dict(firing))
    for k,bs in sub.items():
        m=np.isin(events[:,1],bs)
        summary['groups'][k].update(light_spikes=int((m&~half).sum()),dark_spikes=int((m&half).sum()))
        print('IN_WINDOW',k,int((m&~half).sum()),int((m&half).sum()),flush=True)
        if k in ('Mi1','Tm3'):
            block=v[:,[lookup[b] for b in bs]]
            arrays[k+'_light_high_mv']=block[:flash].max(0)
            arrays[k+'_recovery_low_mv']=block[flash:].min(0)
            arrays[k+'_at_switch_mv']=block[flash-1]
            print('POST_LIGHT',k,summary['groups'][k]['end_light'],
                  summary['groups'][k]['recovery_mean_min'],summary['groups'][k]['recovery_mean_max'],
                  'last',float(block[-1].mean()),flush=True)
    print('POINT_COUNT',d['light'],d['dark'],firing.most_common(len(sub)),flush=True)
    summary['point']=d
