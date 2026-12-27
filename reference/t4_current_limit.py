"""Absolute bounds for the old isolated T4 model from official source tables."""
from pathlib import Path
from collections import Counter
import json
import numpy as np
from .groschner_tables import fetch,IV

PINS={
    "4": "cddcea17bf03bbd04bee8ad3955464dcdb65a8d6fae89e5acb66fe064e904dda",
    "5": "dd41cd3d9a0895c68c8e528a21ee9cde8d4898d34ab7dded842f7641b9997cf3",
    "6": "5c42d899dc8e6bcde86c6f38919cf571a712171a8d32c50d5059921108c483fe",
    "15": "38054f6a8609dd85eaa9bc6ec1b2c8154b6272e5727eb39cb18a45fd58cc31b7"
}


def get(i):
    book,h=fetch(i,PINS[str(i)])
    if i==4 and h!=IV:raise ValueError('different Fig. 2')
    return book


def grid(t):
    if not np.isfinite(t).all() or np.any(np.diff(t)<=0):raise ValueError('invalid times')
    return [len(t),float(t[0]),float(t[-1]),float(np.diff(t).min()),float(np.diff(t).max())]


def rows(tab,skip):
    it=iter(tab.values)
    headers=[next(it) for _ in range(skip)]
    return headers,np.asarray(list(it),float)


def main():
    book=get(4)
    header,z=rows(book['Fig. 2h'],2)
    if header[0][0]!='Input resistance (GΩ)' or header[1][:2]!=('T4 > GFP','T4 > GluClα RNAi'):
        raise ValueError('units or genotypes')
    out=dict(sources=PINS,conditions={},dark={},pairs={},inputs={},biological_acceptance=False)
    kinds=('GFP','RNAi')
    for i,name in enumerate(kinds):
        r=z[np.isfinite(z[:,i]),i]
        if r.min()<=0:raise ValueError('invalid resistance')
        row=out['dark'][name]=dict(n=len(r),R_mean_GOhm=float(r.mean()),
            R_sem_GOhm=float(r.std(ddof=1)/np.sqrt(len(r))),G_mean_nS=float(np.mean(1/r)))
        print('DARK_T4',name,row)
    ctrl,block=(out['dark'][x] for x in kinds)
    leak=block['G_mean_nS']
    cap=1/leak
    conservative=block['R_mean_GOhm']
    out.update(fixed_ceiling_GOhm=cap,arithmetic_ceiling_GOhm=conservative)
    print('CEILING',cap,conservative)
    book=get(6)
    ha,a=rows(book['Fig. 4a'],3)
    hb,b=rows(book['Fig. 4b'],3)
    print('HEAD4',list(ha[2])[:11],list(hb[2])[:6],grid(b[:,0]),flush=True)
    if not np.array_equal(a[:,0],b[:,0]):raise ValueError('check timing across panels')
    names=['On PD','On ND','Off PD','Off ND']
    for i,name in enumerate(names):
        for j,cell in enumerate(kinds):
            ib=1+5*i+2*j
            ia=6+10*i+2*j
            if (hb[0][1+5*i]!=name or hb[2][ib]!='Rin (GΩ)' or hb[2][ib+1]!='Vm (mV)'
                or ha[0][6+10*i]!=name+', input resistance' or ha[1][ia]!=hb[1][ib]
                or hb[1][ib]!=header[1][j]):raise ValueError(('mismatched series',name,cell))
            t,r,v=b[:,0],b[:,ib],b[:,ib+1]
            if not np.isfinite([r,v]).all() or r.min()<=0:raise ValueError('invalid mean')
            k=int(r.argmax())
            kv=int(v.argmax())
            delta=float(abs(r-a[:,ia]).max())
            item=out['conditions'][name+' '+cell]=dict(first_GOhm=float(r[0]),
                peak_GOhm=float(r[k]),peak_s=float(t[k]),voltage_peak_s=float(t[kv]),
                peak_over_first=float(r[k]/r[0]),panel_max_error_GOhm=delta,
                effective_G_upper_nS=float(1/r[k]),minimum_drop_from_first_nS=float(1/r[0]-1/r[k]),
                leak_excess_nS=float(leak-1/r[k]),above_ceiling=bool(r[k]>cap),
                above_arithmetic_ceiling=bool(r[k]>conservative))
            if delta==0.:
                item.update(companion_at_peak=float(a[k,ia+1]),companion_label=ha[2][ia+1])
            print('T4_MAX',name,cell,r[0],r[k],t[k],t[kv],delta,a[k,ia+1],r[k]>cap,r[k]>conservative)
    # Store generated quantities only, without copying author time courses.
    out['on_pd_gfp_fixed_conductance_upper_nS']=float(1/np.max(b[:,1]))
    principal=out['conditions']['On PD GFP']
    out['time_grid_s']=grid(b[:,0])
    out['fixed_scale_fails_for_reported_mean']=principal['above_ceiling']
    out['minimum_fraction_of_fixed_background_to_release']=max(0.,1-cap/principal['peak_GOhm'])
    print('T4_VERDICT',out['fixed_scale_fails_for_reported_mean'],out['minimum_fraction_of_fixed_background_to_release'])
    same=get(15)
    for title in same.sheetnames:
        ht,x=rows(same[title],2)
        di=x[:,3]-x[:,1]
        if (di==0).any():raise ValueError('unmatched currents')
        y=(x[:,4]-x[:,2])/di
        diff=np.abs(y-x[:,5])
        out['pairs'][title]=dict(grid=grid(x[:,0]),current_step_pA=np.unique(di).tolist(),
            unsmoothed_max_difference_GOhm=float(diff.max()),unsmoothed_mean_difference_GOhm=float(diff.mean()))
        print('T4_PAIR',title,di.min(),di.max(),diff.max(),diff.mean())
    # No use of fitted conductances. Only the raw input columns in 3a.
    book=get(5)
    for title in book.sheetnames:
        if not title.startswith('Fig. 3a,'):continue
        ht,x=rows(book[title],1)
        # These workbooks have empty layout columns. Never discard an
        # unnamed numerical trace or guess a label from an adjacent column.
        ix=[i for i,s in enumerate(ht[0]) if i and s is not None]
        skipped=sorted(set(range(1,x.shape[1]))-set(ix))
        if skipped and not np.isnan(x[:,skipped]).all():
            raise ValueError(('numerical values without source label',skipped))
        lab=[ht[0][i] for i in ix]
        x=x[:,[0]+ix]
        groups=[s.split('-')[0] for s in lab]
        item=out['inputs'][title]=dict(time=grid(x[:,0]),groups={},listed=len(lab))
        print('T4_FIELDS',title,item['time'],Counter(groups))
        for name in sorted(set(groups)):
            v=x[:,1:][:,np.array(groups)==name]
            item['groups'][name]=dict(columns=v.shape[1],min=float(np.nanmin(v)),max=float(np.nanmax(v)),
                                      missing=int(np.isnan(v).sum()),mean_first=float(np.nanmean(v[0])))
        print('T4_RANGE',title,item['groups'])
    folder=Path('vertical')
    folder.mkdir(exist_ok=True)
    (folder/'limit.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
