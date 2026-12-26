"""Extend the same incident light to T5d / LPi34 convergence on VS cells."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .active_visual_transfer import (published,conditional,GRAPH_ID,layouts,profile,
                                     deliveries,trial,events,ARMS,DT_MS)
from .t5_vs_opponency import (ACH_MAX_RATE_PER_CONTACT_MS,GLUCL_MAX_RATE_PER_CONTACT_MS,
                             ACH_REVERSAL_MV,GLUCL_REVERSAL_MV)


def paths_to_vs(a):
    # Include every exact VS annotation. Use the historical vertical OFF
    # pathway classes, without searching for the largest pitch responses.
    vs=sorted(b for b,k in a.kind.items() if k=='VS')
    def connections(target,kind):
        return [(x,y,n) for y in target for x,e,n in a.inputs(y) if a.kind[x]==kind]
    indirect=connections(vs,'LPi34')
    lpi=sorted({x for x,y,n in indirect})
    direct=connections(vs,'T5d')
    to_lpi=connections(lpi,'T5c')
    extension=[('T5d_VS',direct,ACH_REVERSAL_MV),
               ('T5c_LPi34',to_lpi,ACH_REVERSAL_MV),
               ('LPi34_VS',indirect,GLUCL_REVERSAL_MV)]
    rates={k:GLUCL_MAX_RATE_PER_CONTACT_MS if k=='LPi34_VS' else ACH_MAX_RATE_PER_CONTACT_MS
           for k,_,_ in extension}
    # The recorded DN currents are observed separately. No gap connection
    # or current source is inferred from chemical contact counts.
    dn=sorted(b for b,k in a.kind.items() if k=='DNp22')
    return vs,lpi,dn,extension,rates


def run(root,folder,out,arm):
    a,vision,paths,_=published(root)
    spec,_,labels,lock=conditional(folder,a,root)
    d=json.loads((folder/'withdrawal.json').read_text())
    r=json.loads((folder/'rays.json').read_text())
    if d['graph']!=GRAPH_ID or d['chemistry']!=lock or r['graph']!=GRAPH_ID or d['dt_s']!=DT_MS/1000:
        raise ValueError('incompatible histories')
    hold=r['held_ticks']
    with np.load(folder/'mcns.npz') as z:
        retina=z['retina']
        if not np.array_equal(retina,vision.body_ids):
            raise ValueError('photoreceptor order')
        stimuli={k:z[k+'_drive'] for k in ARMS}
    if np.any(stimuli['zero']):
        raise ValueError('neutral baseline')
    change=np.logical_or.reduce([(v!=0).any(1) for v in stimuli.values()])
    fork=int(np.flatnonzero(change)[0])
    begin,end=d['start'],d['end']
    if (len(change)-fork)*hold<end-begin:
        raise ValueError('short movie')
    vs,lpi,dn,extension,rates=paths_to_vs(a)
    monitor=vs+dn+lpi
    ids,pos,active,operators,sub,excluded=layouts(a,paths,retina,extend=extension,monitor=monitor)
    watch=np.array([pos[b] for b in monitor])
    routes={k:dict(pairs=len(p),contacts=sum(n for x,y,n in p),
                   from_upstream=len({x for x,y,n in p}&{y for x,y,n in paths['tm_to_t5']}))
            for k,p,rev in extension}
    info=dict(graph=GRAPH_ID,arm=arm,vs=vs,dn=dn,lpi=lpi,
              monitored={b:[a.kind[b],a.side[b],a.instance[b]] for b in monitor},
              rates=rates,additional=routes,replaced=int(excluded.sum()),start=begin,end=end,
              hold=hold,first_exposure=fork,sensitivity={})
    print('VS_INPUT',arm,vs,len(lpi),dn,routes,flush=True)
    out.mkdir(exist_ok=True)
    arrays=dict(body=np.array(monitor))
    with np.load(folder/'withdrawal.npz') as f:
        for variant in spec['variants']:
            source=events(f,variant,arm)
            ref,arrival,removed=deliveries(a,(sub,excluded),profile(spec,labels,variant),source,end,ids,pos)
            rows={}
            for k in ARMS:
                history=np.empty((end,len(watch)),np.float64)
                row,peaks,final,groups=trial(ids,active,operators,ref,arrival,stimuli[k][fork:],
                                         hold,begin,rates=rates,history=(watch,history))
                v=history[:row['last_checked']+1]
                arrays[variant+'_'+k]=v
                if k=='zero':
                    baseline=v
                n=min(len(baseline),len(v))
                for cls,p,q in [('VS',0,len(vs)),('DNp22',len(vs),len(vs)+len(dn)),
                                ('LPi34',len(vs)+len(dn),len(watch))]:
                    if q<=p:
                        continue
                    z=v[:n,p:q]
                    diff=z-baseline[:n,p:q]
                    row[cls]=dict(max_prepare=float(z.max()),min_change=float(diff.min()),
                                  max_change=float(diff.max()),nonzero=int(np.any(diff!=0,axis=0).sum()))
                rows[k]=row
                print('VS_OUTPUT',variant,arm,k,row['last_checked'],row['first_difference'][:3],
                      row.get('VS'),row.get('DNp22'),row.get('LPi34'),flush=True)
            info['sensitivity'][variant]=dict(removed_active=removed,trials=rows)
            del arrival
    (out/(arm+'.json')).write_text(json.dumps(info,allow_nan=False,indent=2)+'\n')
    np.savez_compressed(out/(arm+'.npz'),**arrays)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:
        run(Path(tmp),Path('recorded'),Path('vertical'),os.environ['BACKGROUND'])
