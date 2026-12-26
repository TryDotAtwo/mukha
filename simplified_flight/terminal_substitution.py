"""Counterfactual at a motor input, with the rest of the spike history held fixed."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import numpy as np
from numba import njit

from .thermal_escape_replay import REST,RESET,A,B,C,THRESHOLD,REFRACTORY,DELAY
from .terminal_events import GRAPH_ID,read_archive,conditional,CLOCK,LABELS,fetch,published,assign

PAD=('https://github.com/TryDotAtwo/mukha/releases/download/pad-controls-20261226/pad-controls.zip',
     '228637b04752f70bca7cefdad8a2101a7db22188301e7c421d290ed094a5488e')


def records():
    with read_archive(PAD) as z:
        data=[json.loads(z.read(f'{p}/{p}.json')) for p in ('terminals','amines','transfer')]
    if data[0]['graph']!=GRAPH_ID:raise ValueError('wrong parent')
    return data


def shared(report,amine,transfer):
    # Previous, already viewed screen. Identify the classes by the same rule
    # on both sides, without using the outcome of any substitution.
    candidate={}
    for y,r in transfer.items():
        same=set.intersection(*(set(j[y]['after']) for j in amine['trials'].values()))
        tilted=set(map(int,r['tilt']))
        effective={int(x) for rows in r['crossings'].values() for x in rows}
        candidate[y]={x:report['annotations'][str(x)][0] for x in same&tilted&effective}
    common=set.intersection(*(set(v.values()) for v in candidate.values()))-{None,''}
    return candidate,common


def timing(report,amine,transfer):
    candidate,common=shared(report,amine,transfer)
    table={}
    for y,by_pre in candidate.items():
        table[y]={}
        for x,kind in sorted(by_pre.items()):
            sources={}
            for b,e,n,nt in amine['links'][str(x)]:
                trials={}
                for k,r in amine['trials'].items():
                    trial={}
                    for own,other in (('contingent','yoked'),('yoked','contingent')):
                        events=report['rows'][k+'_'+own]
                        firing=events['events']
                        # Check the actual retained arrival and later post in this arm.
                        pre=[t for u in events['inputs'].values() if u[0]==x and str(u[1])==y and u[3]
                             for t in u[6]]
                        post=firing.get(y,[])
                        pairs=[(t,j) for t in pre for j in post if t<j]
                        ev=set(r[own].get(str(b),[]))
                        unique=sorted(ev-set(r[other].get(str(b),[])))
                        after=[s-j for t,j in pairs for s in unique if j<s]
                        trial[own]=dict(retained=len(pre),pairs=len(pairs),source_spikes=len(ev),
                              unmatched=len(unique),first_pair=min(pairs,default=None),
                              lag_ticks=[min(after),max(after)] if after else None,
                              elapsed_to_last_post=sorted(set(s-max(j for t,j in pairs if j<s)
                                                        for s in unique if any(j<s for t,j in pairs))))
                    trials[k]=trial
                arms=[arm for arm in ('contingent','yoked')
                      if all(v[arm]['lag_ticks'] for v in trials.values())]
                sources[b]=dict(contacts=n,nt=nt,arms=arms,trials=trials)
            ok={k:v['arms'] for k,v in sources.items() if v['arms']}
            print('ORDER',y,x,kind,len(sources),ok,flush=True)
            table[y][x]=dict(kind=kind,sources=sources)
    return dict(earlier_common=sorted(common),by_target=table)


@njit
def motor(n,weights,classes,pa,ta,pb,tb,chosen):
    # Use all incoming trains, including arrivals discarded in either parent.
    # Each trial recomputes release into a fresh inbox in canonical CSR order.
    inbox=np.zeros(n)
    for j in range(len(weights)):
        donor=(classes[j]==chosen)
        ptr=pb if donor else pa
        times=tb if donor else ta
        for i in range(ptr[j],ptr[j+1]):
            t=times[i]+DELAY
            if t<n:inbox[t]+=weights[j]
    v,g,ready=REST,0.,0
    out=[]
    for t in range(n):
        if t<ready:continue
        v=REST+A*(v-REST)+C*g
        if v>THRESHOLD:
            out.append(t)
            v,g,ready=RESET,0.,t+REFRACTORY
        else:g=B*g+inbox[t]
    return out


def compress(edges,row):
    n=row['stop']
    if row['start']!=0:raise ValueError('nonzero start')
    p=[0]
    t=[]
    for b,e,m in edges:
        seq=row['events'].get(str(b),[])
        t.extend(seq)
        p.append(len(t))
    return np.asarray(p,np.int64),np.asarray(t,np.int64)


def swap(report,amine,transfer):
    _,common=shared(report,amine,transfer)
    print('PREVIOUS_COMMON',sorted(common))
    root=Path('resources')
    root.mkdir(exist_ok=True)
    a,_,_,_=published(root)
    fetch(CLOCK,LABELS,root)
    spec,_,labels,lock=conditional(root,a,root)
    groups=defaultdict(dict)
    for name,row in report['rows'].items():
        if not row['start']:
            condition,stim=name.rsplit('_',1)
            groups[condition][stim]=row
    results={}
    for condition,trials in groups.items():
        variant=condition.split('-',1)[1]
        unit,_=assign(a,root,spec,labels,lock,variant)
        n,={row['stop'] for row in trials.values()}
        results[condition]={}
        for y in transfer:
            edges=a.inputs(int(y))
            classes=[a.kind[b] or 'untyped-'+str(b) for b,_,_ in edges]
            names=sorted(set(classes))
            index={k:i for i,k in enumerate(names)}
            w=np.array([m*unit[a.lookup[b]] for b,e,m in edges],np.float64)
            cl=np.array([index[k] for k in classes],np.int64)
            streams={k:compress(edges,row) for k,row in trials.items()}
            actual={k:r['events'].get(y,[]) for k,r in trials.items()}
            for k,z in streams.items():
                got=motor(n,w,cl,*z,*z,-1)
                if got!=actual[k]:raise ArithmeticError(('spikes',condition,y,k,got,actual[k]))
            changes=[]
            for k,row in trials.items():
                if k=='blind':continue
                for donor,other in trials.items():
                    if donor==k:continue
                    # Groups with no change in delivered source history are exact identities.
                    delta={kind for kind,(b,e,m),weight in zip(classes,edges,w,strict=True)
                           if weight and row['events'].get(str(b),[])!=other['events'].get(str(b),[])}
                    responses={}
                    for name in sorted(delta):
                        j=index[name]
                        changed=motor(n,w,cl,*streams[k],*streams[donor],j)
                        alone=motor(n,w,cl,*streams[donor],*streams[k],j)
                        if changed!=actual[k] or alone!=actual[donor] or name in common:
                            responses[name]=[changed,alone]
                    changes.append(dict(stimulus=k,donor=donor,different=sorted(delta),responses=responses))
            print('MOTOR',condition,y,len(names),len(changes),
                  [(r['stimulus'],r['donor'],len(r['different']),len(r['responses'])) for r in changes])
            results[condition][y]=dict(parent=actual,swaps=changes,stop=n,types=len(names))
    for test in ('blind','opposite'):
        for y in transfer:
            for kind in sorted(common):
                total=different=effect=restored=sufficient=both=0
                for arm in results.values():
                    for row in arm[y]['swaps']:
                        if (test=='blind')!=(row['donor']=='blind'):continue
                        p=arm[y]['parent']
                        k,d=row['stimulus'],row['donor']
                        c,i=row['responses'].get(kind,[p[k],p[d]])
                        total+=1
                        effect+=c!=p[k]
                        if p[k]==p[d]:continue
                        different+=1
                        restored+=c==p[d]
                        sufficient+=i==p[k]
                        both+=c==p[d] and i==p[k]
                print('SWAP',test,y,kind,total,different,effect,restored,sufficient,both)
    return dict(earlier_common=sorted(common),trials=results,
                responses=['recipient_with_donor_class','donor_with_recipient_class'])


if __name__=='__main__':
    op=sys.argv[1]
    outcome={'timing':timing,'swap':swap}[op](*records())
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    (out/(op+'.json')).write_text(json.dumps(dict(graph=GRAPH_ID,**outcome),allow_nan=False)+'\n')
