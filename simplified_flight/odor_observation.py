"""Observation-space test of the delayed odor contrast in eLife 79107 Figure 3."""
from math import isfinite,sqrt
from statistics import fmean,variance
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.request import urlopen

import openpyxl


URL='https://cdn.elifesciences.org/articles/79107/elife-79107-fig3-data1-v2.xlsx'


def fetch():
    with urlopen(URL,timeout=90) as r:
        b=r.read()
    return openpyxl.load_workbook(BytesIO(b),data_only=True,read_only=True),sha256(b).hexdigest()


SOURCE_SHA='2651df56e1042b435cf6b403dd94ac01ed27237ea0b1e782cc96f0ffa5abc31a'


def summary(back,forward):
    return dict(n=[len(back),len(forward)],mean=[fmean(x) for x in (back,forward)],
        difference=fmean(back)-fmean(forward),
        sem_difference_if_independent=sqrt(sum(variance(x)/len(x) for x in (back,forward))),
        sample_superiority=sum((a>b)+0.5*(a==b) for a in back for b in forward)/(len(back)*len(forward)),
        ranges=[[min(x),max(x)] for x in (back,forward)])


def contrast(s1,other):
    if any(len(u)!=len(v) for u,v in zip(s1,other,strict=True)):
        raise ValueError('different marginal sizes')
    # With the same flies but missing order the extrema over all
    # permutations of the paired covariance follow by rearrangement.
    def se(reverse):
        return sqrt(sum(variance([x-y for x,y in zip(sorted(a),sorted(b,reverse=reverse),strict=True)])/len(a)
                        for a,b in zip(s1,other,strict=True)))
    return dict(difference=summary(*s1)['difference']-summary(*other)['difference'],
                se_range_if_same_flies=[se(False),se(True)])


def run():
    book,digest=fetch()
    if digest!=SOURCE_SHA:
        raise ValueError('different worksheet, inspect layout before interpreting')
    out=dict(source=URL,sha256=digest,history='no preconditioning, MCH, post at 5 min',
             order=['backwards','forward'],units='worksheet values as stored',
             fly_ids=False,groups={})
    for ws in book:
        data=list(ws.values)
        signals={}
        for i in range(0,len(data[0]),2):
            name=data[0][i]
            if data[1][i:i+2]!=('Backwards','Forward') or name in signals:
                raise ValueError('ambiguous comparison')
            trials=[[row[k] for row in data[2:] if type(row[k]) in (int,float)] for k in (i,i+1)]
            if any(len(xs)<2 or not all(map(isfinite,xs)) for xs in trials):
                raise ValueError('invalid observations')
            signals[name]=trials
        out['groups'][ws.title]=dict(odor={n:summary(*v) for n,v in signals.items()},
           selectivity={n:contrast(signals['MCH'],v) for n,v in signals.items() if n!='MCH'})
    Path('odor-response.json').write_text(json.dumps(out,allow_nan=False,indent=2))
    print('ODOR_RESPONSE',json.dumps(out,allow_nan=False),flush=True)


if __name__=='__main__':
    run()
