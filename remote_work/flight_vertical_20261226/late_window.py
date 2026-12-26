"""Summarize the retained forward activity over a common late window."""
from io import BytesIO
from zipfile import ZipFile
from pathlib import Path
import json
import sys

import numpy as np


def main(path):
    with ZipFile(path) as z:
        names=sorted({x.split('/')[0] for x in z.namelist() if x.startswith(('follow-','withdraw-'))})
        for name in names:
            s=json.loads(z.read(name+'/session.json'))
            group=s['context']['actuators']
            n=s['prefix_tick']
            end=s['segment']['end']
            # Last interval of the same duration as the entire common prefix.
            if end-n<n:raise ValueError('overlap with the common prefix')
            with np.load(BytesIO(z.read(name+'/trace.npz'))) as q:
                events=q['events']
                late=events[(events[:,0]>=end-n)&(events[:,0]<end)]
                ids=late[:,1]
                print('LATE',name,end-n,end,len(late),len(np.unique(ids)),
                      [int(np.isin(ids,g).sum()) for g in group],
                      [int(np.sum(ids==b)) for b in (11327,11900)],
                      'last',int(events[-1,0]) if len(events) else None)


if __name__=='__main__':main(Path(sys.argv[1]))
