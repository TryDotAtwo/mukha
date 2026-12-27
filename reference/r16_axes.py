"""Which numerical time grids occur in Figure 1? No image or recording export."""
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
import json
import math
import pymupdf as fitz

from .r16_input import source


def run():
    prev=json.loads(Path('audit/availability.json').read_text())
    print('COLUMN_A',[(k,v['nonempty']['1']) for k,v in prev['sheets'].items()],flush=True)
    url,blob=source([prev['page_source']])
    if blob is None or sha256(blob).hexdigest()!=prev['pdf']:raise ValueError('page changed')
    doc=fitz.open(stream=blob,filetype='pdf')
    page=doc[[r['page'] for r in prev['candidates'] if r['figure1']].pop()-1]
    words=page.get_text('words')
    print('UNITS',[(round(x),round(y),t) for x,y,_,_,t,*_ in words
            if any(q in t.lower() for q in ('hz','ms','bg','mv','light','stim','contrast','photons'))],flush=True)
    rows=[]
    for j,p in enumerate(page.get_drawings()):
        seg=p['items']
        if not seg or any(k[0]!='l' for k in seg):continue
        x0,y0,x1,y1=p['rect']
        if not (x1>x0 and y1>y0):continue
        xx=[s[1].x for s in seg]+[seg[-1][2].x]
        adjacent=all(s[2]==t[1] for s,t in zip(seg,seg[1:]))
        if not adjacent or not all(a<=b for a,b in zip(xx,xx[1:])):continue
        row=dict(index=j,box=[float(x0),float(y0),float(x1),float(y1)],points=len(xx),
                 n_distinct_x=len(set(xx)),color=p['color'],width=p['width'],
                 max_spacing=max(y-x for x,y in zip(xx,xx[1:])),
                 min_spacing=min(y-x for x,y in zip(xx,xx[1:])))
        rows.append(row)
    sizes=Counter(r['points'] for r in rows)
    print('PATH_SIZES',len(rows),sizes.most_common(14),max(sizes,default=0),flush=True)
    # Group exact start/end coordinates. Multiple paths may be individual trials.
    groups=defaultdict(list)
    for r in rows:groups[r['box'][0],r['box'][2]].append(r)
    print('PATH_EXTENTS',sorted([(len(v),round(x,2),round(y,2),min(q['points'] for q in v),
           max(q['points'] for q in v)) for (x,y),v in groups.items()],reverse=True)[:15],flush=True)
    wide=sorted(rows,key=lambda r:r['box'][2]-r['box'][0],reverse=True)
    for r in sorted(wide,key=lambda r:r['n_distinct_x'],reverse=True)[:3]:
        print('PATH_SAMPLE',r,flush=True)
    # Every location of a visible label is retained as metadata for axis identification.
    summary=dict(sha=prev['pdf'],page=page.number+1,paths=rows,
                 units=[(x,y,t) for x,y,_,_,t,*_ in words if t.lower() in ('hz','ms','mv')])
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    (out/'path_summary.json').write_text(json.dumps(summary,allow_nan=False)+'\n')


if __name__=='__main__':run()
