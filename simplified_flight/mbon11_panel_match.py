"""Map the peak columns to labels in the published panel.

The primary contrast still uses literal source-workbook headers. This
separate check retains the fly pair and uses no information about the
expected effect, significance, or the order of the rows.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import pymupdf as fitz

from mbon11_observations import workbook, conditioning, number


PDF = 'https://pmc-oa-opendata.s3.amazonaws.com/PMC13870268.1/PMC13870268.1.pdf'
PIN = 'eff815149cf7ab1440ecf59b5b55cb323f40170798500a5c7629859c7a90e5d6'
# Path IDs in the pinned PDF. The labels are read left-to-right, and
# the end ticks are identified by the axis values printed beside them.
PANELS = {'1g': ((497,501,20),531, (569,579,588), ('OCT','MCH')),
          '1h': ((594,598,80),628, (671,680,694), ('MCH','OCT'))}


def feasible(cost, limit):
    owner = {}
    def add(i, visited):
        for j,d in enumerate(cost[i]):
            if d>limit or j in visited:
                continue
            visited.add(j)
            if j not in owner or add(owner[j],visited):
                owner[j]=i
                return True
        return False
    return all(add(i,set()) for i in range(len(cost)))


def smallest_radius(published, from_table):
    # A single row must explain BOTH endpoints. Bijection by augmenting paths.
    if not published or len(from_table)!=len(published):
        raise ValueError('different fly counts')
    errors=[[max(abs(x-a),abs(y-b)) for a,b in published] for x,y in from_table]
    candidates=sorted(set(v for row in errors for v in row))
    lo,hi=-1,len(candidates)-1
    while hi-lo>1:
        mid=(hi+lo)//2
        if feasible(errors,candidates[mid]):
            hi=mid
        else:
            lo=mid
    return candidates[hi]


def match(page,book):
    ds=page.get_drawings()
    results={}
    selected={}
    for name,((zero,top,maximum),dot,lines,printed) in PANELS.items():
        origin=ds[zero]['rect'].y0
        scale=(origin-ds[top]['rect'].y0)/maximum
        radius=ds[dot]['rect'].height/2.
        rows=list(book[name].values)
        for group,col,start,end in (('Control',1,*lines[:2]),('KC>rab3KD',3,*lines[1:])):
            pairs=[]
            for d in ds[start:end]:
                (kind,a,b),=d['items']
                if kind!='l' or a.x==b.x:
                    raise ValueError('expected pairing line')
                l,r=sorted((a,b),key=lambda p:p.x)
                pairs.append((l.y,r.y))
            midpoint=(l.x+r.x)/2
            # Terms in the workbook are mapped to page ordinates, never the converse.
            coords=[tuple(origin-float(number(z))*scale for z in row[col:col+2])
                    for row in rows[3:] if any(z is not None for z in row[col:col+2])]
            as_is=smallest_radius(pairs,coords)
            swapped=smallest_radius(pairs,[(b,a) for a,b in coords])
            choices=[p for p,error in ((printed,as_is),(printed[::-1],swapped)) if error<=radius]
            chosen=choices[0] if len(choices)==1 else None
            selected[name,group]=chosen
            results[name+'/'+group]=dict(printed_left_right=printed,
                workbook_labels=rows[2][col:col+2],n_pairs=len(pairs),
                page_dot_radius_pt=radius,page_x_midpoint_pt=midpoint,
                minimum_required_pt=dict(table_order=as_is,reverse_table_order=swapped),
                columns_compatible_with_printed_panel=chosen)
    return results,selected


def read(folder):
    if folder is None:
        with urlopen(PDF) as stream:
            pdf=stream.read()
    else:
        pdf=(Path(folder)/'PMC13870268.1.pdf').read_bytes()
    if sha256(pdf).hexdigest()!=PIN:
        raise ValueError('unrecognised paper')
    book=workbook('conditioning', folder)
    try:
        with fitz.open(stream=pdf, filetype='pdf') as doc:
            results,choice=match(doc[2],book)
        alt=None
        if all(choice.values()):
            from types import SimpleNamespace
            sheets={}
            for name in ('1g','1h','S2a','S2b'):
                rows=[list(r) for r in book[name].values]
                if name in PANELS:
                    for group,col in (('Control',1),('KC>rab3KD',3)):
                        rows[2][col:col+2]=choice[name,group]
                sheets[name]=SimpleNamespace(values=rows)
            alt=conditioning(sheets)['trained_minus_mock']
        return dict(source_pdf_sha256=PIN, page=3, panels=results,
                    figure_order_sensitivity_only=alt, true_protocol_labels_resolved=False)
    finally:
        book.close()


if __name__=='__main__':
    print(json.dumps(read(*sys.argv[1:]),indent=2,allow_nan=False))
