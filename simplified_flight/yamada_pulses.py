"""Recover Fig. 2C means and SEMs from the original vector graphics."""
from hashlib import file_digest
import itertools
import json
from pathlib import Path
import sys

DOI='https://doi.org/10.1113/JP285745'
SOURCE='https://pmc-oa-opendata.s3.amazonaws.com/PMC10557778.2/PMC10557778.2.pdf'
DIGEST='7f4f63e2a17e8433e238bc24eabdae68e6a801bdd8b3fe0cbd3377483566a021'


def read(path):
    import pymupdf
    with path.open('rb') as fp:
        if file_digest(fp,'sha256').hexdigest()!=DIGEST:
            raise ValueError('vector positions apply to the indicated preprint only')
    with pymupdf.open(path) as pdf:
        d=pdf[41].get_drawings()
    axis=d[4]
    z,high=axis['rect'].y1,axis['rect'].y0
    axis_r=axis['width']/2
    def value(start,circle,j):
        bottom,top=d[start+2*j],d[start+2*j+36]
        symbol,border=d[circle+2*j],d[circle+2*j+1]
        # Three pre-induction markers, then one for each minute 3..17.
        # Circles use a filled disk and a hollow ring. The mean and SEM
        # have independent geometry. No fitting to the reported means.
        if (len(symbol['items'])!=4 or len(border['items'])!=8 or
                any(x['items'][0][0]!='c' for x in (symbol,border)) or
                any(len(x['items'])!=1 or x['rect'].height or
                    x['items'][0][0]!='l' for x in (bottom,top))):
            raise ValueError(('panel layout',circle,j))
        r=symbol['rect']
        y=(r.y0+r.y1)/2
        x=(r.x0+r.x1)/2
        radius=(border['rect'].height-r.height)/2
        if radius<=0 or not all(u['rect'].x0<x<u['rect'].x1 for u in (bottom,top)):
            raise ValueError(('unmatched caps',j))
        y1,y2=bottom['rect'].y0,top['rect'].y0
        if y2>y1 or abs((y1+y2)/2-y)>radius:
            raise ValueError(('off-centre error bar',j))
        def edges(t,half):
            return (t-half,t+half)
        values=[]
        for a,b,v in itertools.product(edges(z,axis_r),edges(high,axis_r),edges(y,radius)):
            values.append(3*(a-v)/(a-b))
        max_sem=3*(y1-y2+(bottom['width']+top['width'])/2)/(2*(z-high-2*axis_r))
        return dict(mean=3*(z-y)/(z-high),sem=3*(y1-y2)/(2*(z-high)),
                    mean_low=min(values),mean_high=max(values),sem_high=max_sem)
    rows={}
    for j in range(18):
        t=j if j>=3 else j-4
        rows[t]=dict(first=value(8,190,j),ppr=value(81,152,j))
    # Independent scale check. Verify the displayed 3-4 min means
    # against the two one-decimal percentage changes in the text.
    first=100*(1-(rows[3]['first']['mean']+rows[4]['first']['mean'])/2)
    ppr=100*((rows[3]['ppr']['mean']+rows[4]['ppr']['mean'])/2-1)
    if (round(first,1),round(ppr,1))!=(54.7,91.4):
        raise ValueError(('summary mismatch',first,ppr))
    return dict(source=SOURCE,sha256=DIGEST,peer_reviewed=DOI,panel='2C',parser=pymupdf.VersionBind,
                cells=6,plotted_mean_sem=rows,first_loss_pct=first,ppr_rise_pct=ppr,
                range='half axis strokes, mean outline and SEM cap widths',individual_traces=False)


if __name__=='__main__':
    pdf,out=map(Path,sys.argv[1:])
    panel=read(pdf)
    out.write_text(json.dumps(panel,indent=2,allow_nan=False)+'\n')
    print(panel['first_loss_pct'],panel['ppr_rise_pct'])
    print(panel['plotted_mean_sem'][3],panel['plotted_mean_sem'][4])
