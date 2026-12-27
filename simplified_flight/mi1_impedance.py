"""Identify the vector axes and plotted units in the LMU thesis, ch. 2.2 Fig. 3.

No document or panel is redistributed. A broken or rasterized chart provides
no vector observations. Do not equate figure coordinates with acquisition data.
"""
import hashlib
from urllib.request import urlopen
import pymupdf as pdf

URL="https://edoc.ub.uni-muenchen.de/30141/1/Malis_Jonatan.pdf"
PAGE=82


def panel():
    with urlopen(URL,timeout=120) as response:
        payload=response.read()
    doc=pdf.open(stream=payload,filetype="pdf")
    page=doc[PAGE-1]
    desc=page.get_text().lower()
    if not all(token in desc for token in ("resistance","tm3","mi1")):
        raise ValueError("unrecognized Figure 3")
    inventory=dict(source=URL,sha256=hashlib.sha256(payload).hexdigest(),
                   page=PAGE,rectangle=list(page.rect))
    if inventory["sha256"] != "246e3c46e4ad8f1d1b8cabbc5df52a17d570b6e0a14d15fe4d618d53d3d277af":
        raise ValueError("the panel geometry is pinned to a different file")
    words=page.get_text("words")
    paths=page.get_drawings()
    return inventory,paths,words


def read():
    import json
    from pathlib import Path
    from itertools import combinations, product
    meta, paths, words = panel()
    by_id = {p["seqno"]:p for p in paths}
    # The published x order and PDF drawing object numbers are observations
    # from the pinned page. Text bounding boxes also provide a deliberately
    # wide fallback scale if a tick is merged into a different vector path.
    order = sorted(((x0+x1)/2,value) for x0,y0,x1,y1,value,*_ in words
                   if value in ("Mi9","Tm3","Mi1","Mi4","C3") and y1 < 100)
    if [v for _,v in order] != ["Mi9","Tm3","Mi1","Mi4","C3"]:
        raise ValueError("ambiguous plot ordering")
    series={}
    for unit, panel_id, label_values, mean_ids, sem_ids, n in (
            ("GOhm",7868,[2,6,10,14],[7834,7836,7838,7840,7842],
             [7859,7861,7863,7865,7867],[35,15,40,21,15]),
            ("ms",8106,[0,100,200,300],[8070,8072,8074,8076,8078],
             [8097,8099,8101,8103,8105],[33,14,40,18,12])):
        axes=by_id[panel_id]["rect"]
        ticks=[]
        for val in label_values:
            # Associate each numeral with the immediately following vertical axis.
            labels=[word for word in words if word[4]==str(val) and word[2]<axes.x0 and
                    axes.y0 < (word[1]+word[3])/2 < axes.y1+word[3]-word[1] and word[1]<axes.y1]
            x0,y0,x1,y1,*_=max(labels,key=lambda b:b[2])
            candidates=[p["rect"] for p in paths if
                        x1 <= p["rect"].x0 < axes.x0 and p["rect"].x1 >= axes.x0
                        and y0 <= p["rect"].y0 <= p["rect"].y1 <= y1
                        and p["rect"].width>p["rect"].height]
            print("TICK",unit,val,[tuple(c) for c in candidates],flush=True)
            if len(candidates)==1:
                y0,y1=candidates[0].y0,candidates[0].y1
            ticks.append([val,y0,y1,"tick" if len(candidates)==1 else "label_box"])
        # Compare interpolation between every distinct pair of graduations.
        # For fallback labels use the whole first-to-last box interval, since
        # adjacent labels are only ~20 points apart.
        def line(a,b,ya,yb):
            return ((b[0]-a[0])/(yb-ya), a[0]-ya*(b[0]-a[0])/(yb-ya))
        estimates=[line(ticks[0],ticks[-1],u,v)
                   for u,v in product(ticks[0][1:3],ticks[-1][1:3])]
        central=[line(a,b,(a[1]+a[2])/2,(b[1]+b[2])/2) for a,b in combinations(ticks,2)]
        slope,intercept=central[len(ticks)-2] # outermost pair
        group={}
        for (_,name),mid,sid,count in zip(order,mean_ids,sem_ids,n,strict=True):
            bar=by_id[mid]["rect"]
            stroke=by_id[mid+1]["rect"]
            err=by_id[sid]["rect"]
            if not (bar.x0<err.x0<=err.x1<bar.x1 and err.y0<bar.y0<err.y1):
                raise ValueError("mean and SEM do not align")
            check=[w for w in words if w[4]==str(count) and
                   bar.x0<(w[0]+w[2])/2<bar.x1 and w[1]>axes.y1]
            if not check or min(w[1] for w in check)>max(axes.y1,bar.y1)+check[0][3]-check[0][1]:
                raise ValueError("no matching n label")
            # Include the horizontal line width, the printed SEM midpoint,
            # and varying the calibration across internal tick centers.
            y=(stroke.y0,2*bar.y0-stroke.y0,(err.y0+err.y1)/2)
            values=[a*u+b for u in y for a,b in estimates+central]
            row=dict(n=count,mean=slope*bar.y0+intercept,
                     reading_envelope=[min(values),max(values)],
                     plotted_sem=abs(slope)*(err.y1-err.y0)/2, mean_y=bar.y0,
                     sem_y=[err.y0,err.y1],mean_object=mid,sem_object=sid)
            group[name]=row
            if name in ("Tm3","Mi1"):
                print("PATCH",unit,name,count,row["mean"],row["reading_envelope"],row["plotted_sem"])
        series[unit]=dict(axis_object=panel_id,scale=ticks,groups=group)
    meta.update(series=series,meaning="published bars and SEM, independent preparations; no individual or paired values")
    out=Path("vertical")
    out.mkdir(exist_ok=True)
    (out/"patch.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    read()
