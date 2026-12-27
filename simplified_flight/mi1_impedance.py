"""Identify the vector axes and plotted units in the LMU thesis, ch. 2.2 Fig. 3.

No document or panel is redistributed. A broken or rasterized chart provides
no vector observations. Do not equate figure coordinates with acquisition data.
"""
from pathlib import Path
from collections import Counter
import hashlib
import json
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
    print("FIGURE",inventory,flush=True)
    words=page.get_text("words")
    print("LABELS",[(round((x0+x1)/2,2),round((y0+y1)/2,2),t)
                    for x0,y0,x1,y1,t,*_ in words if t in
                    ("Mi9","Tm3","Mi1","Mi4","C3","resistance","(ms)","τ")
                    or t.isdigit()],flush=True)
    paths=page.get_drawings()
    kind=Counter()
    for path in paths:
        b=path["rect"]
        if not (b.width>0 or b.height>0):continue
        key=(path["type"],len(path["items"]),path["items"][0][0],
             round(b.width,1),round(b.height,1),tuple(round(i,2) for i in path["fill"] or ()))
        kind[key]+=1
    print("DRAWINGS",len(paths),"images",[(x[2],x[3]) for x in page.get_images()],flush=True)
    for k,n in kind.most_common():
        if n>1:
            print("SHAPE",n,k)
    return inventory,paths,words


if __name__=="__main__":
    panel()
