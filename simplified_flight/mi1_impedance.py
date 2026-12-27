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


def markers():
    # Coordinates on the page come from the four scale labels, n columns
    # and panel letters. Report the actual vector marks before using them.
    _,paths,words=panel()
    for x0,y0,x1,y1,t,*_ in words:
        if 199 < (x0+x1)/2 < 328 and 152 < (y0+y1)/2 < 236 and t.isdigit():
            print("AXIS",t,tuple(round(k,3) for k in (x0,y0,x1,y1)))
    for path in paths:
        b=path["rect"]
        if not (207 < (b.x0+b.x1)/2 < 326 and 154 < (b.y0+b.y1)/2 < 229):continue
        if not (b.width>=1.8 or b.height>=1.8):continue
        print("MARK",path["seqno"],path["type"],len(path["items"]),
              tuple(round(k,3) for k in b),
              tuple(round(i,2) for i in path["fill"] or ()))


if __name__=="__main__":
    markers()
