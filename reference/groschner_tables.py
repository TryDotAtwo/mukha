"""Pinned structural map. Do not report or store experimental values here."""
from io import BytesIO
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from hashlib import sha256
import openpyxl
from openpyxl.utils import get_column_letter
from .groschner_sources import read,BUCKET


PREFIX='PMC8891015.1/41586_2022_4428_MOESM'
IV='cddcea17bf03bbd04bee8ad3955464dcdb65a8d6fae89e5acb66fe064e904dda'


def fetch(i,expected=None):
    url=f'{BUCKET}/{PREFIX}{i}_ESM.xlsx'
    raw=read(url)
    h=sha256(raw).hexdigest()
    if expected is not None and h!=expected:raise ValueError(('different source',i,h))
    return openpyxl.load_workbook(BytesIO(raw),read_only=True,data_only=True),h


def layout(tab):
    header={}
    ranges={}
    for k,row in enumerate(tab.values,1):
        for j,item in enumerate(row,1):
            if item is None:continue
            col=get_column_letter(j)
            if isinstance(item,str):
                if item.strip():header[col+str(k)]=item.strip()
            elif isinstance(item,(float,int)):
                if col not in ranges:ranges[col]=[k,k,0]
                v=ranges[col]
                v[1]=k
                v[2]+=1
    return dict(labels=header,numeric=ranges)


def main():
    inv=json.loads(Path('prior/inventory.json').read_text())
    xml=ET.fromstring(read(BUCKET+'/PMC8891015.1/PMC8891015.1.xml'))
    for item in xml.iter('supplementary-material'):
        refs=[t.get('{http://www.w3.org/1999/xlink}href','') for t in item.iter()]
        for h in refs:
            if h.endswith('.xlsx'):print('PANEL',h,''.join(item.itertext()).strip()[:58])
    info={}
    # Fig. 2, Fig. 3, Fig. 4 and the time-resolved holding-current example.
    for i in (4,5,6,15):
        if f'{PREFIX}{i}_ESM.xlsx' not in inv['pmc']['files']:raise ValueError('source not inventoried')
        book,h=fetch(i)
        meta=info[i]=dict(sha256=h,tables={})
        print('WORKBOOK',i,h,h==IV,book.sheetnames)
        for tab in book:
            row=meta['tables'][tab.title]=layout(tab)
            nums=row['numeric']
            labels=row['labels']
            summary={}
            for k,v in nums.items():summary.setdefault(tuple(v),[]).append(k)
            print('SHEET',i,tab.title,len(labels),list(labels.items())[:18],
                 [(v,cols[0],cols[-1]) for v,cols in summary.items()][:6])
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    (out/'tables.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':main()
