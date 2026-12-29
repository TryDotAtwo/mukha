"""Identify the units in eLife 79107 Figure 3, withholding response numbers."""
from collections import Counter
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


def metadata():
    workbook,digest=fetch()
    info=dict(source=URL,sha256=digest,sheets={})
    for ws in workbook:
        lab={}
        cols=Counter()
        for row in ws:
            for z in row:
                if isinstance(z.value,str):
                    lab.setdefault(z.value,[]).append(z.coordinate)
                elif type(z.value) in (int,float):
                    cols[z.column_letter]+=1
        info['sheets'][ws.title]=dict(dim=ws.calculate_dimension(),labels=lab,numeric=cols)
    Path('odor-layout.json').write_text(json.dumps(info))
    print('ODOR_LAYOUT',json.dumps(info),flush=True)


if __name__=='__main__':
    metadata()
