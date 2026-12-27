"""Read only public workbook labels, extent and published figure structure."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

from openpyxl import load_workbook
import pymupdf as fitz


def source(urls):
    for url in urls:
        try:
            with urlopen(url) as f:
                raw=f.read()
            if raw[:2] in (b'PK',b'%P'):
                return url,raw
            print('TYPE_UNEXPECTED',url,flush=True)
        except (OSError,URLError) as e:
            print('ACCESS',url,str(e),flush=True)
    return None,None


def run():
    out=Path('vertical')
    out.mkdir(exist_ok=True)
    ref=json.loads(Path('reports/juusola_r16_reference_audit.json').read_text(encoding='utf-8-sig'))
    url,raw=source([ref['source_url'],'https://elifesciences.org/articles/26117/figures/1/source-data/1'])
    info={'workbook_source':url,'sha256':ref['file_sha256'],'page_source':None}
    if raw is not None:
        if sha256(raw).hexdigest()!=ref['file_sha256']:raise ValueError('different workbook')
        with ZipFile(BytesIO(raw)) as z:
            info['other']=[x for x in z.namelist() if
                x.startswith(('xl/charts/','xl/embeddings/','xl/drawings/','xl/externalLinks/'))]
        book=load_workbook(BytesIO(raw),data_only=False)
        labels={}
        for sheet in book:
            # Only labels. Keep coordinates for detecting unlabelled columns.
            tags={c.coordinate:c.value for row in sheet.iter_rows() for c in row if c.data_type=='s' and c.value}
            hidden=[x for x,r in sheet.column_dimensions.items() if r.hidden]
            labels[sheet.title]=dict(size=sheet.dimensions,hidden=hidden,state=sheet.sheet_state,
                labels=tags,nonempty={str(c[0].column):sum(u.value is not None for u in c) for c in sheet.columns})
            print('SOURCE_HEADER',sheet.title,sheet.dimensions,hidden,len(tags),
                  list(tags.items()) if sheet==book.worksheets[0] else '',flush=True)
        info['sheets']=labels
        print('EXTRA_PARTS',info['other'],flush=True)
    url,doc=source(['https://cdn.elifesciences.org/articles/26117/elife-26117-v2.pdf',
                    'https://elifesciences.org/articles/26117.pdf'])
    if doc is not None:
        pdf=fitz.open(stream=doc,filetype='pdf')
        info.update(page_source=url,pdf=sha256(doc).hexdigest(),candidates=[])
        # The primary figure precedes Figure 2 in the main text.
        for page in pdf:
            txt=page.get_text().replace('\n',' ')
            if 'Figure 2.' in txt:break
            drawings=page.get_drawings()
            images=page.get_image_info()
            if not (images or drawings):continue
            longest=sorted((len(x['items']) for x in drawings),reverse=True)
            row=dict(page=page.number+1,paths=len(drawings),images=[(x['width'],x['height']) for x in images],
                     longest_path=max(longest,default=0),figure1='Figure 1.' in txt)
            info['candidates'].append(row)
            print('SOURCE_PAGE',row,flush=True)
    (out/'availability.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
