"""Inspect the source labels and the Dryad file index. No simulation parameters."""
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile, BadZipFile

FIGURE = 'https://cdn.elifesciences.org/articles/96084/elife-96084-fig7-v1.tif'


def extensor():
    with urlopen(FIGURE, timeout=90) as f:
        data = f.read()
    print('FIGURE', FIGURE, len(data), sha256(data).hexdigest())
    rows = subprocess.run(['tesseract','stdin','stdout','--psm','11','tsv'], input=data,
                          check=True, stdout=subprocess.PIPE).stdout.decode()
    tokens = [r for r in csv.DictReader(StringIO(rows),delimiter='\t',quoting=csv.QUOTE_NONE)
              if r['level']=='5' and r['text'].strip()]
    for r in tokens:
        if any(s in r['text'].lower() for s in ('serial','eti','slow','fast','10347','10737','extens')):
            print('LABEL',r['left'],r['top'],r['width'],r['height'],r['text'])


class Index:
    """Fetch the ZIP directory only. Abort if server ignores the byte range."""
    def __init__(self, f):
        self.size, self.pos = f['size'], 0
        self.url = 'https://datadryad.org'+f['_links']['stash:download']['href']

    def seek(self, p, origin=0):
        self.pos = (0, self.pos, self.size)[origin] + p
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def read(self, n=-1):
        end = self.size if n<0 else min(self.size,self.pos+n)
        if end<=self.pos:
            return b''
        span = f'{self.pos}-{end-1}'
        req = Request(self.url, headers={'Range':'bytes='+span})
        with urlopen(req, timeout=60) as f:
            if f.status!=206 or f.headers.get('Content-Range')!=f'bytes {span}/{self.size}':
                raise ValueError('no verified byte range, response '+str(f.status))
            data=f.read()
        if len(data)!=end-self.pos:
            raise ValueError('short range')
        self.pos = end
        return data


def flexor():
    files = json.loads(Path('reports/azevedo2020_file_inventory.json').read_text())['files']
    source, = [f for f in files if f['path'].startswith('Dataset_3-')]
    print('FILE', source['path'], source['size'], source['_links']['self'])
    stream = Index(source)
    # Probe the fixed-size end-of-central-directory record directly.
    # zipfile normalizes OSError (including HTTPError) into BadZipFile.
    stream.seek(-22, 2)
    footer = stream.read()
    print('DIRECTORY_SUFFIX', len(footer), footer[:4].hex())
    with ZipFile(stream) as z:
        print('INDEX', len(z.namelist()))
        for info in z.infolist():
            if 'fperspike' in info.filename.lower() or 'dataset3_sif' in info.filename.lower():
                print('TABLE',info.filename,info.file_size,info.CRC)


if __name__ == '__main__':
    import sys
    for observe in ((flexor,) if '--index' in sys.argv else (extensor,) if '--figure' in sys.argv else (extensor, flexor)):
        try:
            observe()
        except (HTTPError, URLError, TimeoutError, BadZipFile, ValueError, subprocess.CalledProcessError) as error:
            print('MISSING', observe.__name__, type(error).__name__, str(error))
