"""Remote-only collector and reader. Never requests a Hugging Face account token.

A trusted CLI creates links scoped to individual LFS objects. Provide only the
object -> upload URL map on stdin, through a private pipe, for the put step.
The authorizing CLI verifies objects with HF and publishes their paths.
"""
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile, ZipInfo

ROOT = Path("stash")
PUBLIC = "https://huggingface.co/datasets/TryDotAtwo/mukha-public-results/resolve/"
HF_NAME = os.environ.get("HF_BUNDLE", "flight/20261229/figures-and-diagnostics.zip")
if not (HF_NAME.startswith("flight/") and HF_NAME.endswith(".zip") and ".." not in HF_NAME.split("/")):
    raise ValueError("expected a relative flight output path")


def digest(path, git=False):
    h = hashlib.sha1(b'blob ' + str(path.stat().st_size).encode() + b'\0') if git else hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def fetch(item):
    dst, url, size, want = item
    if not url.startswith(('https://github.com/TryDotAtwo/mukha/releases/download/',
                           'https://raw.githubusercontent.com/TryDotAtwo/mukha/', PUBLIC)):
        raise ValueError(dst)
    p = ROOT / dst
    if ROOT.resolve() not in p.resolve().parents:
        raise ValueError(dst)
    p.parent.mkdir(exist_ok=True, parents=True)
    def ok(f):
        return (size is None or f.stat().st_size == size) and digest(f, len(want) == 40) == want
    if p.exists() and ok(p):
        return
    temp = p.with_suffix('.part')
    with urllib.request.urlopen(url, timeout=120) as r, temp.open('wb') as out:
        shutil.copyfileobj(r, out, 1 << 20)
    if not ok(temp):
        raise ValueError("source digest or size " + dst)
    temp.replace(p)


def acquire(rows, pool):
    if len(rows) != len({r[0] for r in rows}):
        raise ValueError("duplicate destination")
    list(pool.map(fetch, rows))
    output = {dst: [size, want] for dst, _, size, want in rows if dst.endswith('.zip')}
    bundle = ROOT / HF_NAME
    bundle.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(bundle, 'w') as z:
        for dst, _, _, _ in sorted(rows):
            if dst in output:
                continue
            z.writestr(ZipInfo(dst), (ROOT / dst).read_bytes())
    output[HF_NAME] = [bundle.stat().st_size, digest(bundle)]
    Path('index.json').write_text(json.dumps(output))
    print(json.dumps(output))


def put(args):
    dst, size, want, url = args
    p = ROOT / dst
    if p.stat().st_size != size or digest(p) != want:
        raise ValueError(dst)
    u = urllib.parse.urlsplit(url)
    if u.scheme != 'https' or not u.hostname.endswith('.amazonaws.com'):
        raise ValueError('unsupported upload endpoint')
    conn = http.client.HTTPSConnection(u.hostname, timeout=180)
    try:
        with p.open('rb') as fd:
            conn.request('PUT', u.path + '?' + u.query, fd, headers={'Content-Length':str(size)})
        r = conn.getresponse()
        r.read()
        if not 200 <= r.status < 300:
            raise RuntimeError((dst,r.status))
    finally:
        conn.close()
    return size


def main():
    mode = sys.argv[1]
    with ThreadPoolExecutor() as pool:
        if mode == 'acquire':
            acquire(json.loads(Path(sys.argv[2]).read_text()),pool)
            return
        index = json.loads(Path('index.json').read_text())
        if mode == 'put':
            targets = json.load(sys.stdin)
            given = {want:(p,size,want,url) for p,(size,want) in index.items()
                     for url in [targets.get(want)] if url is not None}
            if targets.keys() != given.keys():
                raise ValueError('unexpected target')
            print('sent',len(given),sum(pool.map(put,given.values())))
        elif mode == 'read':
            rev = sys.argv[2]
            if len(rev) != 40 or not rev.isalnum():
                raise ValueError('revision')
            rows = [('read/'+rev+'/'+p, PUBLIC + rev + '/' + p, size,h)
                    for p,(size,h) in index.items()]
            list(pool.map(fetch, rows))
            with ZipFile(ROOT/'read'/rev/HF_NAME) as z:
                for p, _, _, _ in json.loads(Path(sys.argv[3]).read_text()):
                    if p not in index and z.read(p) != (ROOT / p).read_bytes():
                        raise ValueError(p)
            print('verified',rev,len(rows),sum(r[2] for r in rows))
        else:
            raise ValueError(mode)


if __name__ == '__main__':
    main()
