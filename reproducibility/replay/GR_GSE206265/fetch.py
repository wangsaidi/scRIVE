"""Download the public GEO object by verified ranges, pinning the source revision."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests, threading, hashlib, json, time, datetime as dt, os

BASE = Path(__file__).resolve().parent / 'private'
F = 'GSE206265_covid_flu.CITEseq.Seurat.obj.RDS.gz'
URL = 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE206nnn/GSE206265/suppl/'+F
LENGTH = 29339618579
REV = 'Fri, 13 Jan 2023 21:15:26 GMT'
BLOCK = 128 * 1024**2
OUT = BASE / F
PART = BASE / (F+'.part')
PROGRESS = BASE / 'chunks.jsonl'
STATE = threading.local()

def sha(f,size):
    h=hashlib.sha256()
    while size:
        buf=f.read(min(4*1024**2,size))
        if not buf:
            raise EOFError
        h.update(buf)
        size-=len(buf)
    return h.hexdigest()

def get(start):
    if not hasattr(STATE,'s'):
        STATE.s=requests.Session()
    end=min(start+BLOCK,LENGTH)-1
    cur=start
    h=hashlib.sha256()
    with PART.open('r+b',buffering=0) as f:
        f.seek(start)
        for k in range(9):
            try:
                headers={'Range':f'bytes={cur}-{end}','If-Range':REV,'Accept-Encoding':'identity'}
                with STATE.s.get(URL,headers=headers,stream=True,timeout=(12,60)) as r:
                    r.raise_for_status()
                    if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {cur}-{end}/{LENGTH}' or r.headers.get('Last-Modified')!=REV:
                        raise ValueError('Unrecognized source revision or response range')
                    for b in r.iter_content(1024**2):
                        if cur+len(b)>end+1:
                            raise ValueError('out of range')
                        if f.write(b)!=len(b): raise IOError('short write')
                        cur+=len(b)
                        h.update(b)
                if cur==end+1:
                    return {'start':start,'length':cur-start,'sha256':h.hexdigest()}
            except requests.RequestException as exc:
                print('retry',k,start,str(exc)[:125],flush=True)
                time.sleep(min(60,2**(k+1)))
    raise RuntimeError(start)

def main():
    BASE.mkdir(exist_ok=True)
    if OUT.exists():
        print('Source already retrieved; see source.json')
        return
    if not PART.exists():
        with PART.open('xb') as f:f.truncate(LENGTH)
    assert PART.stat().st_size==LENGTH
    done={}
    if PROGRESS.exists():
        with PART.open('rb') as f:
            for row in PROGRESS.read_text().splitlines():
                d=json.loads(row)
                f.seek(d['start'])
                if sha(f,d['length'])==d['sha256']:done[d['start']]=d
    t=time.monotonic()
    old=total=sum(d['length'] for d in done.values())
    print('start',old,'of',LENGTH,flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool, PROGRESS.open('a') as log:
        futures=[pool.submit(get,i) for i in range(0,LENGTH,BLOCK) if i not in done]
        for ft in as_completed(futures):
            d=ft.result()
            print(json.dumps(d),file=log,flush=True)
            total+=d['length']
            done[d['start']]=d
            rate=(total-old)/(time.monotonic()-t)
            print(f'{len(done)} {100*total/LENGTH:.2f}% {rate/2**20:.2f} MiB/s ETA {(LENGTH-total)/rate/60:.1f} min',flush=True)
    with PART.open('rb') as f:
        whole=hashlib.sha256()
        for i in range(0,LENGTH,BLOCK):
            b=f.read(BLOCK)
            assert hashlib.sha256(b).hexdigest()==done[i]['sha256']
            whole.update(b)
    manifest=dict(url=URL,bytes=LENGTH,last_modified=REV,sha256=whole.hexdigest(),checked=dt.datetime.now(dt.timezone.utc).isoformat())
    (BASE/'source.json').write_text(json.dumps(manifest,indent=2))
    PART.rename(OUT)
    print(manifest)

if __name__=='__main__':main()
