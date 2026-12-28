"""Read only committed ranges; verify outer and inner gzip checksums to EOF."""
import gzip, time, hashlib, json
from fetch import OUT, BASE, PART, PROGRESS, BLOCK, LENGTH

class Ranges:
    def __init__(self):
        self.i=0
        self.buf=b''
        self.pos=0
        self.digest=hashlib.sha256()
    def read(self,n):
        if n==0:return b''
        if self.pos==len(self.buf):
            if self.i>=LENGTH:return b''
            deadline=time.monotonic()+900
            while True:
                if not PART.exists() and OUT.exists():
                    file=OUT
                else:
                    file=PART
                lines=PROGRESS.read_text().splitlines() if PROGRESS.exists() else []
                complete=[json.loads(z) for z in lines if z.endswith('}')]
                record=next((z for z in complete if z['start']==self.i),None)
                if record:break
                if time.monotonic()>deadline:raise TimeoutError(self.i)
                time.sleep(2)
            with file.open('rb') as stream:
                stream.seek(self.i)
                self.buf=stream.read(BLOCK)
            assert hashlib.sha256(self.buf).hexdigest()==record['sha256']
            self.digest.update(self.buf)
            self.i+=len(self.buf)
            self.pos=0
        b=self.buf[self.pos:self.pos+n]
        self.pos+=len(b)
        return b

if __name__=='__main__':
    rr=Ranges()
    raw=BASE/'source.xdr'
    assert not raw.exists()
    tmp=raw.with_suffix('.xdr.tmp')
    sha=hashlib.sha256()
    with gzip.GzipFile(fileobj=rr,mode='rb') as a,gzip.GzipFile(fileobj=a,mode='rb') as b,tmp.open('wb') as out:
        while True:
            block=b.read(4*1024**2)
            if not block:break
            if not out.tell():assert block[:6]==b'X\n\x00\x00\x00\x03'
            out.write(block)
            sha.update(block)
            if out.tell()%(4*1024**3)==0:print(out.tell()//1024**3,'GiB',flush=True)
            if out.tell()>230*1024**3:raise RuntimeError('XDR larger than expected')
        assert not a.read(1)
    assert rr.i==LENGTH
    for j in range(180):
        if OUT.exists():break
        time.sleep(2)
    manifest=json.loads((BASE/'source.json').read_text())
    assert rr.digest.hexdigest()==manifest['sha256']
    result=dict(compressed=manifest['sha256'],expanded_bytes=tmp.stat().st_size,expanded_sha256=sha.hexdigest(),gzip_layers_verified=2)
    (BASE/'unpack.json').write_text(json.dumps(result,indent=2))
    tmp.rename(raw)
    print(result)
