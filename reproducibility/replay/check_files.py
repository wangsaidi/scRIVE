"""Offline integrity and syntax check only; does not run any analysis."""
from pathlib import Path
from hashlib import sha256
base=Path(__file__).resolve().parent
def check():
    rows=(base/'SHA256SUMS.txt').read_text('utf8').splitlines()
    for row in rows:
        h,n=row.split('  ',1)
        f=(base/n).resolve()
        if base not in f.parents or sha256(f.read_bytes()).hexdigest()!=h:
            raise ValueError(n)
        if f.suffix=='.py':compile(f.read_bytes(),n,'exec')
    print('Verified',len(rows),'files')
if __name__=='__main__':check()

