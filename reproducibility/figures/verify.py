from pathlib import Path
from hashlib import sha256
root=Path(__file__).resolve().parent
n=0
for line in (root/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
    digest,name=line.split('  ',1)
    path=(root/name).resolve()
    if root not in path.parents or sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError('Mismatched file: '+name)
    n+=1
print('Verified',n,'files from Supplemental Code 2.')
