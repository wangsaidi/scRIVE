"""Optional: restore two public provenance records. Never upload or read study data."""
from pathlib import Path
from hashlib import sha256
import json, urllib.request
base=Path(__file__).resolve().parent/'GR_GSE206265'
sources=json.loads((base/'source_audit.json').read_text('utf8'))['provenance']
assert set(sources)=={'geo_series.txt','upstream_labels.Rmd'}
for name,row in sources.items():
    target=base/'records'/name
    url=row['url']
    if not url.startswith(('https://www.ncbi.nlm.nih.gov/geo/','https://raw.githubusercontent.com/niaid/covid-flu/')):
        raise ValueError(url)
    if target.exists():data=target.read_bytes()
    else:
        with urllib.request.urlopen(url,timeout=60) as r:data=r.read(1024*1024)
    if sha256(data).hexdigest()!=row['sha256']:
        raise ValueError('Public source has changed. Required original SHA-256 '+row['sha256']+' for '+name)
    if not target.exists():
        target.parent.mkdir(exist_ok=True)
        with target.open('xb') as f:f.write(data)
    print('Verified',name)

