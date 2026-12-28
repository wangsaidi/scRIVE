"""Public metadata only; local search never submits any local text to a service."""
from pathlib import Path
import requests, hashlib, json, datetime, re, subprocess, csv, io
from fetch import URL,F,LENGTH,REV
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
def main():
    target=ROOT/'records'
    target.mkdir(exist_ok=True)
    public={}
    def get(name,u):
        r=requests.get(u,timeout=30)
        r.raise_for_status()
        (target/name).write_bytes(r.content)
        public[name]={'url':r.url,'sha256':hashlib.sha256(r.content).hexdigest()}
        return r.text
    geo=get('geo_series.txt','https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE206265&targ=self&form=text&view=full')
    assert all(s in geo for s in ['GSE206265',F,'36599369','GSE222128','PRJNA849922','SRP382032'])
    files=[p.split(' = ')[-1].strip() for p in geo.splitlines() if p.startswith('!Series_supplementary_file')]
    assert URL.replace('https:', 'ftp:') in files
    hdr=requests.head(URL,timeout=25).headers
    assert int(hdr['Content-Length'])==LENGTH and hdr['Last-Modified']==REV
    u='https://raw.githubusercontent.com/niaid/covid-flu/710c5b480715cbb0c75a613b3c901603eab42fb4/R/cite-seq/'
    doc=get('upstream_labels.Rmd',u+'1.General_umap.Rmd')
    ref=set(re.findall(r'"([\w_]+)"\s*=\s*"#[0-9a-fA-F]+"',doc))
    mapping={r['cell.type'] for r in csv.DictReader((ROOT/'crosswalk.tsv').open(),delimiter='\t')}
    print('Dictionary outside codebook',mapping-ref,'extra names',ref-mapping)
    if len(mapping&ref)<20:raise RuntimeError('Check upstream dictionary')
    cohorts={}
    for key,cid in [('C07','8f126edf-5405-4731-8374-b5ce11f53e82'),('C08','ddfad306-714d-4cc0-9985-d9072820c530'),('C15','b0cf0afa-ec40-4d65-b570-ed4ceacc6813')]:
        u='https://api.cellxgene.cziscience.com/curation/v1/collections/'+cid
        res=requests.get(u,timeout=20)
        res.raise_for_status()
        payload=res.json()
        cohorts[key]={'url':u,'title':payload['name'],'doi':payload['doi']}
        assert payload['doi']!='10.1038/s41586-022-05670-5'
    expr=r'GSE206265|GSE222128|PRJNA849922|SRP382032|s41586-022-05670-5|sex dimorphic imprints|covid_flu[.]CITE|36599369\b|PMC10481789'
    roots=['scRIVE_release','Publication','recovery_tools']
    cmd=['rg','--hidden','-i','-l','--max-filesize','32M','-g','*.{json,jsonl,yaml,yml,csv,tsv,txt,md,log,R,py,xml,html}','-g','!**/.git/**',expr,*roots]
    r=subprocess.run(cmd,cwd=PROJECT,capture_output=True,encoding='utf-8',errors='replace')
    if r.returncode not in [0,1]:raise RuntimeError(r.stderr)
    names=subprocess.run(['rg','--files','--hidden',*roots],cwd=PROJECT,capture_output=True,encoding='utf-8',errors='replace',check=True)
    hits=r.stdout.splitlines()
    pathhits=[name for name in names.stdout.splitlines() if re.search(expr,name,re.I)]
    meta=dict(provenance=public,accessed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        url=URL,source_bytes=LENGTH,last_modified=REV,doi='10.1038/s41586-022-05670-5',
        access='Public GEO secondary analysis only. No permission to redistribute assumed.',
        comparison=cohorts,history_query=expr,roots=roots,command=cmd,content_matches=hits,filename_matches=pathhits,
        limits='Local paths and searchable text only (up to 32 MiB). Not an audit of deleted files, binary archives or donor identity.',
        study_separation='Check matches before proceeding' if hits or pathhits else 'No prior explicit record found; not proof of participant independence')
    (ROOT/'source_audit.json').write_text(json.dumps(meta,indent=2))
    print(cohorts, hits[:10], pathhits[:10])
if __name__=='__main__':main()
