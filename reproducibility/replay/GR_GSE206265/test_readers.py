"""Independent R vs rdata extraction on a temporary simulated multi-assay S4 object."""
import tempfile,subprocess,os,sys
from pathlib import Path
from stream import convert
ROOT=Path(__file__).resolve().parent
R=r'C:\Program Files\R\R-4.6.0\bin\Rscript.exe'
example=r'''
library(Matrix)
setClass("TrialAssay",slots=c(counts="dgCMatrix",data="dgCMatrix"))
setClass("TrialObject",slots=c(assays="list",meta.data="data.frame"))
n <- 51040L
set.seed(971)
id <- sprintf("id-%07d",seq_len(n))
m <- sparseMatrix(i=sample.int(2400,n*12,replace=TRUE),j=rep(seq_len(n),each=12),x=rep(1,n*12),dims=c(2400L,n))
a <- sparseMatrix(i=sample.int(24,n*3,replace=TRUE),j=rep(seq_len(n),each=3),x=rep(1,n*3),dims=c(24L,n))
dimnames(m) <- list(paste0("f",seq_len(nrow(m))),id)
dimnames(a) <- list(paste0("m",seq_len(nrow(a))),id)
df <- data.frame(visit=rep(c("Day 0","Day 0","Day 0","Day 1"),length.out=n),
  alt.subject.id=factor(rep(c("Control",paste0("P",1:40)),length.out=n)),cell.type=rep(c("pDC","cDC","CD4_Treg"),length.out=n),row.names=id)
obj <- new("TrialObject",assays=list(RNA=new("TrialAssay",counts=m,data=m),ADT=new("TrialAssay",counts=a,data=a)),meta.data=df)
saveRDS(obj,"private/source.xdr",compress=FALSE)
'''
with tempfile.TemporaryDirectory(prefix='gr1_test_') as d:
    path=Path(d)
    (path/'private').mkdir()
    for k in ['GR1.lock.json','private/unpack.json','private/source.json']:(path/k).touch()
    env={**os.environ,'LANG':'C','LC_ALL':'C'}
    subprocess.run([R,'--vanilla','-'],input=example.encode(),cwd=d,check=True,env=env)
    subprocess.run([R,'--vanilla',str(ROOT/'extract.R')],cwd=d,check=True,env=env)
    convert(path/'private'/'source.xdr',path/'projected')
    fields=[]
    for x in (path/'projected').iterdir():
        if x.name in ['done.txt','schema.txt','inclusion.txt']:continue
        y=path/'private'/'input'/x.name
        if x.suffix=='.txt':assert x.read_text()==y.read_text(),x.name
        else:assert x.read_bytes()==y.read_bytes(),x.name
        fields.append(x.name)
    print('Synthetic extractors equivalent:',sorted(fields))
