"""Bounded-memory XDR reader for the raw assay + cell metadata slots only.
rdata 1.1 parses the R object graph. Use file offsets for large arrays.
No R code is executed. No reconstruction of processed assays or embeddings.
"""
from pathlib import Path
import sys,struct,os
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'private'/'reader'))
from rdata.parser._parser import Parser,RObjectType as T,parse_r_object_info
from rdata.parser._xdr import ParserXDR
from rdata import __version__
assert __version__=='1.1.0'

class DiskVector:
    def __init__(self,file,dtype,n):
        self.path,self.start,self.dtype,self.n=Path(file.name),file.tell(),dtype,n
        if self.start+n*dtype.itemsize>os.fstat(file.fileno()).st_size:raise EOFError('invalid size')
        file.seek(n*dtype.itemsize,1)
    def view(self):
        return np.memmap(self.path,self.dtype,mode='r',offset=self.start,shape=(self.n,))

class Strings:
    def __init__(self,file,n):
        self.path,self.pos,self.n=file.name,file.tell(),n
        for _ in range(n):
            typ,length=struct.unpack('>ii',file.read(8))
            if typ&255!=9 or length< -1:raise ValueError('unexpected R string element')
            if length>0:file.seek(length,1)
    def read(self):
        with open(self.path,'rb',buffering=2**20) as f:
            f.seek(self.pos)
            def each():
                for _ in range(self.n):
                    typ,n=struct.unpack('>ii',f.read(8))
                    yield f.read(n).decode('utf8') if n>0 else ''
            return np.asarray(list(each()),dtype=str)

class Disk(ParserXDR):
    def __init__(self,file):
        Parser.__init__(self,expand_altrep=False)
        self.file=file
        if self.file.read(2)!=b'X\n':raise ValueError('expected R XDR')
        self.parse_extra_info(self.parse_versions())
    def parse_int(self):return struct.unpack('>i',self.file.read(4))[0]
    def _parse_array(self,dtype):
        n=self.parse_int()
        if n==-1:n=struct.unpack('>Q',self.file.read(8))[0]
        if n<0:raise ValueError('invalid vector length')
        if n>50000:return DiskVector(self.file,np.dtype(dtype).newbyteorder('>'),n)
        return self._parse_array_values(dtype,n)
    def parse_nullable_int_array(self,**kw):return self._parse_array(np.int32)
    def parse_nullable_bool_array(self,**kw):return self._parse_array(np.int32)
    def _parse_vector_value(self,reference_list,bytecode_rep_list=None):
        start=self.file.tell()
        n=self.parse_int()
        if n>5000 and self.parse_int()&255==9:
            self.file.seek(start+4)
            return Strings(self.file,n)
        self.file.seek(start)
        return super()._parse_vector_value(reference_list,bytecode_rep_list)
    def selected(self):
        info=parse_r_object_info(self.parse_int())
        if info.type!=T.S4 or not info.attributes:raise ValueError('no Seurat S4 container')
        ans={}; refs=[]
        while not {'assays','meta.data'}.issubset(ans):
            pair=parse_r_object_info(self.parse_int())
            if pair.type!=T.LIST or not pair.tag or pair.attributes:raise ValueError('S4 slots')
            key=tag(self.parse_R_object(refs))
            val=self.parse_R_object(refs)
            if key in ('assays','meta.data'):ans[key]=val
        return ans

def tag(x):
    while x.info.type==T.REF:x=x.referenced_object
    if x.info.type!=T.SYM:raise ValueError('non-symbol key')
    return x.value.value.decode('utf8')
def attrs(obj):
    x=obj.attributes;out={}
    while x is not None and x.info.type==T.LIST:
        out[tag(x.tag)]=x.value[0]
        x=x.value[1]
    return out
def arr(obj):
    return obj.value.view() if isinstance(obj.value,DiskVector) else obj.value
def string(obj):
    if obj.info.type==T.STR:
        return obj.value.read() if isinstance(obj.value,Strings) else np.asarray([(z.value or b'').decode('utf8') for z in obj.value],dtype=str)
    if obj.info.type==T.INT and 'levels' in attrs(obj):
        levels=string(attrs(obj)['levels'])
        i=arr(obj).astype(np.int64)
        if not np.all((i==-2147483648)|((i>=1)&(i<=len(levels)))):raise ValueError('bad factor')
        i[i<0]=0
        return np.concatenate((np.array(['']),levels))[i]
    if obj.info.type in (T.REAL,T.INT):
        a=arr(obj)
        return np.array(['' if not np.isfinite(i) or i==-2147483648 else ('%g'%i) for i in a])
    raise TypeError('unsupported R column type: '+str(obj.info.type))
def named(obj):
    return dict(zip(string(attrs(obj)['names']),obj.value,strict=True))
def lines(folder,k,v):
    if any('\n' in t or '\r' in t for t in v):raise ValueError('line breaks in metadata')
    (folder/k).write_text('\n'.join(v)+'\n',encoding='utf8')
def assay(obj,ids):
    a=attrs(obj)['counts']
    d=attrs(a)
    if 'Dimnames' not in d:raise ValueError('expected sparse raw matrix')
    feats,cells=map(string,d['Dimnames'].value)
    if not np.array_equal(ids,cells) or tuple(arr(d['Dim']))!=(len(feats),len(ids)):raise ValueError('assay alignment')
    if len(set(feats))!=len(feats):raise ValueError('duplicate feature ID')
    i,p,x=[arr(d[k]) for k in ('i','p','x')]
    p=p.astype(np.int64)
    if not(p[0]==0 and p[-1]==len(x)==len(i) and (np.diff(p)>=0).all()):raise ValueError('pointer check')
    return feats,i,p,x
def dump(folder,k,entry,rows):
    feats,i,p,x=entry
    lines(folder,k+'.features.txt',feats)
    sizes=np.diff(p)[rows]
    ends=np.cumsum(sizes)
    if ends[-1]>=2**31:raise OverflowError
    np.r_[0,ends].astype('<i4').tofile(folder/(k+'.indptr'))
    with (folder/(k+'.indices')).open('wb') as fi,(folder/(k+'.counts')).open('wb') as fx:
        for at in range(0,len(rows),4000):
            r=rows[at:at+4000]
            n=sizes[at:at+len(r)]
            pos=np.arange(n.sum())+np.repeat(p[r]-(np.cumsum(n)-n),n)
            vi=i[pos];vx=x[pos]
            if not np.all((vx>=0)&(vx<2**31)&(vx==np.floor(vx))):raise ValueError('non-integer raw matrix')
            if not np.all((vi>=0)&(vi<len(feats))):raise ValueError('feature index')
            vi.astype('<i4').tofile(fi)
            vx.astype('<i4').tofile(fx)
def convert(path,folder):
    folder.mkdir(exist_ok=True,parents=True)
    with path.open('rb',buffering=4*1024**2) as f:
        sel=Disk(f).selected()
    assays=named(sel['assays'])
    md=named(sel['meta.data'])
    lines(folder,'schema.txt',['assays '+a for a in assays]+['meta '+k for k in md])
    ids=string(attrs(sel['meta.data'])['row.names'])
    if not ids.size or len(set(ids))!=len(ids) or '' in ids:raise ValueError('IDs')
    donor=np.char.strip(string(md['alt.subject.id']))
    visit=np.char.strip(string(md['visit']))
    label=string(md['cell.type'])
    if not len(ids)==len(donor)==len(visit)==len(label):raise ValueError('metadata lengths')
    ad,=[t for t in assays if t in ('ADT','protein','CITE','Protein','Antibody Capture')]
    rna=assay(assays['RNA'],ids)
    prot=assay(assays[ad],ids)
    d0=visit=='Day 0'
    tech=np.isin(np.char.lower(donor),['control','unknown','','na','n/a','unassigned'])
    ok=np.diff(rna[2])>0
    idx=np.flatnonzero(d0&~tech&ok)
    lines(folder,'inclusion.txt',[f'n_cells {len(ids)}',f'day0 {sum(d0)}',f'controls_or_missing_removed {(d0&tech).sum()}',
          f'zero_nnz_removed {(d0&~tech&~ok).sum()}',f'd0_positive {len(idx)}',f'D0_donors {len(set(donor[idx]))}',f'protein_assay {ad}'])
    if not len(idx):raise ValueError('no eligible visit')
    lines(folder,'ids.txt',ids[idx])
    lines(folder,'donors.txt',donor[idx])
    lines(folder,'labels.sealed.txt',np.where(label[idx]=='','__SCRIVE_MISSING__',label[idx]))
    dump(folder,'rna',rna,idx)
    dump(folder,'protein.sealed',prot,idx)
    lines(folder,'done.txt',['Layer alignment checked by cell ID; exact raw integer arrays','rdata 1.1.0'])
if __name__=='__main__':
    p=ROOT/'private'
    assert (ROOT/'GR1.lock.json').is_file() and (p/'unpack.json').is_file()
    convert(p/'source.xdr',p/'input')
