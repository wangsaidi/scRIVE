"""Read-only reconciliation of the frozen oral fold and cell data. No refitting."""
from pathlib import Path
import hashlib, json, zipfile, io, sys
import numpy as np,pandas as pd,fitz,matplotlib
D=Path(__file__).resolve().parent
meta=D/'metadata';root=D.parent/'scRIVE_release'
source=root/'atlas_panels'
F=source/'output/FigureS1.pdf'
d1=source/'data/S1'
store=source/'output/plot_data'
read=lambda name:pd.read_csv(store/(name+'.tsv'),sep='\t')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
c,e,r,rr=[pd.read_csv(d1/t,sep='\t') for t in ['Figure2a.tsv.gz','eligibility.tsv.gz','all_group_ranks.tsv.gz','S1_oral_core_first_hits.tsv']]
m=r.columns[1:7].tolist()
g=['unit_id','group_id']
id0=['unit_id','label']
eligible=e[e.primary_rare][id0]
assert len(c)==c.cell_id.nunique()==32000
n=c.groupby(g).size().rename('n')
u=c.groupby(g+['label']).size().rename('k').reset_index().join(n,on=g).merge(eligible,on=id0)
u['q']=(u.k>=5)&(2*u.k>=u.n)
v=u[u.q].merge(r,on=g,validate='many_to_one').groupby(id0)[m].min()
t=rr.set_index(id0)
np.testing.assert_allclose(v.reindex(t.index).values,t[m].values,equal_nan=True)
assert v.index.equals(e[e.eligibility_state.eq("Eligible with resolving group")].set_index(id0).sort_index().index)
assert c.groupby('unit_id').group_id.nunique().to_dict()==dict(zip(rr.unit_id,rr.group_count))
assert all(np.array_equal(np.sort(k[m].to_numpy(),axis=0),np.repeat(np.arange(1,len(k)+1)[:,None],6,axis=1))for idd,k in r.groupby('unit_id'))
results=t[m].div(t.group_count,axis=0)*100
budget=np.ceil(.2*t.group_count)
cases=['mast cell','dendritic cell','melanocyte']

names=['Mast cells','Dendritic cells','Melanocytes','Lymphatic endothelial cells','B cells','Neutrophils','Salivary glandular cells','Salivary acinar cells','Macrophages','Natural killer cells','Langerhans cells','Schwann cells','Plasma cells']
raw=cases+['endothelial cell of lymphatic vessel','B cell','neutrophil','salivary gland glandular cell','acinar cell of salivary gland','macrophage','natural killer cell','Langerhans cell','Schwann cell','plasma cell']
folds=sorted(e.unit_id.unique())
index=pd.MultiIndex.from_product([raw,folds],names=['label','unit_id'])
def wide(col,fill=0):
    return col.swaplevel().reindex(index).fillna(fill).values.reshape(13,4)
state=wide(e.set_index(id0).eligibility_state.map({'Eligible with resolving group':2,'Outside primary-rare endpoint':0,'Eligible without resolving group':1}),-1)
avail=state==2;den=state>0
ng=wide(u[u.q].groupby(id0).size()).astype(int)
nt=wide(u.groupby(id0).k.sum()).astype(int)
nq=wide(u[u.q].groupby(id0).k.sum()).astype(int)
pct=np.divide(nq*100,nt,out=np.zeros_like(nt,dtype=float),where=nt!=0)
N=np.array([293,295,287,295]);K=np.ceil(.2*N).astype(int)
RANK=t[m].swaplevel().reindex(index).values.reshape(13,4,6)
PCT=RANK*100/N[None,:,None];hit=RANK<=K[None,:,None]
avg=np.nanmean(PCT[:11],axis=1)
ids=np.where(avail)
mapdata=read('S1a_atlas_points');bounds=read('S1d_common_size_windows').set_index('label').loc[cases]
coords=mapdata[['umap1','umap2']].values
cat=mapdata.label.map(dict(zip(raw,range(13)))).fillna(13).values.astype(int)
mapq=mapdata.map_class.map({'qualifying':1,'other_eligible':0,'background':-1}).values
fno=mapdata.unit_id.map(dict(zip(folds,range(4)))).values
xy=bounds[['umap1_min','umap2_min']].values
bin0=read('S1d_observed_bin_counts')
cube=np.zeros((3,2,16,16),dtype=int)
for j,lab in enumerate(cases):
    ss=bin0[bin0.label==lab]
    for r0 in ss.itertuples():
        xx,yy=(2*(np.array([r0.umap1_left,r0.umap2_lower])-xy[j])).astype(int)
        cube[j,:,yy,xx]=[r0.qualifying,r0.other_eligible]
titles=['Eligible cells in the oral atlas','Availability of qualifying groups by fold',
        'First coverage across six review queues','Local counts of eligible cells']
