"""Reconcile the C11 frozen ranks, incidence, curves and unmodified t-SNE coordinates."""
import json, sys, matplotlib
D=__import__('pathlib').Path(__file__).resolve().parent
meta=D/'metadata'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
import zipfile,io,hashlib
from pathlib import Path
import numpy as np,pandas as pd, fitz
p=D.parent/'scRIVE_release/atlas_panels'
rd=lambda f: pd.read_csv(p/f,sep='\t')
pl=lambda f:pd.read_csv(p/'output/plot_data'/('S2'+f+'.tsv'),sep='\t',dtype={'membership':str})
m=rd('data/S2/S2_CRC_all78_six.tsv').columns[1:].tolist()

q=rd('data/S2/state_ranks.tsv.gz').query("unit=='C11' and family=='rare' and method in @m")
assert len(q)==468 and q.groups.eq(874).all() and q.budget.eq(175).all()
r=q.pivot(index='state',columns='method',values='first_rank')[m]
assert r.isna().sum(axis=1).isin([0,6]).all() and (r.isna().all(axis=1)).sum()==33
v=r.dropna().astype(int)
z=r.le(175)
check=pl('ac_state_membership_and_ranks').set_index('state').loc[r.index]
np.testing.assert_allclose(check.filter(like='_first_rank').values,r.values,equal_nan=True)
for f in ['audit/S2a_full_coverage.tsv','data/S2/S2_CRC_all78_six.tsv','audit/S2_extended_nine_methods_78_states.tsv']:
 assert (rd(f).set_index('state').loc[z.index,m].values==z.values).all()
codes=z.astype(int).astype(str).agg(''.join,axis=1)
assert (codes==check.membership).all()
assert pl('c_intersection_counts').set_index('membership').states.to_dict()==codes.value_counts().to_dict()
curv=pl('b_coverage_steps')
for meth in m:
 yy=curv.query('method==@meth')
 assert np.array_equal(yy.reviewed_groups,np.r_[0,np.sort(v[meth]),874]) and np.array_equal(yy.covered_states,np.r_[0:46,45])
late=v[v.min(axis=1)>175]
mat=pl('d_six_later_states').set_index('state')
assert (late.loc[mat.index,m]==mat).values.all()
xy=rd('data/extra/atlas_xy.tsv.gz').query("unit=='C11'")
assert len(xy)==17280 and xy.cell_id.is_unique
subset=xy[xy.author_label.isin(late.index)].set_index('cell_id')
cc=pl('d_delayed_state_locator').set_index('cell_id')
assert set(subset.index)==set(cc.index)
pd.testing.assert_frame_equal(subset.loc[cc.index,['author_label','x','y']],cc[['author_label','x','y']])
sf=v.iloc[:,:2]
inpair=sf.le(175).sum(axis=1)

F=p.parent/'archive/04_supplement/Supplementary_Figures_S1-S6.pdf'
book=F.with_name('Supplementary_Tables_S1-S5.xlsx')
Rk=v.to_numpy()
A=Rk[:,:2]
HIT=Rk<=175
nkey=2*(~HIT[:,0]).astype(int)+(~HIT[:,1]).astype(int)
total=HIT.sum(0)
IDs=[s.split(' (')[0].replace('Tumor ','T-') for s in v.index]
def family(s):
    if s.startswith(('T-','cE')):return 0
    if s.startswith('cTNI'):return 1
    if s.startswith('cM'):return 2
    if s.startswith('cB'):return 3
    if s in ['cS01','cS02','cS05','cS10','cS12','cS13']:return 4
    if s in ['cS15','cS19']:return 5
    if s in ['cS21','cS28','cS32']:return 6
    raise ValueError(s)
families=['Epithelial','T / NK','Myeloid / mast','B cell','Endothelial','Pericyte','Fibroblast / SMC']
fam=np.array(list(map(family,IDs)))
ordered=np.lexsort((np.array(IDs),fam))
patterns=codes.loc[v.index].values
by_pattern=sorted(set(patterns)-{'000000'},key=lambda x:(-sum(patterns==x),-x.count('1'),x))
coords=xy[['x','y']].to_numpy()
lateid=[IDs[v.index.get_loc(s)] for s in mat.index]
matches=np.array([xy.author_label.eq(s).values for s in mat.index])
lateN=matches.sum(1)
lateR=mat.to_numpy().astype(int)
titles=['First qualifying ranks in colorectal cancer','Colorectal state coverage by review budget',
        'Colorectal states shared across review queues','Colorectal states first covered beyond budget']
