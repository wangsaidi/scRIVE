"""Check the frozen heart tables and build descriptive plotting views, without refitting."""
import sys,io,hashlib,zipfile,platform,json
from pathlib import Path
import matplotlib,fitz,numpy as np,pandas as pd
D=Path(__file__).resolve().parent
meta=D/'metadata'
root=D.parent/'scRIVE_release/archive'
F=root/'03_main_figures/Figure4.pdf'
src=root.parent/'Figures/redraw/F4'
sys.path.insert(0,str(src))
import heart_data as hd
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
methods=hd.M
states=hd.T
names=hd.NAMES
genes=hd.GC
sites=hd.R
titles=['Cardiac states covered in all four donor folds','Regional composition of recurrent cardiac states',
'Lineage markers in nuclei from scRIVE-selected groups','Cardiomyocyte encounters and state coverage']
tab=hd.read_tables()
z,pools,recur,avg=hd.upper(tab)
cc,planes=hd.marker_planes(tab)
my,dd,tot=hd.myocardial(tab)
at=tab['a_state_fold_coverage.tsv']
bt=tab['b_regional_counts.tsv']
dt=tab['d_myocardial_comparison.tsv']
pairs=tab['D_pairs.tsv']
folds=sorted(at.unit.unique())
index=pd.MultiIndex.from_product([states,methods,folds])
ac=at.set_index(['state','method','unit']).loc[index].covered.values.reshape(7,6,4)
allstates=states+sorted(set(at.state)-set(states))
af=at.groupby(['state','method']).covered.sum().unstack().loc[allstates,methods].values
da=dt.pivot(index=['unit','state'],columns='method',values='covered').loc[:,methods]
dm=da.values.T
dfold=da.groupby(level=0).sum().values.T
donors=sorted(pairs.donor.unique())
def pair_values(key):
    return pairs.pivot(index='donor',columns='gene',values=key).loc[donors,hd.GD].values
