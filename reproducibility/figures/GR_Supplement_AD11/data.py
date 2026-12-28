"""Local, read-only reconstruction of the source tables, upstream of every figure."""
from pathlib import Path
import sys, json, io, zipfile
import numpy as np, pandas as pd
from scipy.stats import t as student
out=Path(__file__).resolve().parent
base=out.parent
src=base/'GR_FigureS2_AD62'
sys.path.insert(1,str(src))
import verify as s2
from verify import sha, F, m
p=s2.p
work=out/'metadata'
titles={
2:['First qualifying ranks','Coverage by review budget','Cell states shared across review queues','Six colorectal states first covered after group 175'],
3:['Cell encounters and qualifying groups in kidney','Differences by cell type','Recall at group 133','B cells and plasma cells by rank'],
4:['Rare cardiac states across four donor folds','Recurrence after omitting one fold','DOCK4+ macrophage state 2 across folds'],
5:['Fold-wide recall after removing one term','Within-donor recall after removing one term'],
6:['Graph storage','Paired synthetic timings','Runtime on atlas inputs','Numerical agreement']}
pages={2:(2,268),3:(4,273),4:(6,254),5:(8,170),6:(9,170)}
def t(n):return pd.read_csv(next((p/'output/plot_data').glob('S'+n+'*.tsv')),sep='\t')
def raw(n):return pd.read_csv(p/'data'/n,sep='\t')
atlas=raw('extra/atlas_xy.tsv.gz')
kid=t('3d_kidney')
renal=t('3a_');delta=t('3b_');recall=t('3c_');layers=t('3d_layers')
heart=t('4a_');omit=t('4b_');mp=t('4c_')
folds=sorted(heart.unit.unique())
heartbg=atlas[atlas.unit.isin(folds)]
hf=heart.pivot(index='state',columns=['method','unit'],values='covered')
fam=['primary_rare','common']
variants=['FacilityGlobal','FacilityDonor','GlobalDonor']
terms=['Donor-stratified','Global class','Facility']
ft=t('5a');dt=t('5b_donor_dif');ci=t('5b_donor_int')
graph=t('6a_graph');blocks=t('6a_kidney');tim=t('6b');real=t('6cd').set_index('unit').loc[['C19_F'+str(i) for i in range(1,5)]+folds+['C09','C14','C11']]
def close(a,b):np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-12,equal_nan=True)
