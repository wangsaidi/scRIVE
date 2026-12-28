"""Frozen empirical inputs only. Regenerate the evidence ledger before plotting."""
from pathlib import Path
import matplotlib,fitz,sys,io,json,hashlib,zipfile,platform
import pandas as pd, numpy as np
D=Path(__file__).resolve().parent
meta=D/'metadata'
base=D.parent
root=base/'scRIVE_release'
src=root/'Figures/redraw/F5'
f=src/'data'
F=root/'archive/03_main_figures/Figure5.pdf'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:pd.read_csv(p,sep='\t')
M=['scRIVE','FacilityLocation','DirectFine','EntropyQueue','CoreSetKCenter','GreedyLargest']
units=['C11','C14','C09','C17_F1','C17_F2','C17_F3','C17_F4']
atlas=['Colorectal cancer','Skeletal muscle','Kidney','Heart F1','Heart F2','Heart F3','Heart F4']
pts=np.load(f/'native_points.npz',allow_pickle=False)
B=read(f/'b_first_ranks.tsv')
classid=B['class'].to_list()
bn=B.display.to_list()
ranks=B[M].to_numpy(int)
C=read(f/'c_marker_detection.tsv')
genes=list(C.columns[4:])
codes=['cS13','cS10','cS05','cS02','cS19','cS15']
names=['Venous-like EC','Tip EC','Venous EC','Capillary EC','Pericyte cS19','Pericyte cS15']
mark=['ACKR1','ESM1','ACKR1','CA4','PDGFRB','RGS5']
cc=[C[C.code.eq(q)].copy() for q in codes]
N=np.array([len(t) for t in cc])
n=np.array([t.early.sum() for t in cc])
pos=np.array([t[t.early][genes].sum().to_numpy(int) for t in cc])
ar=read(base/'GR_Figure5_review/source_data/A_sets.tsv')
aa=[ar[ar.atlas.eq(x)] for x in ['colorectal_cancer','skeletal_muscle']]
def sets(g):
    a=g.scRIVE<=g.budget;b=g.FacilityLocation<=g.budget
    return np.array([sum(a&~b),sum(a&b),sum(b&~a),sum(~a&~b)])
ad=np.array([sets(g) for g in aa])
src5=base/'GR_Figure5_review/source_data'
stat=read(src5/'D_budgets.tsv').to_numpy()[:,2:].astype(int).reshape(7,2,7)
ds=read(root/'atlas_panels/data/S2/state_ranks.tsv.gz').query("unit=='C11' and family=='rare'")
added=read(src5/'D_gains.tsv').sort_values('first_rank')
