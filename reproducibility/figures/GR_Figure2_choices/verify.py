"""Read-only source verification; no archived executable code is run."""
from pathlib import Path
from zipfile import ZipFile
import hashlib, io, json, platform
import numpy as np
import pandas as pd
import matplotlib
import fitz

D=Path(__file__).resolve().parent
R=D.parent/'scRIVE_release'
K=R/'archive'
F=K/'03_main_figures/Figure2.pdf'
base=R/'Figures/redraw/F2/data'
meta=D/'metadata'
read=lambda name: pd.read_csv(base/name,sep='\t')
a=read('Figure2a.tsv.gz')
b=read('F2b_one_based_ranks.tsv')
c=read('Figure2c.tsv.gz')
q=read('all_group_ranks.tsv.gz')
el=read('eligible_case_folds.tsv')
methods=['scRIVE','FacilityLocation','DirectFine','EntropyQueue','CoreSetKCenter','GreedyLargest']
key=['unit_id','group_id']
case=['mast cell','dendritic cell','melanocyte']
genes=[('HDC','LTC4S'),('HLA-DRA','CLEC10A'),('TYR','TYRP1')]
names=['Mast cells','Dendritic cells','Melanocytes']
n=q.groupby('unit_id').size()
k=np.ceil(n*.2).astype(int)
sha=lambda v:hashlib.sha256(v.read_bytes()).hexdigest()

