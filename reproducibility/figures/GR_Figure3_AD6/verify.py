"""Trace every kidney view to the frozen figure data and the S3d cell locator."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib,fitz,io,zipfile,json,platform,matplotlib
D=Path(__file__).resolve().parent
meta=D/'metadata'
root=D.parent/'scRIVE_release/archive'
path=root.parent/'Figures/redraw/F3/data'
F=root/'03_main_figures/Figure3.pdf'
files=sorted(path.glob('*.tsv'))
a,b,c,d=(pd.read_csv(f,sep='\t') for f in files)
source=root.parent/'atlas_panels/output/plot_data/S3d_kidney_locator.tsv'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
k=133
N=663
cut=100*k/N
methods=['scRIVE','FacilityLocation','DirectFine','EntropyQueue','CoreSetKCenter','GreedyLargest']
lab=['podocyte','parietal epithelial cell','renal interstitial pericyte',
     'kidney loop of Henle thin ascending limb epithelial cell','kidney loop of Henle thin descending limb epithelial cell',
     'papillary tips cell','B cell','plasma cell','conventional dendritic cell','mast cell','neutrophil',
     'non-classical monocyte','mononuclear phagocyte','kidney interstitial alternatively activated macrophage']
names=['Podocytes','Parietal epithelial cells','Interstitial pericytes','Thin ascending limb','Thin descending limb',
       'Papillary tip cells','B cells','Plasma cells','Conventional DCs','Mast cells','Neutrophils',
       'Non-classical monocytes','Mononuclear phagocytes','Alt.-act. macrophages']
ct=[7,10,8,9,5]
dt=ct[-3:]
titles=['Target-cell abundance along the scRIVE queue',
        'Cell-type coverage across six ranking methods',
        'Delayed coverage and the absence of qualifying groups',
        'Group composition limits coverage of three kidney cell types']
