"""Source lock for the review alternatives. Existing simulations only."""
import pandas as pd, numpy as np, fitz, matplotlib
import hashlib, zipfile, io, json, sys
from pathlib import Path
D=Path(__file__).resolve().parent
base=D.parent;meta=D/'metadata'
root=base/'scRIVE_release'
final=root/'archive'
F=final/'03_main_figures/Figure6.pdf'
dat=root/'Figures/redraw/F6/data'
inputs=sorted(dat.glob('*.tsv'))
a,b,c,d,e=[pd.read_csv(p,sep='\t') for p in inputs]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
PRE=[.01,.015,.02]; levels=['1%','1.5%','2%']
methods=['FacilityOnly','GlobalOnly','DonorOnly','scRIVE']
ml=['Facility only','Facility + global','Facility + donor','scRIVE']
bands=['1–13','14–26','27–52','>52']
titles=['First coverage of individual rare states','Coverage of the first and second distinct states',
        'Rare-state recall under misleading scores','Review after the first donor hit','Paired shifts in first- and second-donor coverage']
A=a.sort_values(['prevalence','donors','signal'])[['earlier','tie','later','ineligible']].to_numpy(int).reshape(3,4,3,4)
bt=b.pivot(index=['prevalence','donors','signal','seed'],columns='method',values=['first_target_rank','last_target_rank'])
B=[q.dropna().to_numpy().reshape(-1,2,2).astype(int) for _,q in bt.groupby(level=0)]
assert list(bt.columns.get_level_values(1))==['FacilityOnly','scRIVE']*2
C=c.sort_values(['posterior_signal','donor_recurrence','posterior_decoy_fraction','seed'])[['FacilityOnly','scRIVE']].to_numpy().reshape(3,3,3,40,2)
Delta=C[...,1]-C[...,0]
W=[[np.sort(d[(d.method==m)&(d.first_rank_band==r)].additional_groups.to_numpy()) for r in bands] for m in methods]
E=[e[e.comparator==m][['first_groups_saved','second_groups_saved']].values for m in methods[:3]]
