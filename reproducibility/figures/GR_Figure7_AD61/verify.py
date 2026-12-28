"""Read-only verification of the locked enumeration outputs. No new simulation or fit."""
import pandas as pd, numpy as np, fitz, matplotlib, sys, hashlib, json, zipfile, io
from pathlib import Path
from math import comb
D=Path(__file__).resolve().parent
base=D.parent;meta=D/'metadata'
root=base/'scRIVE_release';final=root/'archive'
F=final/'03_main_figures/Figure7.pdf'
dat=root/'Figures/redraw/F7/data'
inputs=sorted(dat.glob('*.tsv'))
read=lambda nm:pd.read_csv(dat/(nm+'.tsv'),sep='\t')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
titles=['Marginal gains after the first selection','Objective loss at three review budgets',
        'One nested queue across three budgets','Early selections constrain the best attainable score']
cols=['facility','global','donor']
m=read('example0_marginals')
r0,r1=[m[m.step.eq(j)].sort_values('gain',ascending=False).set_index('candidate') for j in (1,2)]
ids=r1.index.tolist();prior=r0.index.tolist()
coord=read('A_coordinate_gain_after_E07').set_index('candidate').loc[ids]*1000
classes=coord.iloc[:,12:18].values
terms=r1[cols].values*1000
t=read('budget_checks').sort_values(['replicate','k'])
get=lambda col:t[col].values.reshape(50,3)
opt,greedy=get('optimum'),get('greedy')
loss=100*(1-greedy/opt)
exact=abs(opt-greedy)<=1e-12
loss[exact]=0
q=read('C_queue_comparison').sort_values(['instance','budget'])
qt=read('C_chain_quantiles').pivot(index='instance',columns='quantile',values='worst_budget_loss_pp').sort_index()
th=read('C_chain_thresholds')
tab=th.pivot(index='instance',columns='loss_tolerance_pp',values='qualifying_chains').sort_index()
best=q.chosen_best_chain_loss_pct.values.reshape(50,3).max(1)
worst=loss.max(1)
order=np.lexsort((np.arange(50),qt[0.].values))
best[abs(best)<1e-10]=0
prop=q.fraction_chains_as_good_as_scRIVE.values.reshape(50,3)[:,0]
e=read('D_all_495_endpoints')
pref=read('worst_prefix_opportunities')
components=e[cols].values*1000
tot=e.score.values*1000
legal=np.stack([e['legal_after_'+str(i)].values for i in range(5)])
winners=np.array([np.argmax(np.where(ok,tot,-np.inf)) for ok in legal])
actual=winners[-1]
proj=components[:,:2].sum(1)
rival=np.argmax(np.where(legal[2],proj,-np.inf))
