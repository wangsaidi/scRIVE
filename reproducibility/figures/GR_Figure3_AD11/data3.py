"""Independent read-only checks of the frozen kidney inputs and the approved reference set."""
from pathlib import Path
import json, sys, importlib.util, hashlib, zipfile
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
root=D.parent
meta=D/'Original_layout'/'metadata'
source=D/'source_data'
prior=root/'GR_Figure3_review'
original=prior/'Figure3_D23.pdf'
original_caption=prior/'Figure3_D23_caption.md'
spec=importlib.util.spec_from_file_location('kidney_checks',root/'GR_Figure3_AD6/verify.py')
v=importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
a,b,c,d,lab,methods,names,N,k,ct,dt,sha=v.a,v.b,v.c,v.d,v.lab,v.methods,v.names,v.N,v.k,v.ct,v.dt,v.sha
parts=['epithelial cell of proximal tubule','kidney collecting duct principal cell',
       'kidney loop of Henle thick ascending limb epithelial cell','mononuclear phagocyte']
def groups(j):
    raw=d[d.target==lab[j]]
    s=raw.drop_duplicates('group_id').sort_values(['target_cells','purity','group_id'],ascending=[False,False,True]).copy()
    z=raw.pivot_table(index='group_id',columns='author_label',values='cells',aggfunc='sum',fill_value=0)
    cols=[lab[j]]+parts
    q=z.reindex(index=s.group_id,columns=cols,fill_value=0).to_numpy()
    mat=np.column_stack([q,s.group_cells-q.sum(1)]).astype(int)
    assert (mat[:,0]==s.target_cells.to_numpy()).all() and (mat>=0).all()
    assert (mat.sum(1)==s.group_cells).all()
    return mat,s
def array(key):
    return b.pivot(index='author_label',columns='method',values=key).loc[lab,methods].to_numpy()
share=array('seen_pct')/100
qual=array('qualifying_pct')/100
present=array('covered')
