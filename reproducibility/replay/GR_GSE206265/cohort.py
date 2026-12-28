"""Split roles and escrow the evaluation data, keeping the ranker input allow-listed."""
from core import (read,save,hashfiles,digest,require,now,BASE,PRIV,tables,ontology,lock,
                  balanced_capacity_apportionment,select_cells_by_hash,schema,
                  official,CANDIDATE,CFG,EXCLUDE)
import numpy as np
from scipy import sparse
from collections import Counter
import json

IN=PRIV/'input'
def strings(name):
    return np.asarray((IN/name).read_text(encoding='utf-8').splitlines(),dtype=str)

def matrix(key,n):
    features=strings(key+'.features.txt')
    p=IN/(key+'.dense')
    if p.exists():
        require(p.stat().st_size==n*len(features)*4,'dense dimensions')
        return np.memmap(p,'<i4',mode='r',shape=(n,len(features))),features
    ix,ptr,val=(np.memmap(IN/(key+'.'+k),'<i4',mode='r') for k in ('indices','indptr','counts'))
    require(len(ptr)==n+1 and ptr[0]==0 and ptr[-1]==len(val)==len(ix) and (np.diff(ptr)>=0).all(),'sparse dimensions')
    x=sparse.csr_matrix((val,ix,ptr),shape=(n,len(features)),copy=False)
    require(x.has_canonical_format and ix.min()>=0 and ix.max()<len(features),'canonical sparse data')
    return x,features

def pick(schedule,fold,role,n,ids,donors):
    pool=[r['donor_id'] for r in schedule if r['role']==role and r['outer_fold']==fold]
    where=np.flatnonzero(np.isin(donors,pool))
    if n is None:return where
    seed=CFG['cell_selection_seed']
    alloc=balanced_capacity_apportionment(Counter(donors[where].tolist()),n,seed=seed,scope=f'{CANDIDATE}|{fold}|{role}')
    selected=select_cells_by_hash(ids[where],donors[where],alloc,seed=seed,dataset_id=CANDIDATE,outer_fold=fold,role=role)
    return where[selected]

def unit(fold,n,inputs):
    ids,donors,schedule,rna,features,selector,lookup,labels=inputs
    roles=tuple(('reference','calibration','query'))
    r,c,q=[pick(schedule,fold,name,n if name=='query' else 8000,ids,donors) for name in roles]
    allq=pick(schedule,fold,'query',None,ids,donors)
    indices=np.concatenate((r,c,q))
    require(len(set(indices))==len(indices),'duplicate cells')
    for l,t in [(r,c),(r,q),(c,q)]:require(not set(donors[l])&set(donors[t]),'donor overlap')
    ref=np.asarray([lookup.get(x,'') for x in labels[r]],dtype=str)
    mask=ref!=''
    gate=read(official.REFERENCE_POLICY)['absolute_applicability_gate']
    require(mask.sum()>=gate['minimum_resolvable_reference_cells'] and
            len(set(ref[mask]))>=gate['minimum_resolvable_reference_classes'] and
            len(set(donors[r][mask]))>=gate['minimum_resolvable_reference_donors'],'reference gate')
    key=f'F{fold}_{n}'
    folder=PRIV/'ready'/key
    folder.mkdir(parents=True,exist_ok=True)
    # Only these files are used in the independent ranking process.
    cut=rna[indices][:,selector].tocsr()
    require(np.all(cut.sum(axis=1).A1>0),'no selector counts')
    sparse.save_npz(folder/'rna.npz',cut,compressed=False)
    np.savez(folder/'roles.npz',donors=donors[indices],features=features[selector],reference=ref)
    sealed=PRIV/'heldout'
    sealed.mkdir(exist_ok=True)
    np.savez(sealed/(key+'.npz'),reference=r,query=q,allquery=allq)
    return dict(key=key,n_ref_annotated=int(mask.sum()),n_ref_classes=len(set(ref[mask])),n_ref_donors=len(set(donors[r])),
                n_query_donors=len(set(donors[q])),n_query_full=len(allq),n_query_selected=n,
                n_features=len(selector),n_selector_features=int(selector.sum()),n_cal_donors=len(set(donors[c])),
                snapshot=hashfiles([folder/'rna.npz',folder/'roles.npz',sealed/(key+'.npz')]))

def inputs():
    require((IN/'done.txt').exists(),'extraction incomplete')
    ids,donors,labels=map(strings,['ids.txt','donors.txt','labels.sealed.txt'])
    require(len(ids)==len(donors)==len(labels)>=50000 and len(set(ids))==len(ids),'roster')
    require(16<=len(set(donors))<=40,'unexpected participant inventory; audit IDs')
    require('Control' not in set(donors),'technical control')
    cross=tables()
    unknown=set(labels)-set(cross)-EXCLUDE
    require(not unknown,'unmapped vocabulary; check schema before any ranking: '+repr(unknown))
    require(len((set(cross)-EXCLUDE)&set(labels))>=20,'insufficient label dictionary')
    ob=ontology()
    lookup={k:r['node'] for k,r in cross.items() if r['node'] in ob.nodes}
    rna,features=matrix('rna',len(ids))
    for k in range(0,len(ids),16000):
        require((rna[k:k+16000].sum(axis=1).A1>0).all(),'empty library')
    selector=np.array([schema.feature_partition(CFG['feature_holdout_seed'],CANDIDATE,s)=='selector' for s in features])
    schedule,_=schema.donor_schedule(CANDIDATE,tuple(donors.tolist()),4,CFG['donor_order_seed'])
    return ids,donors,schedule,rna,features,selector,lookup,labels

def prepare():
    stamp=lock()
    require(not (PRIV/'queues').exists(),'cannot remake inputs after ranking')
    require(read(PRIV/'source.json')['sha256']==read(PRIV/'unpack.json')['compressed'],'wrong source')
    x=inputs()
    folds=[unit(f,8000,x) for f in range(1,5)]
    require(sum(f['n_query_full'] for f in folds)==len(x[0]),'query folds do not cover cohort')
    body=dict(utc=now(),lock=stamp,source=read(PRIV/'source.json'),input_hashes=hashfiles(list(IN.iterdir())),
              d0_cells=len(x[0]),donors=len(set(x[1])),folds=folds)
    save(BASE/'cohort_seal.json',body)
    print('Sealed four disjoint query blocks:',len(x[0]),len(set(x[1])),flush=True)

def make_scale(n):
    lock()
    require(read(BASE/'results'/'protein_gate.json')['allow_scale'],'scale gate closed')
    x=inputs()
    entry=unit(1,n,x)
    save(PRIV/f'scale_F1_{n}.json',entry)
if __name__=='__main__':prepare()
