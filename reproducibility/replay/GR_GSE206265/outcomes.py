"""Only run against sealed permutations. Summaries are descriptive paired comparisons."""
from core import (BASE,PRIV,RESULT,read,save,digest,require,write_rows,now,lock,
                  BUDGET,EVAL,EXCLUDE)
from cohort import matrix,strings
import numpy as np
import re
from collections import Counter,defaultdict
from scipy import sparse
RANDOM='RandomSingleton'
EPS=1.e-10
ALT=('PredictedClassRoundRobin','DonorClassRoundRobin','FacilityGlobal')

def verify_unit(f,n=8000):
    key=f'F{f}_{n}'
    folder=PRIV/'queues'/key
    rc=read(folder/'receipt.json')
    cp=BASE/'cohort_seal.json'
    require(rc['unit']==key and rc['study']==lock(False) and rc['cohort']==digest(cp),'broken chain')
    for name,h in rc['hashes'].items():require(digest(folder/name)==h,'file changed')
    ent=read(cp)['folds'][f-1] if n==8000 else read(PRIV/f'scale_{key}.json')
    z=PRIV/'heldout'/(key+'.npz')
    require(digest(z)==ent['snapshot'][z.relative_to(BASE.parent).as_posix()],'heldout indexes changed')
    return digest(folder/'receipt.json')

def seal():
    lock()
    hashes={str(f):verify_unit(f) for f in range(1,5)}
    require(not (RESULT/'metrics.tsv').exists(),'no sealing after release')
    save(BASE/'queues_sealed.json',dict(sealed_utc=now(),receipts=hashes,lock=lock(False)))

def targets(labels,donors):
    tally=defaultdict(Counter)
    for y,d in zip(labels,donors,strict=True):
        if y not in EXCLUDE:tally[y][d]+=1
    n=len(labels)
    rare=[];common=[]
    t=EVAL['rare_state_thresholds']
    for a,hist in sorted(tally.items()):
        count=sum(hist.values())
        if count/n>t['primary_maximum_prevalence']:common.append(str(a))
        elif count/n>=t['primary_minimum_prevalence'] and count>=t['primary_minimum_cells'] and len(hist)>=t['primary_minimum_donors'] and sum(v>=t['primary_minimum_cells_per_recurrent_donor'] for v in hist.values())>=t['primary_minimum_recurrent_donors']:
            rare.append(str(a))
    require(bool(rare and common),'unassessable: an empty eligible state family')
    return rare,common

def hits(ys,group,size,names,confirm=None):
    out=[]
    for name in names:
        cells=(ys==name)
        if confirm is not None:cells &= (confirm==name)
        c=np.bincount(group[cells],minlength=len(size))
        out.append((c>=5)&(2*c>=size))
    return np.stack(out,axis=1)

def first_second(mat,donors,order):
    sel=mat[order]
    missing=len(order)+1
    ix=np.where(sel.any(axis=0),sel.argmax(axis=0)+1,missing)
    firstdonor=donors[order[np.minimum(ix-1,len(order)-1)]]
    other=sel&(donors[order,None]!=firstdonor[None,:])
    second=np.where(other.any(axis=0),other.argmax(axis=0)+1,missing)
    return ix,second

def auc(first,n):
    cut=np.ceil(BUDGET*n).astype(int)
    y=(first[:,None]<=cut).mean(axis=0)
    return float(np.trapezoid(y,BUDGET)/BUDGET[-1])

def stats(order,owners,size,groups,names,nrare,protein=None):
    m=len(order)
    first,second=first_second(groups,owners,order)
    r=first[:nrare]
    k=int(np.ceil(m*.2))
    limit=int(size.sum())//5
    cs=size[order].cumsum()
    nc=int(np.sum(cs<=limit))
    skip=order[size[order]>=5][:k]
    skiphits=groups[skip].any(axis=0)[:nrare]
    rec=dict(rare_auc=auc(r,m),common_auc=auc(first[nrare:],m),two_donor_auc=auc(second[:nrare],m),
             groups=m,slots=k,cells20=cs[k-1],small_groups20=np.sum(size[order[:k]]<5),
             rare_states=nrare,rare_count20=np.sum(r<=k),rare_recall20=np.mean(r<=k),
             common_recall20=np.mean(first[nrare:]<=k),two_donor20=np.mean(second[:nrare]<=k),
             cell_limit=limit,within_cap_cells=cs[nc-1] if nc else 0,within_cap_slots=nc,
             rare_cell_cap20=np.mean(r<=nc),common_cell_cap20=np.mean(first[nrare:]<=nc),
             skip_slots=len(skip),rare_skip_small20=skiphits.mean(),
             common_skip_small20=groups[skip].any(axis=0)[nrare:].mean(),
             rare_unreachable=int(np.sum(r>m)),rare_two_unreachable=int(np.sum(second[:nrare]>m)))
    to_rank=lambda ix: int(ix) if ix<=m else None
    detail=[dict(state=name,family='rare' if j<nrare else 'common',first=to_rank(first[j]),second=to_rank(second[j]),
             covered20=int(first[j]<=k),cell_cap20=int(first[j]<=nc),skip_small20=int(groups[skip,j].any())) for j,name in enumerate(names)]
    if protein is not None:
        support,idx=protein
        if not len(idx):return {'adt_evaluable':0,'adt_recall20':None,'adt_two_donor20':None,'early_source_groups':None,
                               'unconfirmed_groups':None,'unconfirmed_fraction':None},[]
        s=support[:,idx]
        raw=groups[:,idx]
        a,b=first_second(s,owners,order)
        eligible_early=raw[order[:k]].any(axis=1)
        failed=(eligible_early&~s[order[:k]].any(axis=1)).sum()
        total=eligible_early.sum()
        rec=dict(adt_evaluable=len(idx),adt_recall20=(a<=k).mean(),adt_two_donor20=(b<=k).mean(),
                 early_source_groups=total,unconfirmed_groups=failed,unconfirmed_fraction=failed/total if total else None)
        detail=[dict(state=names[j],first_source=to_rank(first[j]),first_ADT=to_rank(a[u]),second_ADT=to_rank(b[u]),
                     source20=int(first[j]<=k),supported20=int(a[u]<=k)) for u,j in enumerate(idx)]
    return rec,detail

def adt_predict(ref,q,labels,donors):
    data,features=matrix('protein.sealed',len(donors))
    exclude=r'(?i)isotype|IgG[0-9]|hashtag|HTO|hashing|control|TotalSeq[-_.]?[ABC][-_.]?hash|^sample[-_.]?\d|^barcode|^demux|^streptavidin|^blank|^negative|^unmapped'
    keep=np.array([not re.search(exclude,x) for x in features])
    z=data[np.r_[ref,q]][:,keep]
    z=z.toarray() if sparse.issparse(z) else np.array(z)
    require((z.sum(axis=1)>0).all(),'incomplete per-cell ADT; no imputation')
    z=np.log1p(z.astype(float))
    z-=z.mean(axis=1,keepdims=True)
    sd=z[:len(ref)].std(axis=0)
    z=(z-z[:len(ref)].mean(axis=0))[:,sd>0]/sd[sd>0]
    require(z.shape[1]>=2,'insufficient ADT')
    names=[];train=[]
    for a in sorted(set(labels[ref])-EXCLUDE):
        sel=labels[ref]==a
        if sel.sum()>=20 and len(set(donors[ref[sel]]))>=2:
            mean=z[:len(ref)][sel].mean(axis=0)
            if np.linalg.norm(mean)>0:
                names.append(a)
                train.append(mean/np.linalg.norm(mean))
    require(len(names)>1,'no protein template')
    zq=z[len(ref):]
    require(np.all(np.linalg.norm(zq,axis=1)>0),'zero query protein vector')
    pred=np.asarray(names)[np.argmax(zq@np.asarray(train).T,axis=1)]
    return pred,names,int(z.shape[1])

def avg(rows):
    fields=rows[0].keys()
    out={}
    for k in fields:
        v=[row[k] for row in rows if row[k] is not None]
        out[k]=float(np.mean(v)) if v else None
    return out

def evaluate(f,n=8000,adt=False):
    h=verify_unit(f,n)
    if n==8000:require(read(BASE/'queues_sealed.json')['receipts'][str(f)]==h,'unsealed fold')
    key=f'F{f}_{n}'
    folder=PRIV/'queues'/key
    with np.load(PRIV/'heldout'/(key+'.npz')) as g:ref,q,full=g['reference'],g['query'],g['allquery']
    donors=strings('donors.txt')
    labels=strings('labels.sealed.txt')
    rare,common=targets(labels[full],donors[full])
    with np.load(folder/'part.npz') as p:size,group,owners=p['sizes'],p['group'],p['donor']
    require(np.array_equal(donors[q],owners[group]),'query-outcome linkage')
    names=rare+common
    mat=hits(labels[q],group,size,names)
    protein=None
    if adt:
        pred,templates,dim=adt_predict(ref,q,labels,donors)
        supported=hits(labels[q],group,size,names,pred)
        require((supported<=mat).all(),'unsupported label promoted')
        idx=[j for j,a in enumerate(rare) if a in templates]
        protein=(supported,idx)
        save(RESULT/f'adt_F{f}.json',dict(features=dim,evaluable=[rare[j] for j in idx],without_template=sorted(set(rare)-set(templates)),
             reference_templates=templates,unassessable_cases=[s for s in ['pDC','cDC','Plasmablast','Mono_NonClassical'] if s not in rare or s not in templates]))
    metrics={};details=[];random=[]
    with np.load(folder/'orders.npz') as ords:
        for name in ords.files:
            order=ords[name]
            require(np.array_equal(np.sort(order),np.arange(len(size))),'invalid order')
            values,rows=stats(order,owners,size,mat,names,len(rare),protein)
            if name.startswith('RandomSingleton__seed_'):
                random.append(values)
            else:
                metrics[name]=values
                details.extend(dict(fold=f,method=name,**r) for r in rows)
    if n==8000:
        require(len(random)==100,'random repetitions')
        metrics[RANDOM]=avg(random)
        require(len(metrics)==10,'method count')
    return metrics,details

def decision(folds):
    def track(method,metric):
        return np.array([v[method][metric] for v in folds],dtype=float)
    def delta(m,k):return track('scRIVE',k)-track(m,k)
    d=delta('FacilityLocation','rare_auc')
    c=delta('FacilityLocation','common_auc')
    failures=[]
    checks={}
    if np.sum(d< -EPS)>=3 and d.mean()<=EPS:failures.append('rare loss vs FL')
    if np.sum(c<=-.02+EPS)>=3 and c.mean()<=-.02+EPS:failures.append('common loss vs FL')
    for m in ALT:
        x=delta(m,'rare_auc')
        y=delta(m,'common_auc')
        z=delta(m,'two_donor_auc')
        both=int(np.sum((x<=EPS)&(y<=EPS)))
        checks[m]=dict(rare_delta=x.tolist(),common_delta=y.tolist(),two_donor_delta=z.tolist(),joint_losses_or_ties=both)
        if both>=3 and max(x.mean(),y.mean())<=EPS and min(x.mean(),y.mean())< -EPS:
            failures.append('dominated by '+m)
        if m=='FacilityGlobal' and max(x.mean(),z.mean())<=EPS and np.sum((x<=EPS)&(z<=EPS))>=3:
            failures.append('donor term adds no gain on both endpoints')
    return dict(primary_delta=d.tolist(),mean_primary=d.mean(),common_delta=c.tolist(),mean_common=c.mean(),
                replication_direction=bool(d.mean()>EPS and np.all(d>=-EPS) and np.all(c>-.02+EPS)),
                compared=checks,cell_cap_delta=delta('FacilityLocation','rare_cell_cap20').tolist(),
                skip_small_delta=delta('FacilityLocation','rare_skip_small20').tolist(),
                stop_reasons=failures,allow_protein=not failures)

def compare(adt=False):
    lock()
    require((BASE/'queues_sealed.json').exists(),'outcome gate')
    if adt:require(read(RESULT/'primary_gate.json')['allow_protein'],'stop in effect')
    label='protein_' if adt else ''
    folds=[];detail=[]
    for f in range(1,5):
        out,state=evaluate(f,adt=adt)
        folds.append(out);detail+=state
    rows=[dict(fold=i,method=m,**v) for i,fold in enumerate(folds,1) for m,v in fold.items()]
    means=[dict(method=m,**avg([f[m] for f in folds])) for m in folds[0]]
    write_rows(RESULT/(label+'metrics.tsv'),rows)
    write_rows(RESULT/(label+'mean.tsv'),means)
    if detail:write_rows(RESULT/(label+'states.tsv'),detail)
    if adt:
        d=[f['scRIVE']['adt_recall20']-f['FacilityLocation']['adt_recall20']
           if f['scRIVE']['adt_evaluable'] else None for f in folds]
        valid=[x for x in d if x is not None]
        stop=not valid or (sum(x< -EPS for x in valid)>=3 and np.mean(valid)<-EPS)
        gate=dict(adt_recall_deltas=d,evaluable_folds=len(valid),allow_scale=not stop)
    else:gate=decision(folds)
    save(RESULT/('protein_gate.json' if adt else 'primary_gate.json'),dict(utc=now(),**gate))
    print(label or 'primary',gate,flush=True)
    return gate
