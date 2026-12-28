"""One unit per process, no query labels / ADT. Calls original P43/P42, P41 and P50."""
from core import (PRIV,BASE,official,digest,read,save,now,lock,require,ontology,
                  rotation,build_donor_robust_facility_order)
import time, sys, psutil
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

def rank(fold,n):
    study=lock()
    cohort=read(BASE/'cohort_seal.json')
    require(cohort['lock']==study,'cohort lock')
    key=f'F{fold}_{n}'
    ent=cohort['folds'][fold-1] if n==8000 else read(PRIV/f'scale_{key}.json')
    require(ent['key']==key,'incorrect unit')
    src=PRIV/'ready'/key
    out=PRIV/'queues'/key
    for x in ['rna.npz','roles.npz']:
        f=src/x
        require(digest(f)==ent['snapshot'][f.relative_to(BASE.parent).as_posix()],'corrupt prepared input')
    official.configure_state_gate()
    cfg=read(official.EXECUTION_CONFIG)
    evidence=read(official.METHOD_CONFIG)
    selector=read(official.SELECTOR_CONFIG)
    ob=ontology()
    now_s=time.perf_counter
    t=now_s()
    x=sparse.load_npz(src/'rna.npz')
    with np.load(src/'roles.npz') as data:
        donors=data['donors']
        genes=data['features'].tolist()
        nodes=data['reference'].tolist()
    labels={i:node for i,node in enumerate(nodes) if node}
    require(x.shape==(n+16000,len(genes)) and len(nodes)==8000 and max(labels)<8000,'role shape')
    roles=['reference']*8000+['calibration']*8000+['query']*n
    for a,b in [(donors[:8000],donors[8000:16000]),(donors[:16000],donors[16000:])]:
        require(not set(a)&set(b),'leakage')
    state=official.state_builder.build_outcome_blind_selector_state_v3(
        x,genes,roles,donors.tolist(),labels,ob,representation_config=cfg['representation'],
        method_config=evidence,execution_config=cfg)
    groups=sorted(state.review_inputs.groups,key=lambda g:g.group_id)
    ids=tuple(g.group_id for g in groups)
    idx={gid:j for j,gid in enumerate(ids)}
    sizes=np.array([g.group_size for g in groups])
    owners=tuple(g.donor_id for g in groups)
    profiles=np.square(np.asarray([g.representation for g in groups],dtype=np.float64))
    rank_start=now_s()
    run=official.build_scrive_order(profiles,sizes.astype(float),ids,owners)
    done=now_s()
    mem=psutil.Process().memory_info()
    peak=getattr(mem,'peak_wset',mem.rss)/2**20
    tstats={'n_query':n,'n_ref_cal':16000,'n_groups':len(ids),'scRIVE_order_seconds':done-rank_start,
            'prepared_rna_to_order_seconds':done-t,'peak_process_MiB':peak}
    require(len(idx)==len(groups) and np.allclose(profiles.sum(axis=1),1.,atol=1e-5),'invalid profiles')
    require(np.array_equal(state.query_analysis_indices,np.arange(16000,16000+n)),'row order')
    membership=np.full(n,-1,dtype=int)
    for g in state.semantic_plan.groups:
        j=idx[g.group_id]
        rows=np.asarray(g.cell_indices,dtype=int)
        require((rows>=0).all() and (rows<n).all() and (membership[rows]==-1).all() and
                (donors[16000:][rows]==owners[j]).all(),'membership')
        membership[rows]=j
    require((membership>=0).all() and np.array_equal(np.bincount(membership),sizes),'group sizes')
    eligible=sorted(state.review_inputs.eligible_group_ids)
    orders={}
    if n==8000:
        _,cert,replay,plans=official.build_comparator_plans(groups,eligible,selector)
        for name,kind,plan in plans:
            require(all(len(a.group_ids)==1 for a in plan.actions),'compound action')
            orders[name]=np.array([idx[a.group_ids[0]] for a in plan.actions])
        for name in ['PredictedClassRoundRobin','DonorClassRoundRobin']:
            ordered=rotation(name,profiles,sizes.astype(float),ids,owners)
            orders[name]=np.array([idx[i] for i in ordered])
        ag=build_donor_robust_facility_order(profiles,sizes.astype(float),ids,owners,
            neighbor_count=32,rarity_exponent=0.0,global_class_weight=.375,donor_class_weight=0.)
        orders['FacilityGlobal']=np.asarray(ag.order_indices)
        require(len(orders)==109 and np.array_equal(orders['scRIVE'],run.order_indices),'plan inventory')
    else:
        from dataclasses import asdict
        cert=asdict(run.certificate)
        replay={'scale_single_run':True}
        orders['scRIVE']=np.asarray(run.order_indices)
    require(all(cert[k] for k in ['all_groups_emitted_once','objective_monotone','greedy_marginals_nonincreasing']),'queue checks')
    for name,order in orders.items():
        require(np.array_equal(np.sort(order),np.arange(len(ids))),'permutation '+name)
    out.mkdir(parents=True,exist_ok=True)
    np.savez(out/'part.npz',sizes=sizes,group=membership,donor=owners,ids=ids)
    np.savez(out/'orders.npz',**orders)
    save(out/'receipt.json',dict(utc=now(),unit=key,study=study,cohort=digest(BASE/'cohort_seal.json'),
         timings=tstats,cert=cert,replay=replay,hashes={a:digest(out/a) for a in ['part.npz','orders.npz']}))
    print('Ranked without query labels:',key,tstats,flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        rank(int(sys.argv[1]),int(sys.argv[2]))
